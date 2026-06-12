"""
Author: Benny
Date: Nov 2019

E7 extension:
PointNet++ backbone + boundary-aware loss (referencing PTV3 boundary design).
"""
import argparse
import datetime
import importlib
import logging
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

import provider
from data_utils.S3DISDataLoader import S3DISDataset

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = BASE_DIR
sys.path.append(os.path.join(ROOT_DIR, "models"))

classes = [
    "ceiling",
    "floor",
    "wall",
    "beam",
    "column",
    "window",
    "door",
    "table",
    "chair",
    "sofa",
    "bookcase",
    "board",
    "clutter",
]
class2label = {cls: i for i, cls in enumerate(classes)}
seg_classes = class2label
seg_label_to_cat = {}
for i, cat in enumerate(seg_classes.keys()):
    seg_label_to_cat[i] = cat


def inplace_relu(module):
    classname = module.__class__.__name__
    if classname.find("ReLU") != -1:
        module.inplace = True


class BoundaryLoss(nn.Module):
    """
    PTV3-style boundary loss:
    - build a boundary mask from 6-neighbor voxel adjacency (hashed grid)
    - upweight per-point NLL on boundary points
    - optional warmup for boundary weight
    """

    def __init__(
        self,
        loss_weight=1.0,
        ignore_index=-1,
        boundary_weight=3.0,
        grid_size=0.02,
        warmup_iters=0,
        conf_gamma=0.0,
    ):
        super().__init__()
        self.loss_weight = loss_weight
        self.ignore_index = ignore_index
        self.boundary_weight = boundary_weight
        self.grid_size = grid_size
        self.warmup_iters = warmup_iters
        self.conf_gamma = conf_gamma

        self.register_buffer("_step", torch.tensor(0, dtype=torch.long), persistent=False)
        self.register_buffer(
            "_offsets",
            torch.tensor(
                [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]],
                dtype=torch.long,
            ),
            persistent=False,
        )
    def _current_boundary_weight(self):
        if self.warmup_iters <= 0:
            return self.boundary_weight
        progress = min(float(self._step.item()) / float(self.warmup_iters), 1.0)
        return 1.0 + (self.boundary_weight - 1.0) * progress

    @staticmethod
    def _pack_key(coord, base_y, base_z):
        # coord: (N,3), int64
        return (coord[:, 0] * base_y + coord[:, 1]) * base_z + coord[:, 2]

    @torch.no_grad()
    def _find_boundary_mask(self, grid_coord, segment):
        # exact 6-neighbor lookup on voxelized grid without hash collision
        n = grid_coord.shape[0]
        if n == 0:
            return torch.zeros(0, dtype=torch.bool, device=grid_coord.device)

        device = grid_coord.device
        valid = segment != self.ignore_index
        if not valid.any():
            return torch.zeros(n, dtype=torch.bool, device=device)

        # shift to non-negative range for safe key packing
        gc = grid_coord.long()
        gc_min = gc.min(dim=0).values
        gc_shift = gc - gc_min.unsqueeze(0)

        base_y = int(gc_shift[:, 1].max().item()) + 3
        base_z = int(gc_shift[:, 2].max().item()) + 3
        key_all = self._pack_key(gc_shift, base_y, base_z)

        # build voxel label map using majority voting for duplicate voxels
        key_valid = key_all[valid]
        seg_valid = segment[valid].long()
        uniq_key, inverse = torch.unique(key_valid, return_inverse=True)
        num_vox = uniq_key.numel()
        num_cls = int(seg_valid.max().item()) + 1

        cls_count = torch.zeros((num_vox, num_cls), device=device, dtype=torch.int32)
        cls_count.index_put_(
            (inverse, seg_valid),
            torch.ones_like(seg_valid, dtype=torch.int32),
            accumulate=True,
        )
        uniq_seg = cls_count.argmax(dim=1).to(segment.dtype)

        # sort for searchsorted lookup
        uniq_key_sorted, sort_idx = torch.sort(uniq_key)
        uniq_seg_sorted = uniq_seg[sort_idx]

        # self voxel label
        self_idx = torch.searchsorted(uniq_key_sorted, key_all)
        self_hit = self_idx < uniq_key_sorted.shape[0]
        self_hit = self_hit & (uniq_key_sorted[self_idx.clamp(max=uniq_key_sorted.shape[0] - 1)] == key_all)
        self_seg = segment.clone()
        self_seg[self_hit] = uniq_seg_sorted[self_idx[self_hit]]

        boundary = torch.zeros(n, dtype=torch.bool, device=device)
        valid_self = self_seg != self.ignore_index

        for off in self._offsets:
            nb_gc = gc_shift + off.unsqueeze(0)
            nb_key = self._pack_key(nb_gc, base_y, base_z)

            nb_idx = torch.searchsorted(uniq_key_sorted, nb_key)
            nb_hit = nb_idx < uniq_key_sorted.shape[0]
            nb_hit = nb_hit & (
                uniq_key_sorted[nb_idx.clamp(max=uniq_key_sorted.shape[0] - 1)] == nb_key
            )

            nb_seg = torch.full_like(segment, self.ignore_index)
            nb_seg[nb_hit] = uniq_seg_sorted[nb_idx[nb_hit]]
            has_diff = (nb_seg != self_seg) & (nb_seg != self.ignore_index) & valid_self
            boundary |= has_diff
        return boundary

    def forward(self, log_prob, target, coords, class_weights=None):
        """
        Args:
            log_prob: (B, N, C) log-softmax output
            target:   (B, N)
            coords:   (B, N, 3), float coordinates for voxelization
        """
        if self.training:
            self._step += 1

        if coords is None:
            return self.loss_weight * F.nll_loss(
                log_prob.reshape(-1, log_prob.shape[-1]),
                target.reshape(-1),
                weight=class_weights,
                ignore_index=self.ignore_index,
            )

        grid_coord = torch.floor(coords / max(self.grid_size, 1e-6)).long()
        bsz, npt = target.shape
        point_weight = torch.ones((bsz, npt), device=target.device, dtype=log_prob.dtype)
        cur_bw = self._current_boundary_weight()

        with torch.no_grad():
            for b in range(bsz):
                boundary_mask = self._find_boundary_mask(grid_coord[b], target[b])
                if self.conf_gamma > 0:
                    conf = log_prob[b].detach().exp().max(dim=-1).values
                    conf_scale = (1.0 - conf).clamp(min=0.0, max=1.0).pow(self.conf_gamma)
                    point_weight[b][boundary_mask] = 1.0 + (cur_bw - 1.0) * conf_scale[boundary_mask]
                else:
                    point_weight[b][boundary_mask] = cur_bw

        loss_pp = F.nll_loss(
            log_prob.reshape(-1, log_prob.shape[-1]),
            target.reshape(-1),
            weight=class_weights,
            ignore_index=self.ignore_index,
            reduction="none",
        ).view(bsz, npt)

        valid = target != self.ignore_index
        if valid.any():
            return self.loss_weight * (loss_pp * point_weight)[valid].mean()
        return self.loss_weight * loss_pp.mean()


def parse_args():
    parser = argparse.ArgumentParser("PointNet++ Semantic Segmentation")
    parser.add_argument(
        "--model",
        type=str,
        default="pointnet2_sem_seg",
        help="model name [default: pointnet2_sem_seg]",
    )
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size [default: 16]")
    parser.add_argument("--epoch", type=int, default=32, help="Total epochs [default: 32]")
    parser.add_argument(
        "--learning_rate", type=float, default=0.001, help="Initial learning rate [default: 0.001]"
    )
    parser.add_argument("--gpu", type=str, default="0", help="GPU id [default: 0]")
    parser.add_argument("--optimizer", type=str, default="Adam", help="Adam or SGD [default: Adam]")
    parser.add_argument("--log_dir", type=str, default=None, help="Experiment dir name under log/sem_seg/")
    parser.add_argument("--decay_rate", type=float, default=1e-4, help="Weight decay [default: 1e-4]")
    parser.add_argument("--npoint", type=int, default=4096, help="Point number [default: 4096]")
    parser.add_argument("--step_size", type=int, default=10, help="LR decay step [default: 10]")
    parser.add_argument("--lr_decay", type=float, default=0.7, help="LR decay gamma [default: 0.7]")
    parser.add_argument("--test_area", type=int, default=5, help="S3DIS test area [1-6]")
    parser.add_argument("--num_workers", type=int, default=10, help="Dataloader workers [default: 10]")
    parser.add_argument("--save_every", type=int, default=5, help="Save frequency in epochs [default: 5]")
    parser.add_argument(
        "--grad_clip",
        type=float,
        default=1.0,
        help="Clip grad-norm to stabilize training. <=0 disables [default: 1.0]",
    )
    parser.add_argument(
        "--resume_ckpt",
        type=str,
        default="",
        help="Optional checkpoint path to resume. Empty means auto-resume from log_dir.",
    )

    # E7 boundary loss params
    parser.add_argument(
        "--use_boundary_loss",
        action="store_true",
        default=False,
        help="Enable E7 boundary-aware loss",
    )
    parser.add_argument(
        "--boundary_loss_weight",
        type=float,
        default=1.0,
        help="Loss weight for boundary term [default: 1.0]",
    )
    parser.add_argument(
        "--boundary_weight",
        type=float,
        default=3.0,
        help="Per-point multiplier on boundary points [default: 3.0]",
    )
    parser.add_argument(
        "--boundary_grid_size",
        type=float,
        default=0.02,
        help="Grid size for boundary mask voxelization [default: 0.02]",
    )
    parser.add_argument(
        "--boundary_warmup_iters",
        type=int,
        default=0,
        help="Warmup iterations for boundary_weight ramp [default: 0]",
    )
    parser.add_argument(
        "--boundary_conf_gamma",
        type=float,
        default=2.0,
        help="Confidence-aware boundary weighting gamma (0 disables) [default: 2.0]",
    )
    parser.add_argument(
        "--boundary_start_epoch",
        type=int,
        default=0,
        help="Start applying boundary loss from this epoch index (0-based) [default: 0]",
    )
    parser.add_argument(
        "--boundary_coord_mode",
        type=str,
        default="norm",
        choices=["norm", "local"],
        help="Use normalized xyz (cols 6:9) or local xyz (cols 0:3) for boundary grid",
    )

    return parser.parse_args()


def main(args):
    def log_string(msg):
        logger.info(msg)
        print(msg)

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    # directories
    timestr = str(datetime.datetime.now().strftime("%Y-%m-%d_%H-%M"))
    experiment_dir = Path("./log/").joinpath("sem_seg")
    experiment_dir.mkdir(parents=True, exist_ok=True)
    if args.log_dir is None:
        experiment_dir = experiment_dir.joinpath(timestr)
    else:
        experiment_dir = experiment_dir.joinpath(args.log_dir)
    experiment_dir.mkdir(exist_ok=True)
    checkpoints_dir = experiment_dir.joinpath("checkpoints")
    checkpoints_dir.mkdir(exist_ok=True)
    log_dir = experiment_dir.joinpath("logs")
    log_dir.mkdir(exist_ok=True)

    # logger
    logger = logging.getLogger("Model")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    file_handler = logging.FileHandler("%s/%s.txt" % (log_dir, args.model))
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    log_string("PARAMETER ...")
    log_string(args)

    root = "data/stanford_indoor3d/"
    num_classes = 13
    num_point = args.npoint
    batch_size = args.batch_size

    print("start loading training data ...")
    train_dataset = S3DISDataset(
        split="train",
        data_root=root,
        num_point=num_point,
        test_area=args.test_area,
        block_size=1.0,
        sample_rate=1.0,
        transform=None,
    )
    print("start loading test data ...")
    test_dataset = S3DISDataset(
        split="test",
        data_root=root,
        num_point=num_point,
        test_area=args.test_area,
        block_size=1.0,
        sample_rate=1.0,
        transform=None,
    )

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        worker_init_fn=lambda x: np.random.seed(x + int(time.time())),
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )
    weights = torch.tensor(train_dataset.labelweights, device="cuda", dtype=torch.float32)

    log_string("The number of training data is: %d" % len(train_dataset))
    log_string("The number of test data is: %d" % len(test_dataset))

    # model
    model_lib = importlib.import_module(args.model)
    shutil.copy("models/%s.py" % args.model, str(experiment_dir))
    shutil.copy("models/pointnet2_utils.py", str(experiment_dir))
    shutil.copy("train_semseg.py", str(experiment_dir))

    classifier = model_lib.get_model(num_classes).cuda()
    classifier.apply(inplace_relu)
    criterion = model_lib.get_loss().cuda()

    boundary_criterion = None
    if args.use_boundary_loss:
        boundary_criterion = BoundaryLoss(
            loss_weight=args.boundary_loss_weight,
            ignore_index=-1,
            boundary_weight=args.boundary_weight,
            grid_size=args.boundary_grid_size,
            warmup_iters=args.boundary_warmup_iters,
            conf_gamma=args.boundary_conf_gamma,
        ).cuda()
        log_string(
            "[E7] boundary loss enabled: "
            f"loss_weight={args.boundary_loss_weight}, "
            f"boundary_weight={args.boundary_weight}, "
            f"grid={args.boundary_grid_size}, warmup_iters={args.boundary_warmup_iters}, "
            f"conf_gamma={args.boundary_conf_gamma}, "
            f"start_epoch={args.boundary_start_epoch}, "
            f"coord_mode={args.boundary_coord_mode}"
        )

    def weights_init(module):
        classname = module.__class__.__name__
        if classname.find("Conv2d") != -1:
            torch.nn.init.xavier_normal_(module.weight.data)
            torch.nn.init.constant_(module.bias.data, 0.0)
        elif classname.find("Linear") != -1:
            torch.nn.init.xavier_normal_(module.weight.data)
            torch.nn.init.constant_(module.bias.data, 0.0)

    if args.optimizer == "Adam":
        optimizer = torch.optim.Adam(
            classifier.parameters(),
            lr=args.learning_rate,
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=args.decay_rate,
        )
    else:
        optimizer = torch.optim.SGD(classifier.parameters(), lr=args.learning_rate, momentum=0.9)

    # resume
    start_epoch = 0
    best_iou = 0.0
    resume_candidates = []
    if args.resume_ckpt:
        resume_candidates.append(Path(args.resume_ckpt))
    else:
        resume_candidates.extend(
            [
                checkpoints_dir / "latest_model.pth",
                checkpoints_dir / "best_model.pth",
                checkpoints_dir / "model.pth",
            ]
        )

    resumed = False
    for ckpt_path in resume_candidates:
        if not ckpt_path.exists():
            continue
        try:
            checkpoint = torch.load(str(ckpt_path))
            classifier.load_state_dict(checkpoint["model_state_dict"])
            if "optimizer_state_dict" in checkpoint:
                optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            start_epoch = int(checkpoint.get("epoch", -1)) + 1
            best_iou = float(checkpoint.get("class_avg_iou", checkpoint.get("best_iou", 0.0)))
            resumed = True
            log_string(
                f"Resume from {ckpt_path} | start_epoch={start_epoch}, best_iou={best_iou:.6f}"
            )
            break
        except Exception as e:
            log_string(f"Failed to load checkpoint {ckpt_path}: {e}")

    if not resumed:
        log_string("No existing checkpoint found, starting training from scratch...")
        classifier = classifier.apply(weights_init)

    if start_epoch >= args.epoch:
        log_string(
            f"start_epoch ({start_epoch}) >= target epoch ({args.epoch}), nothing to train. "
            "Increase --epoch to continue."
        )
        return

    def bn_momentum_adjust(module, momentum):
        if isinstance(module, torch.nn.BatchNorm2d) or isinstance(module, torch.nn.BatchNorm1d):
            module.momentum = momentum

    learning_rate_clip = 1e-5
    momentum_original = 0.1
    momentum_decay = 0.5
    momentum_decay_step = args.step_size

    for epoch in range(start_epoch, args.epoch):
        log_string("**** Epoch %d (%d/%s) ****" % (epoch + 1, epoch + 1, args.epoch))
        lr = max(args.learning_rate * (args.lr_decay ** (epoch // args.step_size)), learning_rate_clip)
        log_string("Learning rate:%f" % lr)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        momentum = momentum_original * (momentum_decay ** (epoch // momentum_decay_step))
        if momentum < 0.01:
            momentum = 0.01
        print("BN momentum updated to: %f" % momentum)
        classifier = classifier.apply(lambda x: bn_momentum_adjust(x, momentum))

        num_batches = len(train_loader)
        total_correct = 0
        total_seen = 0
        loss_sum = 0.0
        boundary_loss_sum = 0.0
        main_loss_sum = 0.0
        classifier = classifier.train()
        boundary_enabled_this_epoch = (
            boundary_criterion is not None and epoch >= args.boundary_start_epoch
        )
        if boundary_criterion is not None:
            boundary_criterion.train()

        for points, target in tqdm(train_loader, total=len(train_loader), smoothing=0.9):
            optimizer.zero_grad()

            points_np = points.data.numpy()
            points_np[:, :, :3] = provider.rotate_point_cloud_z(points_np[:, :, :3])
            points_tensor = torch.from_numpy(points_np).float().cuda()
            target = target.long().cuda()

            if args.boundary_coord_mode == "norm":
                boundary_coord = points_tensor[:, :, 6:9]
            else:
                boundary_coord = points_tensor[:, :, 0:3]

            points_trans = points_tensor.transpose(2, 1)
            seg_pred, trans_feat = classifier(points_trans)  # (B, N, C) log softmax
            seg_pred_flat = seg_pred.contiguous().view(-1, num_classes)

            batch_label = target.view(-1).cpu().numpy()
            target_flat = target.view(-1)
            main_loss = criterion(seg_pred_flat, target_flat, trans_feat, weights)

            boundary_loss = torch.tensor(0.0, device=main_loss.device)
            if boundary_enabled_this_epoch:
                boundary_loss = boundary_criterion(
                    log_prob=seg_pred,
                    target=target,
                    coords=boundary_coord,
                    class_weights=weights,
                )

            loss = main_loss + boundary_loss
            if not torch.isfinite(loss):
                log_string("Skip non-finite loss batch.")
                optimizer.zero_grad(set_to_none=True)
                continue
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(classifier.parameters(), args.grad_clip)
            optimizer.step()

            pred_choice = seg_pred_flat.detach().cpu().max(1)[1].numpy()
            correct = np.sum(pred_choice == batch_label)
            total_correct += int(correct)
            total_seen += int(target_flat.numel())
            loss_sum += float(loss.item())
            main_loss_sum += float(main_loss.item())
            boundary_loss_sum += float(boundary_loss.item())

        log_string("Training mean loss: %f" % (loss_sum / max(num_batches, 1)))
        log_string("Training main loss: %f" % (main_loss_sum / max(num_batches, 1)))
        if boundary_criterion is not None:
            log_string(
                "Training boundary loss: %f (%s)"
                % (
                    boundary_loss_sum / max(num_batches, 1),
                    "enabled" if boundary_enabled_this_epoch else "disabled",
                )
            )
        log_string("Training accuracy: %f" % (total_correct / float(max(total_seen, 1))))

        # save latest each epoch for robust resume
        latest_state = {
            "epoch": epoch,
            "class_avg_iou": best_iou,
            "model_state_dict": classifier.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "args": vars(args),
        }
        torch.save(latest_state, str(checkpoints_dir / "latest_model.pth"))

        if epoch % args.save_every == 0:
            logger.info("Save model...")
            savepath = str(checkpoints_dir / "model.pth")
            log_string("Saving at %s" % savepath)
            state = {
                "epoch": epoch,
                "class_avg_iou": best_iou,
                "model_state_dict": classifier.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "args": vars(args),
            }
            torch.save(state, savepath)
            log_string("Saving model....")

        # evaluation
        with torch.no_grad():
            num_batches = len(test_loader)
            total_correct = 0
            total_seen = 0
            loss_sum = 0.0
            labelweights = np.zeros(num_classes)
            total_seen_class = [0 for _ in range(num_classes)]
            total_correct_class = [0 for _ in range(num_classes)]
            total_iou_deno_class = [0 for _ in range(num_classes)]
            classifier = classifier.eval()
            if boundary_criterion is not None:
                boundary_criterion.eval()

            log_string("---- EPOCH %03d EVALUATION ----" % (epoch + 1))
            for points, target in tqdm(test_loader, total=len(test_loader), smoothing=0.9):
                points_tensor = points.float().cuda()
                target = target.long().cuda()

                if args.boundary_coord_mode == "norm":
                    boundary_coord = points_tensor[:, :, 6:9]
                else:
                    boundary_coord = points_tensor[:, :, 0:3]

                points_trans = points_tensor.transpose(2, 1)
                seg_pred, trans_feat = classifier(points_trans)
                pred_val = seg_pred.contiguous().cpu().numpy()
                seg_pred_flat = seg_pred.contiguous().view(-1, num_classes)

                batch_label = target.cpu().numpy()
                target_flat = target.view(-1)
                main_loss = criterion(seg_pred_flat, target_flat, trans_feat, weights)
                boundary_loss = torch.tensor(0.0, device=main_loss.device)
                if boundary_criterion is not None:
                    boundary_loss = boundary_criterion(
                        log_prob=seg_pred,
                        target=target,
                        coords=boundary_coord,
                        class_weights=weights,
                    )
                loss = main_loss + boundary_loss
                loss_sum += float(loss.item())

                pred_val = np.argmax(pred_val, 2)
                correct = np.sum(pred_val == batch_label)
                total_correct += int(correct)
                total_seen += int(batch_label.size)
                tmp, _ = np.histogram(batch_label, range(num_classes + 1))
                labelweights += tmp

                for label_id in range(num_classes):
                    total_seen_class[label_id] += np.sum(batch_label == label_id)
                    total_correct_class[label_id] += np.sum(
                        (pred_val == label_id) & (batch_label == label_id)
                    )
                    total_iou_deno_class[label_id] += np.sum(
                        (pred_val == label_id) | (batch_label == label_id)
                    )

            labelweights = labelweights.astype(np.float64) / np.sum(labelweights.astype(np.float64))
            miou = np.mean(
                np.array(total_correct_class)
                / (np.array(total_iou_deno_class, dtype=np.float64) + 1e-6)
            )
            log_string("eval mean loss: %f" % (loss_sum / float(max(num_batches, 1))))
            log_string("eval point avg class IoU: %f" % miou)
            log_string("eval point accuracy: %f" % (total_correct / float(max(total_seen, 1))))
            log_string(
                "eval point avg class acc: %f"
                % (
                    np.mean(
                        np.array(total_correct_class)
                        / (np.array(total_seen_class, dtype=np.float64) + 1e-6)
                    )
                )
            )

            iou_per_class_str = "------- IoU --------\n"
            for label_id in range(num_classes):
                iou_per_class_str += "class %s weight: %.3f, IoU: %.3f \n" % (
                    seg_label_to_cat[label_id]
                    + " " * (14 - len(seg_label_to_cat[label_id])),
                    labelweights[label_id],
                    total_correct_class[label_id] / float(total_iou_deno_class[label_id] + 1e-6),
                )
            log_string(iou_per_class_str)
            log_string("Eval mean loss: %f" % (loss_sum / max(num_batches, 1)))
            log_string("Eval accuracy: %f" % (total_correct / float(max(total_seen, 1))))

            if miou >= best_iou:
                best_iou = miou
                logger.info("Save model...")
                savepath = str(checkpoints_dir / "best_model.pth")
                log_string("Saving at %s" % savepath)
                state = {
                    "epoch": epoch,
                    "class_avg_iou": miou,
                    "model_state_dict": classifier.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "args": vars(args),
                }
                torch.save(state, savepath)
                log_string("Saving model....")
            log_string("Best mIoU: %f" % best_iou)


if __name__ == "__main__":
    main(parse_args())
