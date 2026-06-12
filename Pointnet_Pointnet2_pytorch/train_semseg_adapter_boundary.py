"""
E9 training:
PointNet++ (frozen) + Point Mamba Adapter + Boundary Loss

Example:
  python train_semseg_adapter_boundary.py ^
    --pretrained_path log/sem_seg/pointnet2_sem_seg/checkpoints/best_model.pth ^
    --log_dir pointnet2_mamba_adapter_boundary_e9 ^
    --epoch 800 ^
    --learning_rate 1e-3 ^
    --batch_size 16 ^
    --num_point 4096 ^
    --test_area 5 ^
    --gpu 0
"""

import argparse
import itertools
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
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = BASE_DIR
sys.path.append(os.path.join(ROOT_DIR, "models"))

from data_utils.S3DISDataLoader import S3DISDataset
import provider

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
seg_label_to_cat = {i: cat for i, cat in enumerate(class2label.keys())}
NUM_CLASSES = 13


class BoundaryLoss(nn.Module):
    """
    Boundary-aware NLL:
    - Build boundary mask by 6-neighbor voxel adjacency.
    - Upweight points near class boundaries.
    - Optional warmup and confidence-aware scaling.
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
        return (coord[:, 0] * base_y + coord[:, 1]) * base_z + coord[:, 2]

    @torch.no_grad()
    def _find_boundary_mask(self, grid_coord, segment):
        n = grid_coord.shape[0]
        if n == 0:
            return torch.zeros(0, dtype=torch.bool, device=grid_coord.device)

        device = grid_coord.device
        valid = segment != self.ignore_index
        if not valid.any():
            return torch.zeros(n, dtype=torch.bool, device=device)

        gc = grid_coord.long()
        gc_min = gc.min(dim=0).values
        gc_shift = gc - gc_min.unsqueeze(0)

        base_y = int(gc_shift[:, 1].max().item()) + 3
        base_z = int(gc_shift[:, 2].max().item()) + 3
        key_all = self._pack_key(gc_shift, base_y, base_z)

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

        uniq_key_sorted, sort_idx = torch.sort(uniq_key)
        uniq_seg_sorted = uniq_seg[sort_idx]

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
            log_prob: (B, N, C), log_softmax probabilities.
            target: (B, N)
            coords: (B, N, 3)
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
    parser = argparse.ArgumentParser("PointNet++ Mamba Adapter + Boundary Loss Training")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epoch", type=int, default=200)
    parser.add_argument("--num_point", type=int, default=4096)
    parser.add_argument("--gpu", type=str, default="0")
    parser.add_argument("--log_dir", type=str, default="pointnet2_mamba_adapter_boundary_e9")
    parser.add_argument("--test_area", type=int, default=5)
    parser.add_argument(
        "--pretrained_path",
        type=str,
        required=True,
        help="Pretrained PointNet++ checkpoint used to initialize frozen backbone.",
    )

    parser.add_argument("--adapter_dim", type=int, default=128)
    parser.add_argument("--num_mamba_layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--learning_rate", type=float, default=1.2e-3)
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--sample_rate", type=float, default=1.0)
    parser.add_argument(
        "--max_train_steps",
        type=int,
        default=0,
        help="0 means use full epoch; >0 caps steps per epoch.",
    )
    parser.add_argument("--residual_warmup_epochs", type=int, default=20)
    parser.add_argument("--residual_max_scale", type=float, default=1.0)
    parser.add_argument("--num_workers", type=int, default=10)
    parser.add_argument("--prefetch_factor", type=int, default=4)
    parser.add_argument("--eval_every", type=int, default=5)
    parser.add_argument("--eval_first_epoch", action="store_true", default=False)
    parser.add_argument("--grad_clip", type=float, default=1.0)

    parser.add_argument(
        "--use_boundary_loss",
        dest="use_boundary_loss",
        action="store_true",
        default=True,
        help="Enable boundary-aware loss.",
    )
    parser.add_argument(
        "--no_boundary_loss",
        dest="use_boundary_loss",
        action="store_false",
        help="Disable boundary-aware loss.",
    )
    parser.add_argument("--boundary_loss_weight", type=float, default=1.0)
    parser.add_argument("--boundary_weight", type=float, default=3.0)
    parser.add_argument("--boundary_grid_size", type=float, default=0.02)
    parser.add_argument("--boundary_warmup_iters", type=int, default=0)
    parser.add_argument("--boundary_conf_gamma", type=float, default=2.0)
    parser.add_argument(
        "--boundary_start_epoch",
        type=int,
        default=0,
        help="Apply boundary loss from this epoch index (0-based).",
    )
    parser.add_argument(
        "--boundary_coord_mode",
        type=str,
        default="norm",
        choices=["norm", "local"],
        help="Use normalized xyz (cols 6:9) or local xyz (cols 0:3) as boundary coords.",
    )
    return parser.parse_args()


def main(args):
    def log_string(message):
        logger.info(message)
        print(message)

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    experiment_dir = Path("log/sem_seg") / args.log_dir
    experiment_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir = experiment_dir / "checkpoints"
    checkpoints_dir.mkdir(exist_ok=True)
    log_dir = experiment_dir / "logs"
    log_dir.mkdir(exist_ok=True)

    logger = logging.getLogger("Model")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    file_handler = logging.FileHandler(str(log_dir / "train.log"))
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    log_string(f"PARAMETER: {args}")

    model_src = os.path.join(ROOT_DIR, "models", "pointnet2_mamba_adapter.py")
    if os.path.exists(model_src):
        shutil.copy(model_src, str(log_dir))
    shutil.copy(os.path.abspath(__file__), str(log_dir / "train_semseg_adapter_boundary.py"))

    root = "data/stanford_indoor3d/"
    train_dataset = S3DISDataset(
        split="train",
        data_root=root,
        num_point=args.num_point,
        test_area=args.test_area,
        block_size=1.0,
        sample_rate=args.sample_rate,
    )
    test_dataset = S3DISDataset(
        split="test",
        data_root=root,
        num_point=args.num_point,
        test_area=args.test_area,
        block_size=1.0,
        sample_rate=1.0,
    )

    train_loader_kwargs = {
        "batch_size": args.batch_size,
        "shuffle": True,
        "num_workers": args.num_workers,
        "pin_memory": True,
        "drop_last": True,
    }
    test_loader_kwargs = {
        "batch_size": args.batch_size,
        "shuffle": False,
        "num_workers": args.num_workers,
        "pin_memory": True,
        "drop_last": False,
    }
    if args.num_workers > 0:
        train_loader_kwargs["persistent_workers"] = True
        test_loader_kwargs["persistent_workers"] = True
        train_loader_kwargs["prefetch_factor"] = args.prefetch_factor
        test_loader_kwargs["prefetch_factor"] = args.prefetch_factor

    train_data_loader = DataLoader(train_dataset, **train_loader_kwargs)
    test_data_loader = DataLoader(test_dataset, **test_loader_kwargs)

    weights = torch.tensor(train_dataset.labelweights, device="cuda", dtype=torch.float32)
    log_string(f"Class weights: {weights.detach().cpu().numpy()}")

    model_lib = importlib.import_module("pointnet2_mamba_adapter")
    classifier = model_lib.get_model(
        NUM_CLASSES,
        adapter_dim=args.adapter_dim,
        num_mamba_layers=args.num_mamba_layers,
        dropout=args.dropout,
    ).cuda()
    classifier.load_pretrained_and_freeze(args.pretrained_path)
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
            "Boundary loss enabled: "
            f"loss_weight={args.boundary_loss_weight}, "
            f"boundary_weight={args.boundary_weight}, "
            f"grid={args.boundary_grid_size}, "
            f"warmup_iters={args.boundary_warmup_iters}, "
            f"conf_gamma={args.boundary_conf_gamma}, "
            f"start_epoch={args.boundary_start_epoch}, "
            f"coord_mode={args.boundary_coord_mode}"
        )
    else:
        log_string("Boundary loss disabled.")

    adapter_params = [p for p in classifier.parameters() if p.requires_grad]
    if len(adapter_params) == 0:
        raise RuntimeError(
            "No trainable adapter parameters found. Check freeze logic and adapter registration."
        )
    log_string(f"Adapter params: {sum(p.numel() for p in adapter_params) / 1e6:.2f}M")

    optimizer = optim.AdamW(
        adapter_params,
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.999),
    )

    effective_steps_per_epoch = len(train_data_loader)
    if args.max_train_steps > 0:
        effective_steps_per_epoch = min(effective_steps_per_epoch, args.max_train_steps)

    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.learning_rate,
        epochs=args.epoch,
        steps_per_epoch=effective_steps_per_epoch,
        pct_start=0.05,
        anneal_strategy="cos",
        div_factor=25,
        final_div_factor=1000,
    )

    start_epoch = 0
    best_iou = 0.0
    resume_path = checkpoints_dir / "latest_model.pth"
    if resume_path.exists():
        log_string(f"Resuming from: {resume_path}")
        ckpt = torch.load(str(resume_path), map_location="cpu")
        start_epoch = int(ckpt["epoch"]) + 1
        best_iou = float(ckpt.get("best_iou", 0.0))
        classifier.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        log_string(f"Resume epoch={start_epoch}, best_iou={best_iou:.4f}")

    eval_every = args.eval_every
    train_start_time = time.time()
    log_string(
        f"Train samples: {len(train_dataset)} | "
        f"Train steps/epoch: {len(train_data_loader)} | "
        f"Workers: {args.num_workers}"
    )
    if args.max_train_steps > 0:
        log_string(f"Effective train steps/epoch (capped): {effective_steps_per_epoch}")

    for epoch in range(start_epoch, args.epoch):
        epoch_start_time = time.time()

        if args.residual_warmup_epochs > 0:
            warmup_ratio = min((epoch + 1) / float(args.residual_warmup_epochs), 1.0)
        else:
            warmup_ratio = 1.0
        residual_scale = args.residual_max_scale * warmup_ratio
        classifier.set_residual_scale(residual_scale)

        boundary_enabled_this_epoch = (
            boundary_criterion is not None and epoch >= args.boundary_start_epoch
        )
        if boundary_criterion is not None:
            if boundary_enabled_this_epoch:
                boundary_criterion.train()
            else:
                boundary_criterion.eval()

        log_string(
            f"\nEpoch {epoch + 1}/{args.epoch}  "
            f"lr={optimizer.param_groups[0]['lr']:.2e}  "
            f"residual_scale={residual_scale:.3f}  "
            f"boundary={'on' if boundary_enabled_this_epoch else 'off'}"
        )

        classifier.train()
        total_loss, total_main_loss, total_boundary_loss = 0.0, 0.0, 0.0
        total_correct, total_seen = 0, 0

        train_iter = train_data_loader
        train_total = len(train_data_loader)
        if args.max_train_steps > 0:
            train_iter = itertools.islice(train_data_loader, effective_steps_per_epoch)
            train_total = effective_steps_per_epoch

        train_pbar = tqdm(
            train_iter,
            total=train_total,
            desc=f"Train {epoch + 1}/{args.epoch}",
            ncols=120,
            leave=False,
        )

        for points, target in train_pbar:
            points = points.float().cuda()  # (B, N, 9)
            target = target.long().cuda()   # (B, N)

            if args.boundary_coord_mode == "norm":
                boundary_coord = points[:, :, 6:9]
            else:
                boundary_coord = points[:, :, 0:3]

            points_trans = points.transpose(2, 1)  # (B, 9, N)

            optimizer.zero_grad()
            seg_pred, _ = classifier(points_trans)  # (B, N, C), log-softmax
            seg_pred_flat = seg_pred.contiguous().reshape(-1, NUM_CLASSES)
            target_flat = target.reshape(-1)

            main_loss = criterion(seg_pred_flat, target_flat, weight=weights)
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
                optimizer.zero_grad(set_to_none=True)
                continue

            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(adapter_params, max_norm=args.grad_clip)
            optimizer.step()
            scheduler.step()

            pred_choice = seg_pred_flat.detach().max(1)[1]
            total_correct += pred_choice.eq(target_flat).sum().item()
            total_seen += target_flat.shape[0]
            total_loss += loss.item()
            total_main_loss += main_loss.item()
            total_boundary_loss += boundary_loss.item()
            train_pbar.set_postfix(
                loss=f"{loss.item():.4f}",
                main=f"{main_loss.item():.4f}",
                bnd=f"{boundary_loss.item():.4f}",
                acc=f"{(total_correct / max(total_seen, 1)):.4f}",
                lr=f"{optimizer.param_groups[0]['lr']:.2e}",
            )

        denom = max(train_total, 1)
        log_string(f"Train loss: {total_loss / denom:.4f}")
        log_string(f"Train main loss: {total_main_loss / denom:.4f}")
        if boundary_criterion is not None:
            log_string(
                f"Train boundary loss: {total_boundary_loss / denom:.4f} "
                f"({'enabled' if boundary_enabled_this_epoch else 'disabled'})"
            )
        log_string(f"Train acc: {total_correct / max(total_seen, 1):.4f}")

        elapsed_min = (time.time() - epoch_start_time) / 60.0
        total_h = (time.time() - train_start_time) / 3600.0
        log_string(f"Time so far - Epoch: {elapsed_min:.2f} min | Total: {total_h:.2f} h")

        save_dict = {
            "epoch": epoch,
            "model_state_dict": classifier.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_iou": best_iou,
            "args": vars(args),
        }
        torch.save(save_dict, str(checkpoints_dir / "latest_model.pth"))

        do_eval = (
            (epoch + 1) % eval_every == 0
            or (args.eval_first_epoch and epoch == 0)
            or epoch == args.epoch - 1
        )
        if not do_eval:
            continue

        with torch.no_grad():
            classifier.eval()
            if boundary_criterion is not None:
                boundary_criterion.eval()

            total_correct, total_seen = 0, 0
            total_loss, total_main_loss, total_boundary_loss = 0.0, 0.0, 0.0
            total_seen_class = [0] * NUM_CLASSES
            total_correct_class = [0] * NUM_CLASSES
            total_iou_deno_class = [0] * NUM_CLASSES

            eval_pbar = tqdm(
                test_data_loader,
                total=len(test_data_loader),
                desc=f"Eval  {epoch + 1}/{args.epoch}",
                ncols=120,
                leave=False,
            )
            for points, target in eval_pbar:
                points = points.float().cuda()
                target = target.long().cuda()

                if args.boundary_coord_mode == "norm":
                    boundary_coord = points[:, :, 6:9]
                else:
                    boundary_coord = points[:, :, 0:3]

                points_trans = points.transpose(2, 1)
                seg_pred, _ = classifier(points_trans)
                seg_pred_flat = seg_pred.contiguous().reshape(-1, NUM_CLASSES)
                target_flat = target.reshape(-1)

                main_loss = criterion(seg_pred_flat, target_flat, weight=weights)
                boundary_loss = torch.tensor(0.0, device=main_loss.device)
                if boundary_criterion is not None:
                    boundary_loss = boundary_criterion(
                        log_prob=seg_pred,
                        target=target,
                        coords=boundary_coord,
                        class_weights=weights,
                    )
                loss = main_loss + boundary_loss

                pred_label = seg_pred.detach().cpu().numpy().argmax(2)
                target_np = target.detach().cpu().numpy()

                total_loss += loss.item()
                total_main_loss += main_loss.item()
                total_boundary_loss += boundary_loss.item()
                total_correct += np.sum(pred_label == target_np)
                total_seen += target_np.size

                for label_id in range(NUM_CLASSES):
                    total_seen_class[label_id] += np.sum(target_np == label_id)
                    total_correct_class[label_id] += np.sum(
                        (pred_label == label_id) & (target_np == label_id)
                    )
                    total_iou_deno_class[label_id] += np.sum(
                        (pred_label == label_id) | (target_np == label_id)
                    )

                eval_pbar.set_postfix(acc=f"{(total_correct / max(total_seen, 1)):.4f}")

            iou = np.array(total_correct_class) / (np.array(total_iou_deno_class, dtype=np.float64) + 1e-6)
            miou = float(np.mean(iou))

            eval_denom = max(len(test_data_loader), 1)
            log_string(f"Eval loss: {total_loss / eval_denom:.4f}")
            log_string(f"Eval main loss: {total_main_loss / eval_denom:.4f}")
            if boundary_criterion is not None:
                log_string(f"Eval boundary loss: {total_boundary_loss / eval_denom:.4f}")
            log_string(f"Eval acc: {total_correct / max(total_seen, 1):.4f}")

            iou_str = "--- Per-class IoU ---\n"
            for label_id in range(NUM_CLASSES):
                iou_str += f"  {seg_label_to_cat[label_id]:14s}: {iou[label_id]:.4f}\n"
            log_string(iou_str)
            log_string(f"Eval mIoU: {miou:.4f}")

            if miou > best_iou:
                best_iou = miou
                best_save_dict = {
                    "epoch": epoch,
                    "model_state_dict": classifier.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "best_iou": best_iou,
                    "args": vars(args),
                }
                torch.save(best_save_dict, str(checkpoints_dir / "best_model.pth"))
                log_string(f"Best mIoU updated: {best_iou:.4f}")
            else:
                log_string(f"Current best mIoU: {best_iou:.4f}")

    log_string(f"\nTraining finished. Best mIoU: {best_iou:.4f}")


if __name__ == "__main__":
    args = parse_args()
    main(args)
