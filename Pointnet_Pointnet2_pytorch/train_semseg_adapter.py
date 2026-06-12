"""
E8 训练脚本: PointNet++ (frozen) + Point Mamba Adapter
放置路径: train_semseg_adapter.py

运行方式:
  python train_semseg_adapter.py \
    --pretrained_path log/sem_seg/pointnet2_sem_seg/checkpoints/best_model.pth \
    --log_dir pointnet2_mamba_adapter \
    --epoch 800 \
    --learning_rate 1e-3 \
    --batch_size 16 \
    --num_point 4096 \
    --test_area 5 \
    --gpu 0
"""

import argparse
import os
import sys
import logging
import importlib
import shutil
import itertools
import numpy as np
from pathlib import Path
import time

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = BASE_DIR
sys.path.append(os.path.join(ROOT_DIR, 'models'))

from data_utils.S3DISDataLoader import S3DISDataset
import provider

classes = ['ceiling', 'floor', 'wall', 'beam', 'column', 'window', 'door',
           'table', 'chair', 'sofa', 'bookcase', 'board', 'clutter']
class2label = {cls: i for i, cls in enumerate(classes)}
seg_label_to_cat = {i: cat for i, cat in enumerate(class2label.keys())}
NUM_CLASSES = 13


def parse_args():
    parser = argparse.ArgumentParser('PointNet++ Mamba Adapter Training')
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--epoch', type=int, default=800)
    parser.add_argument('--num_point', type=int, default=4096)
    parser.add_argument('--gpu', type=str, default='0')
    parser.add_argument('--log_dir', type=str, default='pointnet2_mamba_adapter')
    parser.add_argument('--test_area', type=int, default=5)
    parser.add_argument('--pretrained_path', type=str, required=True,
                        help='PointNet++ 预训练权重路径')
    parser.add_argument('--adapter_dim', type=int, default=128)
    parser.add_argument('--num_mamba_layers', type=int, default=2)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--learning_rate', type=float, default=1e-3)
    parser.add_argument('--weight_decay', type=float, default=0.05)
    parser.add_argument('--sample_rate', type=float, default=1.0)
    parser.add_argument('--max_train_steps', type=int, default=0,
                        help='0 means use full epoch; >0 caps steps per epoch')
    parser.add_argument('--residual_warmup_epochs', type=int, default=20)
    parser.add_argument('--residual_max_scale', type=float, default=1.0)
    parser.add_argument('--num_workers', type=int, default=10)
    parser.add_argument('--prefetch_factor', type=int, default=4)
    parser.add_argument('--eval_every', type=int, default=10)
    parser.add_argument('--eval_first_epoch', action='store_true', default=False)
    return parser.parse_args()


def main(args):
    def log_string(s):
        logger.info(s)
        print(s)

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    experiment_dir = Path('log/sem_seg/') / args.log_dir
    experiment_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir = experiment_dir / 'checkpoints'
    checkpoints_dir.mkdir(exist_ok=True)
    log_dir = experiment_dir / 'logs'
    log_dir.mkdir(exist_ok=True)

    logger = logging.getLogger("Model")
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    file_handler = logging.FileHandler(str(log_dir / 'train.log'))
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    log_string(f'PARAMETER: {args}')

    # 复制模型文件
    model_src = os.path.join(ROOT_DIR, 'models', 'pointnet2_mamba_adapter.py')
    if os.path.exists(model_src):
        shutil.copy(model_src, str(log_dir))

    # ── 数据 ──────────────────────────────────────────────────
    root = 'data/stanford_indoor3d/'
    TRAIN_DATASET = S3DISDataset(
        split='train', data_root=root, num_point=args.num_point,
        test_area=args.test_area, block_size=1.0, sample_rate=args.sample_rate)
    TEST_DATASET = S3DISDataset(
        split='test', data_root=root, num_point=args.num_point,
        test_area=args.test_area, block_size=1.0, sample_rate=1.0)

    train_loader_kwargs = dict(
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )
    test_loader_kwargs = dict(
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )
    if args.num_workers > 0:
        train_loader_kwargs["persistent_workers"] = True
        test_loader_kwargs["persistent_workers"] = True
        train_loader_kwargs["prefetch_factor"] = args.prefetch_factor
        test_loader_kwargs["prefetch_factor"] = args.prefetch_factor

    trainDataLoader = DataLoader(TRAIN_DATASET, **train_loader_kwargs)
    testDataLoader = DataLoader(TEST_DATASET, **test_loader_kwargs)

    weights = torch.Tensor(TRAIN_DATASET.labelweights).cuda()
    log_string(f"类别权重: {weights.cpu().numpy()}")

    # ── 模型 ──────────────────────────────────────────────────
    MODEL = importlib.import_module('pointnet2_mamba_adapter')
    classifier = MODEL.get_model(
        NUM_CLASSES,
        adapter_dim=args.adapter_dim,
        num_mamba_layers=args.num_mamba_layers,
        dropout=args.dropout,
    ).cuda()
    classifier.load_pretrained_and_freeze(args.pretrained_path)
    criterion = MODEL.get_loss().cuda()

    adapter_params = [p for p in classifier.parameters() if p.requires_grad]
    if len(adapter_params) == 0:
        raise RuntimeError(
            "No trainable adapter parameters found. "
            "Please check freeze logic and adapter registration."
        )
    log_string(f"Adapter 参数量: "
               f"{sum(p.numel() for p in adapter_params) / 1e6:.2f}M")

    optimizer = optim.AdamW(
        adapter_params, lr=args.learning_rate,
        weight_decay=args.weight_decay, betas=(0.9, 0.999))

    effective_steps_per_epoch = len(trainDataLoader)
    if args.max_train_steps > 0:
        effective_steps_per_epoch = min(effective_steps_per_epoch, args.max_train_steps)

    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.learning_rate,
        epochs=args.epoch, steps_per_epoch=effective_steps_per_epoch,
        pct_start=0.05, anneal_strategy='cos',
        div_factor=25, final_div_factor=1000)

    # ── 恢复 ──────────────────────────────────────────────────
    start_epoch = 0
    best_iou = 0.0
    resume_path = checkpoints_dir / 'latest_model.pth'
    if resume_path.exists():
        log_string(f"恢复训练: {resume_path}")
        ckpt = torch.load(str(resume_path))
        start_epoch = ckpt['epoch'] + 1
        best_iou = ckpt.get('best_iou', 0.0)
        classifier.load_state_dict(ckpt['model_state_dict'])
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        if 'scheduler_state_dict' in ckpt:
            scheduler.load_state_dict(ckpt['scheduler_state_dict'])
        log_string(f"  从 epoch {start_epoch} 继续, best_iou={best_iou:.2f}")

    # ── 训练 ──────────────────────────────────────────────────
    EVAL_EVERY = args.eval_every
    train_start_time = time.time()
    log_string(f"Train samples: {len(TRAIN_DATASET)} | "
               f"Train steps/epoch: {len(trainDataLoader)} | "
               f"Workers: {args.num_workers}")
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
        log_string(f'\nEpoch {epoch+1}/{args.epoch}  '
                   f'lr={optimizer.param_groups[0]["lr"]:.2e}  '
                   f'residual_scale={residual_scale:.3f}')

        classifier.train()
        total_loss, total_correct, total_seen = 0.0, 0, 0

        train_iter = trainDataLoader
        train_total = len(trainDataLoader)
        if args.max_train_steps > 0:
            train_iter = itertools.islice(trainDataLoader, effective_steps_per_epoch)
            train_total = effective_steps_per_epoch

        train_pbar = tqdm(
            train_iter,
            total=train_total,
            desc=f"Train {epoch+1}/{args.epoch}",
            ncols=120,
            leave=False
        )
        for points, target in train_pbar:
            points = points.float().cuda().transpose(2, 1)  # (B,9,N)
            target = target.long().cuda()                     # (B,N)

            optimizer.zero_grad()
            seg_pred, _ = classifier(points)
            seg_pred = seg_pred.contiguous().reshape(-1, NUM_CLASSES)
            target_flat = target.reshape(-1)

            loss = criterion(seg_pred, target_flat, weight=weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter_params, max_norm=1.0)
            optimizer.step()
            scheduler.step()

            pred_choice = seg_pred.data.max(1)[1]
            total_correct += pred_choice.eq(target_flat).sum().item()
            total_seen += target_flat.shape[0]
            total_loss += loss.item()
            train_pbar.set_postfix(
                loss=f"{loss.item():.4f}",
                acc=f"{(total_correct / max(total_seen, 1)):.4f}",
                lr=f"{optimizer.param_groups[0]['lr']:.2e}"
            )

        log_string(f'Train loss: {total_loss/len(trainDataLoader):.4f}  '
                   f'acc: {total_correct/total_seen:.4f}')
        elapsed_min = (time.time() - epoch_start_time) / 60.0
        total_h = (time.time() - train_start_time) / 3600.0
        log_string(f'Time so far - Epoch: {elapsed_min:.2f} min | Total: {total_h:.2f} h')

        save_dict = {
            'epoch': epoch,
            'model_state_dict': classifier.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'best_iou': best_iou,
        }
        torch.save(save_dict, str(checkpoints_dir / 'latest_model.pth'))

        # ── 评估 ──────────────────────────────────────────────
        if (epoch + 1) % EVAL_EVERY == 0 or (args.eval_first_epoch and epoch == 0) or \
                epoch == args.epoch - 1:
            with torch.no_grad():
                classifier.eval()
                total_correct, total_seen = 0, 0
                total_seen_class = [0] * NUM_CLASSES
                total_correct_class = [0] * NUM_CLASSES
                total_iou_deno_class = [0] * NUM_CLASSES

                eval_pbar = tqdm(
                    testDataLoader,
                    total=len(testDataLoader),
                    desc=f"Eval  {epoch+1}/{args.epoch}",
                    ncols=120,
                    leave=False
                )
                for points, target in eval_pbar:
                    points = points.float().cuda().transpose(2, 1)
                    target = target.long().cuda()
                    seg_pred, _ = classifier(points)
                    pred_val = seg_pred.contiguous().cpu().numpy()
                    target_np = target.cpu().numpy()
                    pred_label = np.argmax(pred_val, 2)

                    total_correct += np.sum(pred_label == target_np)
                    total_seen += target_np.size

                    for l in range(NUM_CLASSES):
                        total_seen_class[l] += np.sum(target_np == l)
                        total_correct_class[l] += np.sum(
                            (pred_label == l) & (target_np == l))
                        total_iou_deno_class[l] += np.sum(
                            (pred_label == l) | (target_np == l))
                    eval_pbar.set_postfix(
                        acc=f"{(total_correct / max(total_seen, 1)):.4f}"
                    )

                IoU = np.array(total_correct_class) / (
                    np.array(total_iou_deno_class, dtype=np.float64) + 1e-6)
                mIoU = np.mean(IoU)

                iou_str = '--- Per-class IoU ---\n'
                for l in range(NUM_CLASSES):
                    iou_str += f'  {seg_label_to_cat[l]:14s}: {IoU[l]:.4f}\n'
                log_string(iou_str)
                log_string(f'Eval mIoU: {mIoU:.4f}  '
                           f'Acc: {total_correct/total_seen:.4f}')

                if mIoU > best_iou:
                    best_iou = mIoU
                    best_save_dict = {
                        'epoch': epoch,
                        'model_state_dict': classifier.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'scheduler_state_dict': scheduler.state_dict(),
                        'best_iou': best_iou,
                    }
                    torch.save(best_save_dict,
                               str(checkpoints_dir / 'best_model.pth'))
                    log_string(f' 最佳 mIoU: {best_iou:.4f}')

                log_string(f'当前最佳 mIoU: {best_iou:.4f}')

    log_string(f'\n训练完成! 最佳 mIoU: {best_iou:.4f}')


if __name__ == '__main__':
    args = parse_args()
    main(args)
