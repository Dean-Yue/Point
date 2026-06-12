"""
E8 测试脚本: PointNet++ + Mamba Adapter — Whole Scene Evaluation
放置路径: test_semseg_adapter.py

运行方式:
  python test_semseg_adapter.py \
    --log_dir pointnet2_mamba_adapter \
    --pretrained_path log/sem_seg/pointnet2_sem_seg/checkpoints/best_model.pth \
    --test_area 5 \
    --visual
"""

import argparse
import os
import sys
import logging
import importlib
import numpy as np
import torch
from pathlib import Path
from tqdm import tqdm

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = BASE_DIR
sys.path.append(os.path.join(ROOT_DIR, 'models'))

from data_utils.S3DISDataLoader import ScannetDatasetWholeScene
from data_utils.indoor3d_util import g_label2color

classes = ['ceiling', 'floor', 'wall', 'beam', 'column', 'window', 'door',
           'table', 'chair', 'sofa', 'bookcase', 'board', 'clutter']
class2label = {cls: i for i, cls in enumerate(classes)}
seg_label_to_cat = {i: cat for i, cat in enumerate(class2label.keys())}
NUM_CLASSES = 13


def parse_args():
    parser = argparse.ArgumentParser('PointNet++ Mamba Adapter Testing')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--gpu', type=str, default='0')
    parser.add_argument('--num_point', type=int, default=4096)
    parser.add_argument('--log_dir', type=str, required=True)
    parser.add_argument('--pretrained_path', type=str, required=True,
                        help='PointNet++ 预训练权重 (用于初始化骨干)')
    parser.add_argument('--visual', action='store_true', default=False)
    parser.add_argument('--test_area', type=int, default=5)
    parser.add_argument('--num_votes', type=int, default=3)
    parser.add_argument('--adapter_dim', type=int, default=128)
    parser.add_argument('--num_mamba_layers', type=int, default=2)
    parser.add_argument('--dropout', type=float, default=0.1)
    return parser.parse_args()


def add_vote(vote_label_pool, point_idx, pred_label, weight):
    B, N = pred_label.shape
    for b in range(B):
        for n in range(N):
            if weight[b, n] != 0 and not np.isinf(weight[b, n]):
                vote_label_pool[int(point_idx[b, n]),
                                int(pred_label[b, n])] += 1
    return vote_label_pool


def main(args):
    def log_string(s):
        logger.info(s)
        print(s)

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    experiment_dir = 'log/sem_seg/' + args.log_dir
    visual_dir = Path(experiment_dir) / 'visual'
    visual_dir.mkdir(exist_ok=True)

    logger = logging.getLogger("Model")
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    file_handler = logging.FileHandler(f'{experiment_dir}/eval.txt')
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    log_string(f'PARAMETER: {args}')

    BATCH_SIZE = args.batch_size
    NUM_POINT = args.num_point

    root = 'data/stanford_indoor3d/'
    TEST_DATASET = ScannetDatasetWholeScene(
        root, split='test', test_area=args.test_area, block_points=NUM_POINT)
    log_string(f"测试数据量: {len(TEST_DATASET)}")

    # ── 加载模型 ──────────────────────────────────────────────
    MODEL = importlib.import_module('pointnet2_mamba_adapter')
    classifier = MODEL.get_model(
        NUM_CLASSES,
        adapter_dim=args.adapter_dim,
        num_mamba_layers=args.num_mamba_layers,
        dropout=args.dropout,
    ).cuda()

    # 先加载骨干预训练权重 (初始化骨干结构)
    classifier.load_pretrained_and_freeze(args.pretrained_path)

    # 再加载 adapter 训练好的完整 checkpoint
    ckpt_path = os.path.join(experiment_dir, 'checkpoints', 'best_model.pth')
    checkpoint = torch.load(ckpt_path, map_location='cpu')
    classifier.load_state_dict(checkpoint['model_state_dict'])
    log_string(f"加载 checkpoint: {ckpt_path}")

    classifier = classifier.eval()

    with torch.no_grad():
        scene_id = TEST_DATASET.file_list
        scene_id = [x[:-4] for x in scene_id]
        num_batches = len(TEST_DATASET)

        total_seen_class = [0] * NUM_CLASSES
        total_correct_class = [0] * NUM_CLASSES
        total_iou_deno_class = [0] * NUM_CLASSES

        log_string('---- EVALUATION WHOLE SCENE ----')

        for batch_idx in range(num_batches):
            print(f"Inference [{batch_idx+1}/{num_batches}] "
                  f"{scene_id[batch_idx]} ...")

            total_seen_class_tmp = [0] * NUM_CLASSES
            total_correct_class_tmp = [0] * NUM_CLASSES
            total_iou_deno_class_tmp = [0] * NUM_CLASSES

            if args.visual:
                fout = open(str(visual_dir / f'{scene_id[batch_idx]}_pred.obj'), 'w')
                fout_gt = open(str(visual_dir / f'{scene_id[batch_idx]}_gt.obj'), 'w')

            whole_scene_data = TEST_DATASET.scene_points_list[batch_idx]
            whole_scene_label = TEST_DATASET.semantic_labels_list[batch_idx]
            vote_label_pool = np.zeros((whole_scene_label.shape[0], NUM_CLASSES))

            for _ in tqdm(range(args.num_votes), total=args.num_votes):
                scene_data, scene_label, scene_smpw, scene_point_index = \
                    TEST_DATASET[batch_idx]
                num_blocks = scene_data.shape[0]
                s_batch_num = (num_blocks + BATCH_SIZE - 1) // BATCH_SIZE
                batch_data = np.zeros((BATCH_SIZE, NUM_POINT, 9))
                batch_label = np.zeros((BATCH_SIZE, NUM_POINT))
                batch_point_index = np.zeros((BATCH_SIZE, NUM_POINT))
                batch_smpw = np.zeros((BATCH_SIZE, NUM_POINT))

                for sbatch in range(s_batch_num):
                    start_idx = sbatch * BATCH_SIZE
                    end_idx = min((sbatch + 1) * BATCH_SIZE, num_blocks)
                    real_batch_size = end_idx - start_idx
                    batch_data[0:real_batch_size] = scene_data[start_idx:end_idx]
                    batch_label[0:real_batch_size] = scene_label[start_idx:end_idx]
                    batch_point_index[0:real_batch_size] = \
                        scene_point_index[start_idx:end_idx]
                    batch_smpw[0:real_batch_size] = scene_smpw[start_idx:end_idx]
                    batch_data[:, :, 3:6] /= 1.0

                    torch_data = torch.Tensor(batch_data).float().cuda()
                    torch_data = torch_data.transpose(2, 1)
                    seg_pred, _ = classifier(torch_data)
                    batch_pred_label = seg_pred.contiguous().cpu().data \
                        .max(2)[1].numpy()

                    vote_label_pool = add_vote(
                        vote_label_pool,
                        batch_point_index[0:real_batch_size],
                        batch_pred_label[0:real_batch_size],
                        batch_smpw[0:real_batch_size])

            pred_label = np.argmax(vote_label_pool, 1)

            for l in range(NUM_CLASSES):
                total_seen_class_tmp[l] += np.sum(whole_scene_label == l)
                total_correct_class_tmp[l] += np.sum(
                    (pred_label == l) & (whole_scene_label == l))
                total_iou_deno_class_tmp[l] += np.sum(
                    (pred_label == l) | (whole_scene_label == l))
                total_seen_class[l] += total_seen_class_tmp[l]
                total_correct_class[l] += total_correct_class_tmp[l]
                total_iou_deno_class[l] += total_iou_deno_class_tmp[l]

            iou_map = np.array(total_correct_class_tmp) / (
                np.array(total_iou_deno_class_tmp, dtype=np.float64) + 1e-6)
            arr = np.array(total_seen_class_tmp)
            tmp_iou = np.mean(iou_map[arr != 0])
            log_string(f'Mean IoU of {scene_id[batch_idx]}: {tmp_iou:.4f}')

            # 保存预测
            filename = str(visual_dir / f'{scene_id[batch_idx]}.txt')
            with open(filename, 'w') as pl_save:
                for i in pred_label:
                    pl_save.write(str(int(i)) + '\n')

            if args.visual:
                for i in range(whole_scene_label.shape[0]):
                    color = g_label2color[pred_label[i]]
                    color_gt = g_label2color[whole_scene_label[i]]
                    fout.write('v %f %f %f %d %d %d\n' % (
                        whole_scene_data[i, 0], whole_scene_data[i, 1],
                        whole_scene_data[i, 2],
                        color[0], color[1], color[2]))
                    fout_gt.write('v %f %f %f %d %d %d\n' % (
                        whole_scene_data[i, 0], whole_scene_data[i, 1],
                        whole_scene_data[i, 2],
                        color_gt[0], color_gt[1], color_gt[2]))
                fout.close()
                fout_gt.close()

        IoU = np.array(total_correct_class) / (
            np.array(total_iou_deno_class, dtype=np.float64) + 1e-6)
        iou_str = '------- IoU --------\n'
        for l in range(NUM_CLASSES):
            iou_str += 'class %s, IoU: %.3f \n' % (
                seg_label_to_cat[l] + ' ' * (14 - len(seg_label_to_cat[l])),
                IoU[l])
        log_string(iou_str)
        log_string(f'eval point avg class IoU: {np.mean(IoU):.4f}')
        log_string(f'eval whole scene point avg class acc: '
                   f'{np.mean(np.array(total_correct_class) / (np.array(total_seen_class, dtype=np.float64) + 1e-6)):.4f}')
        log_string(f'eval whole scene point accuracy: '
                   f'{np.sum(total_correct_class) / float(np.sum(total_seen_class) + 1e-6):.4f}')
        print("Done!")


if __name__ == '__main__':
    args = parse_args()
    main(args)
