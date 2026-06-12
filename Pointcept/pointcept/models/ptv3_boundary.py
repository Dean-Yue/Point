"""
PTv3 + Boundary Loss 从头训练模型 (E6 专用)
放置路径: pointcept/models/ptv3_boundary.py

与 E1 唯一区别：加入 Boundary Loss
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import OrderedDict

from pointcept.models.builder import MODELS


# ═════════════════════════════════════════════════════════════════
# 1. 边界感知损失 (Boundary Loss)
# ═════════════════════════════════════════════════════════════════
class BoundaryLoss(nn.Module):
    """
    对处于类别交界处的点施加更高权重的 Cross-Entropy Loss.
    """
    def __init__(self, loss_weight=1.0, ignore_index=-1,
                 boundary_weight=3.0, knn_k=16, chunk_size=2048):
        super().__init__()
        self.loss_weight     = loss_weight
        self.ignore_index    = ignore_index
        self.boundary_weight = boundary_weight
        self.knn_k           = knn_k
        self.chunk_size      = chunk_size

    def _find_boundary_mask_pointops(self, coord, segment, offset):
        """使用 Pointcept 底层 CUDA 加速的 KNN (极速且防 OOM)"""
        N = coord.shape[0]
        k = min(self.knn_k, N - 1)
        if k <= 0:
            return torch.zeros(N, dtype=torch.bool, device=coord.device)

        # 直接调用 CUDA 级别的 KNN，offset 会自动隔离不同场景
        import pointops
        idx, _ = pointops.knn_query(k + 1, coord.float(), coord.float(), offset.int(), offset.int())
        idx = idx[:, 1:].long() # 排除自身

        valid   = (segment[idx] != self.ignore_index) & \
                  (segment.unsqueeze(1).expand_as(segment[idx]) != self.ignore_index)
        is_diff = (segment[idx] != segment.unsqueeze(1).expand_as(segment[idx])) & valid
        return is_diff.any(dim=1)

    def _find_boundary_mask_fallback(self, coord, segment, offset):
        """原生 PyTorch 循环兜底方案 (防止极个别环境缺失 pointops)"""
        N = coord.shape[0]
        boundary = torch.zeros(N, dtype=torch.bool, device=coord.device)
        k = min(self.knn_k, N - 1)
        if k <= 0: return boundary

        start = 0
        for end in offset.tolist():
            end = int(end)
            if end - start > 1:
                coord_b = coord[start:end].float()
                seg_b   = segment[start:end]
                N_b     = coord_b.shape[0]
                
                # 分块计算防止单场景显存炸裂
                for chunk_s in range(0, N_b, self.chunk_size):
                    chunk_e = min(chunk_s + self.chunk_size, N_b)
                    dist = torch.cdist(coord_b[chunk_s:chunk_e], coord_b)
                    _, idx = dist.topk(min(k, N_b - 1) + 1, dim=1, largest=False)
                    idx = idx[:, 1:] 
                    
                    seg_chunk = seg_b[chunk_s:chunk_e].unsqueeze(1).expand(-1, idx.shape[1])
                    neighbor_seg = seg_b[idx]
                    valid = (neighbor_seg != self.ignore_index) & (seg_chunk != self.ignore_index)
                    is_diff = (neighbor_seg != seg_chunk) & valid
                    boundary[start + chunk_s : start + chunk_e] = is_diff.any(dim=1)
            start = end
        return boundary

    def forward(self, logits, segment, coord=None, offset=None):
        if coord is None or offset is None:
            return self.loss_weight * F.cross_entropy(
                logits, segment, ignore_index=self.ignore_index)

        weight_map = torch.ones(segment.shape[0], device=logits.device)
        with torch.no_grad():
            try:
                # 尝试极速计算路径
                boundary_mask = self._find_boundary_mask_pointops(coord, segment, offset)
            except Exception as e:
                # 失败则无缝切回你严谨的循环分块逻辑
                boundary_mask = self._find_boundary_mask_fallback(coord, segment, offset)
                
            weight_map[boundary_mask] = self.boundary_weight

        loss_pp = F.cross_entropy(logits, segment,
                                  ignore_index=self.ignore_index, reduction='none')
        valid = segment != self.ignore_index
        return self.loss_weight * (loss_pp * weight_map)[valid].mean()


# ═════════════════════════════════════════════════════════════════
# 2. PTv3 + Boundary Loss Segmentor
# ═════════════════════════════════════════════════════════════════
@MODELS.register_module("PTv3BoundarySegmentor")
class PTv3BoundarySegmentor(nn.Module):
    """
    E6 专用：结构与 E1 的 DefaultSegmentorV2 等价，
    唯一差异是在 loss 中加入 BoundaryLoss.
    支持从头训练（backbone_ckpt=None）和加载权重微调两种模式.
    """
    def __init__(
        self,
        backbone_cfg,
        num_classes=13,
        backbone_out_channels=64,
        backbone_ckpt=None,
        freeze_backbone=False,
        loss_cfg=None,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.freeze_backbone = freeze_backbone

        # ── 构建骨干 ──
        self.backbone = MODELS.build(backbone_cfg)

        # ── 构建分类头 (与 DefaultSegmentorV2 一致) ──
        self.seg_head = nn.Linear(backbone_out_channels, num_classes)

        # ── 可选：加载预训练权重 ──
        if backbone_ckpt:
            self._load_ckpt(backbone_ckpt)

        # ── 冻结逻辑 ──
        if self.freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad_(False)
            print("[PTv3BoundarySegmentor] Backbone is frozen.")
        else:
            print("[PTv3BoundarySegmentor] All parameters are trainable.")

        # ── 构建损失函数 ──
        self.boundary_losses = nn.ModuleList()
        self.criteria_native = None

        if loss_cfg:
            from pointcept.models.losses import build_criteria
            loss_list = loss_cfg if isinstance(loss_cfg, list) else [loss_cfg]
            standard_losses = []
            for cfg_item in loss_list:
                if cfg_item.get('type') == 'BoundaryLoss':
                    self.boundary_losses.append(BoundaryLoss(
                        loss_weight=cfg_item.get('loss_weight', 1.0),
                        ignore_index=cfg_item.get('ignore_index', -1),
                        boundary_weight=cfg_item.get('boundary_weight', 3.0),
                        knn_k=cfg_item.get('knn_k', 16),
                        chunk_size=cfg_item.get('chunk_size', 2048),
                    ))
                else:
                    standard_losses.append(cfg_item)
            if standard_losses:
                self.criteria_native = build_criteria(standard_losses)

    def _load_ckpt(self, ckpt_path):
        """加载预训练权重（E6 从头训时不会调用此方法）"""
        print(f"[PTv3BoundarySegmentor] Loading weights from: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location='cpu')
        sd = ckpt.get('state_dict', ckpt)

        bb_sd  = OrderedDict()
        seg_sd = OrderedDict()

        for k, v in sd.items():
            clean_k = k[7:] if k.startswith('module.') else k
            if clean_k.startswith('backbone.'):
                bb_sd[clean_k[9:]] = v
            elif clean_k.startswith('seg_head.'):
                seg_sd[clean_k[9:]] = v
            else:
                bb_sd[clean_k] = v

        msg = self.backbone.load_state_dict(bb_sd, strict=False)
        print(f"  => backbone: {msg}")
        if seg_sd:
            self.seg_head.load_state_dict(seg_sd, strict=True)
            print("  => seg_head weights loaded.")

    def forward(self, input_dict):
        # 坐标和 offset 用于 Boundary Loss
        xyz    = input_dict.get('coord', None)
        offset = input_dict.get('offset', None)

        # 前向传播（与 DefaultSegmentorV2 一致）
        output = self.backbone(input_dict)
        feat = output.feat if hasattr(output, 'feat') else output['feat']
        logits = self.seg_head(feat)

        if self.training:
            loss = 0.0
            segment = input_dict['segment']
            if self.criteria_native is not None:
                loss += self.criteria_native(logits, segment)
            for bl in self.boundary_losses:
                loss += bl(logits, segment, coord=xyz, offset=offset)
            return dict(loss=loss)
        else:
            return dict(seg_logits=logits)