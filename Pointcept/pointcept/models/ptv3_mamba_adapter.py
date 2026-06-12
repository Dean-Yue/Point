"""
PTv3 + Multi-Scale Bi-Mamba Adapter — V3-E5 (Adapter + Boundary Loss)
放置路径: pointcept/models/ptv3_mamba_adapter.py

基于 V3 的全部设计, 唯一变化:
  - BoundaryLoss 从 O(N²) cdist KNN 替换为 E3 验证的 O(N) grid_coord 哈希方案
  - forward 传递 grid_coord 而非 coord 给 BoundaryLoss
  - 消除 OOM 风险, 与 E3 的边界检测逻辑完全一致
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import os
os.environ.setdefault("SPCONV_ALGO", "native")
from collections import OrderedDict

from pointcept.models.builder import MODELS

try:
    from mamba_ssm import Mamba
except ImportError:
    raise ImportError("请先安装: pip install mamba-ssm")

try:
    import pointops
    HAS_POINTOPS = True
except ImportError:
    HAS_POINTOPS = False
    print("[警告] pointops 未找到，将使用 PyTorch 原生 KNN 插值")


# ═════════════════════════════════════════════════════════════════
# 1. KNN 特征插值（不变）
# ═════════════════════════════════════════════════════════════════

def knn_interpolate_pointops(feat_sub, xyz_sub, xyz_full,
                              offset_sub, offset_full, k=3):
    return pointops.interpolation(
        xyz_sub.contiguous().float(),
        xyz_full.contiguous().float(),
        feat_sub.contiguous().float(),
        offset_sub.int(),
        offset_full.int(),
        k,
    )


def knn_interpolate_torch(feat_sub, xyz_sub, xyz_full,
                           offset_sub, offset_full, k=3):
    """带 offset 隔离的逐 batch KNN 插值（纯 PyTorch 实现）"""
    N, C = xyz_full.shape[0], feat_sub.shape[1]
    feat_up = torch.zeros(N, C, device=feat_sub.device, dtype=feat_sub.dtype)

    os_sub_list  = offset_sub.tolist()  if isinstance(offset_sub,  torch.Tensor) else offset_sub
    os_full_list = offset_full.tolist() if isinstance(offset_full, torch.Tensor) else offset_full

    start_sub, start_full = 0, 0
    for os_sub, os_full in zip(os_sub_list, os_full_list):
        xyz_sub_b  = xyz_sub[start_sub:os_sub]
        xyz_full_b = xyz_full[start_full:os_full]
        feat_sub_b = feat_sub[start_sub:os_sub]

        if xyz_full_b.shape[0] > 0 and xyz_sub_b.shape[0] > 0:
            dist2    = torch.cdist(xyz_full_b.float(), xyz_sub_b.float()).pow(2)
            actual_k = min(k, xyz_sub_b.shape[0])
            knn_dist2, knn_idx = dist2.topk(actual_k, dim=1, largest=False)
            weight = 1.0 / (knn_dist2 + 1e-8)
            weight = weight / weight.sum(dim=1, keepdim=True)
            feat_up[start_full:os_full] = (
                weight.unsqueeze(-1) * feat_sub_b[knn_idx]
            ).sum(dim=1)

        start_sub, start_full = os_sub, os_full
    return feat_up


def interpolate_to_original(feat_sub, xyz_sub, xyz_full,
                             offset_sub, offset_full, k=3):
    if HAS_POINTOPS:
        return knn_interpolate_pointops(feat_sub, xyz_sub, xyz_full,
                                        offset_sub, offset_full, k)
    return knn_interpolate_torch(feat_sub, xyz_sub, xyz_full,
                                  offset_sub, offset_full, k)


# ═════════════════════════════════════════════════════════════════
# 2. Forward Hook 特征提取器（不变）
# ═════════════════════════════════════════════════════════════════

class PointceptFeatureExtractor:
    def __init__(self):
        self.features = OrderedDict()
        self._hooks   = []

    def register(self, model, layer_cfg):
        named_modules = dict(model.named_modules())
        for hook_name, layer_path in layer_cfg:
            if layer_path not in named_modules:
                raise KeyError(
                    f"[FeatureExtractor] 找不到层 '{layer_path}'\n"
                    f"可用层（前20）: {list(named_modules.keys())[:20]}"
                )

            def make_hook(name):
                def hook_fn(module, inp, output):
                    if hasattr(output, 'feat') and hasattr(output, 'coord'):
                        self.features[name] = {
                            'feat':   output.feat.detach(),
                            'coord':  output.coord.detach(),
                            'offset': output.offset.detach(),
                        }
                    elif isinstance(output, dict):
                        self.features[name] = {
                            'feat':   output['feat'].detach(),
                            'coord':  output['coord'].detach(),
                            'offset': output.get('offset', None),
                        }
                    else:
                        raise ValueError(
                            f"Hook '{name}' 无法解析输出类型 {type(output)}")
                return hook_fn

            h = named_modules[layer_path].register_forward_hook(
                    make_hook(hook_name))
            self._hooks.append(h)

    def clear(self):
        self.features.clear()

    def remove_all(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()


# ═════════════════════════════════════════════════════════════════
# 3. Z-order 空间排序（不变）
# ═════════════════════════════════════════════════════════════════

def zorder_sort(xyz: torch.Tensor) -> torch.Tensor:
    xyz_f = xyz.detach().float()
    mn, mx = xyz_f.min(0).values, xyz_f.max(0).values
    xyz_i  = ((xyz_f - mn) / (mx - mn + 1e-8) * 1023).long().clamp(0, 1023)
    x, y, z = xyz_i[:, 0], xyz_i[:, 1], xyz_i[:, 2]

    def spread(v):
        v = v & 0x3FF
        v = (v | (v << 16)) & 0xFF0000FF
        v = (v | (v << 8))  & 0x0F00F00F
        v = (v | (v << 4))  & 0xC30C30C3
        v = (v | (v << 2))  & 0x49249249
        return v

    return torch.argsort(spread(x) | (spread(y) << 1) | (spread(z) << 2))


# ═════════════════════════════════════════════════════════════════
# 4. 边界感知损失 — O(N) grid_coord 版（移植自 E3, 替代 cdist KNN）
# ═════════════════════════════════════════════════════════════════

class BoundaryLoss(nn.Module):
    """
    O(N) 边界感知损失 — 移植自 E3, 针对 Adapter 场景优化.

    关键改进 (E5v2):
      1. warmup_iters: 前 N 个 iteration 不施加边界惩罚,
         让 adapter 先自由学习通用残差, 再逐步引入边界约束.
         warmup 期间 boundary_weight 从 1.0 线性爬升到目标值.
      2. 建议 adapter 场景用较低的 boundary_weight (1.5~2.0)
         和 loss_weight (0.3~0.5), 避免小模型梯度过载.
    """
    def __init__(self, loss_weight=1.0, ignore_index=-1,
                 boundary_weight=3.0, warmup_iters=0, **kwargs):
        super().__init__()
        self.loss_weight        = loss_weight
        self.ignore_index       = ignore_index
        self.boundary_weight    = boundary_weight
        self.warmup_iters       = warmup_iters
        self.register_buffer('_step', torch.tensor(0, dtype=torch.long),
                             persistent=False)

        # 6-连通邻域 (面邻接)
        self.register_buffer(
            '_offsets',
            torch.tensor([[1,0,0],[-1,0,0],
                          [0,1,0],[0,-1,0],
                          [0,0,1],[0,0,-1]], dtype=torch.long),
            persistent=False,
        )
        self._P = (73856093, 19349669, 83492791)

    def _get_current_weight(self):
        """warmup 期间从 1.0 线性爬升到 boundary_weight"""
        if self.warmup_iters <= 0:
            return self.boundary_weight
        progress = min(self._step.item() / self.warmup_iters, 1.0)
        return 1.0 + (self.boundary_weight - 1.0) * progress

    def _find_boundary_mask(self, grid_coord, segment):
        N = grid_coord.shape[0]
        device = grid_coord.device
        P1, P2, P3 = self._P

        gc = grid_coord.long()
        M = max(N * 2, 1)

        keys = ((gc[:, 0] * P1) ^ (gc[:, 1] * P2) ^ (gc[:, 2] * P3)) % M

        hash_seg   = torch.full((M,), self.ignore_index, device=device, dtype=segment.dtype)
        hash_coord = torch.zeros((M, 3), device=device, dtype=gc.dtype)
        hash_seg[keys]   = segment
        hash_coord[keys] = gc

        boundary   = torch.zeros(N, dtype=torch.bool, device=device)
        valid_self = (segment != self.ignore_index)

        for off in self._offsets:
            nb_gc   = gc + off.unsqueeze(0)
            nb_keys = ((nb_gc[:, 0] * P1) ^ (nb_gc[:, 1] * P2) ^ (nb_gc[:, 2] * P3)) % M
            nb_seg  = hash_seg[nb_keys]
            coord_match = (hash_coord[nb_keys] == nb_gc).all(dim=1)
            has_diff = (nb_seg != segment) & (nb_seg != self.ignore_index) \
                       & valid_self & coord_match
            boundary = boundary | has_diff

        return boundary

    def forward(self, logits, segment, grid_coord=None):
        if self.training:
            self._step += 1

        if grid_coord is None:
            return self.loss_weight * F.cross_entropy(
                logits, segment, ignore_index=self.ignore_index)

        cur_bw = self._get_current_weight()

        weight_map = torch.ones(segment.shape[0], device=logits.device)
        with torch.no_grad():
            boundary_mask = self._find_boundary_mask(grid_coord, segment)
            weight_map[boundary_mask] = cur_bw

        loss_pp = F.cross_entropy(logits, segment,
                                  ignore_index=self.ignore_index, reduction='none')
        valid = segment != self.ignore_index
        return self.loss_weight * (loss_pp * weight_map)[valid].mean()


# ═════════════════════════════════════════════════════════════════
# 5. 【新】Gated Concat Fusion — 约束 1
# ═════════════════════════════════════════════════════════════════

class GatedConcatFusion(nn.Module):
    """
    多尺度门控拼接融合。

    设计思路：
    1. 每个尺度先投影到统一维度 adapter_dim
    2. 拼接所有尺度 → (N, num_scales * adapter_dim)
    3. 1x1 线性压缩回 adapter_dim（保留信息，不丢失）
    4. 每个尺度有独立的 sigmoid gate，学习加权
       - dec0（边缘特征）的 gate bias 初始化为 +1（偏向保留）
       - 高层语义的 gate bias 初始化为 0（中性）
    """
    def __init__(self, in_dims, adapter_dim, edge_scale_idx=-1):
        """
        Args:
            in_dims: 各尺度的输入通道数 list，如 [256, 64, 64]
            adapter_dim: 统一的 adapter 维度
            edge_scale_idx: 边缘（全分辨率）尺度的索引，默认 -1（最后一个）
        """
        super().__init__()
        self.num_scales  = len(in_dims)
        self.adapter_dim = adapter_dim

        # 逐尺度投影
        self.projections = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d, adapter_dim),
                nn.LayerNorm(adapter_dim),
                nn.GELU(),
            )
            for d in in_dims
        ])

        # 拼接后的压缩层
        self.compress = nn.Sequential(
            nn.Linear(self.num_scales * adapter_dim, adapter_dim),
            nn.LayerNorm(adapter_dim),
            nn.GELU(),
        )

        # 逐尺度 gate（学习每个尺度的重要性）
        self.gates = nn.ModuleList([
            nn.Linear(adapter_dim, adapter_dim) for _ in range(self.num_scales)
        ])

        # 初始化 gate：边缘尺度 bias=+1（偏向保留），其余 bias=0
        edge_idx = edge_scale_idx if edge_scale_idx >= 0 else self.num_scales + edge_scale_idx
        for i, gate in enumerate(self.gates):
            nn.init.zeros_(gate.weight)
            if i == edge_idx:
                nn.init.constant_(gate.bias, 1.0)   # dec0 边缘特征偏向保留
            else:
                nn.init.zeros_(gate.bias)            # 语义尺度中性开始

    def forward(self, feature_list):
        """
        Args:
            feature_list: [(N, d0), (N, d1), ...] — 已对齐到全分辨率
        Returns:
            (N, adapter_dim) 融合特征
        """
        # 投影到统一维度
        projected = [proj(f) for proj, f in zip(self.projections, feature_list)]

        # 拼接 + 压缩
        concat_feat = torch.cat(projected, dim=-1)   # (N, num_scales * D)
        compressed  = self.compress(concat_feat)      # (N, D)

        # 门控加权：每个尺度独立控制对 compressed 的贡献
        gated = sum(
            torch.sigmoid(gate(proj)) * compressed
            for gate, proj in zip(self.gates, projected)
        ) / self.num_scales                           # (N, D)

        return gated


# ═════════════════════════════════════════════════════════════════
# 6. 【新】Bi-directional Mamba Block — 约束 2
# ═════════════════════════════════════════════════════════════════

class BiMambaBlock(nn.Module):
    """
    双向 Mamba：对同一序列分别做 Forward 和 Backward（flip）Mamba，
    两路取均值。对抗 Z 曲线的空间撕裂，确保远距离上下文双向可达。
    """
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.mamba_fwd = Mamba(
            d_model=d_model, d_state=d_state,
            d_conv=d_conv, expand=expand,
        )
        self.mamba_bwd = Mamba(
            d_model=d_model, d_state=d_state,
            d_conv=d_conv, expand=expand,
        )

    def forward(self, x):
        """
        Args:
            x: (1, N, D) — 已按 Z-order 排序
        Returns:
            (1, N, D) — 双向 Mamba 后的特征（含残差）
        """
        normed = self.norm(x)

        # Forward pass
        out_fwd = self.mamba_fwd(normed)             # (1, N, D)

        # Backward pass：翻转序列 → Mamba → 翻转回来
        out_bwd = self.mamba_bwd(normed.flip(1)).flip(1)  # (1, N, D)

        # 双向融合 + 残差
        return x + 0.5 * (out_fwd + out_bwd)


# ═════════════════════════════════════════════════════════════════
# 7. 【新】Zero-Init Residual Head — 约束 3
# ═════════════════════════════════════════════════════════════════

class ZeroInitResidualHead(nn.Module):
    """
    残差分类头：输出 residual logits，加到 base_logits 上。

    关键：最后一层 Linear 的 weight 和 bias 全部 zero-init，
    确保 epoch 0 时输出恒为 0 → final = base_logits + 0 = base_logits。
    """
    def __init__(self, adapter_dim, num_classes, dropout=0.1):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(adapter_dim, adapter_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(adapter_dim // 2, num_classes),  # ← 这层 zero-init
        )
        # Zero-init 最后一层
        last_linear = self.head[-1]
        nn.init.zeros_(last_linear.weight)
        nn.init.zeros_(last_linear.bias)

    def forward(self, x):
        """
        Args:
            x: (N, adapter_dim)
        Returns:
            (N, num_classes) — residual logits，初始为全 0
        """
        return self.head(x)


# ═════════════════════════════════════════════════════════════════
# 8. 【新】Multi-Scale Bi-Mamba Adapter（组合模块）
# ═════════════════════════════════════════════════════════════════

class MultiScaleBiMambaAdapter(nn.Module):
    """
    完整 Adapter 流水线：
    feature_list → GatedConcatFusion → Z-order sort → BiMamba x L → unsort
                                                                  → ZeroInitHead
                                                                  → residual_logits
    """
    def __init__(self, in_dims, adapter_dim=128, num_classes=13,
                 num_mamba_layers=2, d_state=16, d_conv=4, expand=2,
                 dropout=0.1):
        super().__init__()
        self.adapter_dim = adapter_dim

        # 约束 1: 门控拼接融合
        self.fusion = GatedConcatFusion(in_dims, adapter_dim, edge_scale_idx=-1)

        # 约束 2: 双向 Mamba 层
        self.bi_mamba_layers = nn.ModuleList([
            BiMambaBlock(adapter_dim, d_state=d_state,
                         d_conv=d_conv, expand=expand)
            for _ in range(num_mamba_layers)
        ])

        # 约束 3: 零初始化残差头
        self.residual_head = ZeroInitResidualHead(
            adapter_dim, num_classes, dropout=dropout)

    def forward(self, feature_list, xyz):
        """
        Args:
            feature_list: list of (N, C_i) — 各尺度特征，已对齐到全分辨率
            xyz: (N, 3) — 全分辨率点坐标
        Returns:
            (N, num_classes) — residual logits（epoch 0 = 全 0）
        """
        # 门控融合
        fused = self.fusion(feature_list)             # (N, D)

        # Z-order 排序 → 1D 序列
        order   = zorder_sort(xyz)
        x_seq   = fused[order].unsqueeze(0)           # (1, N, D)

        # 双向 Mamba 堆叠
        for bi_mamba in self.bi_mamba_layers:
            x_seq = bi_mamba(x_seq)

        # 还原原始顺序
        final_feat = x_seq.squeeze(0)[torch.argsort(order)]  # (N, D)

        # 残差 logits
        return self.residual_head(final_feat)         # (N, C)


# ═════════════════════════════════════════════════════════════════
# 9. 完整模型
# ═════════════════════════════════════════════════════════════════

@MODELS.register_module("PTv3MambaAdapter")
class PTv3MambaAdapter(nn.Module):
    """
    冻结 PTv3 骨干 + 轻量级 Multi-Scale Bi-Mamba Adapter

    关键机制：
    - frozen_seg_head 提供 base_logits（保底 69 mIoU）
    - Adapter 只学习 residual_logits（zero-init，从 0 起步）
    - final_logits = base_logits + residual_logits
    """

    def __init__(
        self,
        backbone_cfg,
        backbone_ckpt=None,
        freeze_backbone=True,
        hook_layer_cfg=None,
        in_dims=None,
        adapter_dim=128,
        num_classes=13,
        num_mamba_layers=2,
        interp_k=3,
        loss_cfg=None,
        d_state=16,
        d_conv=4,
        expand=2,
        dropout=0.1,
    ):
        super().__init__()
        self.interp_k    = interp_k
        self.num_classes = num_classes
        self._first_fwd  = True

        # ── 骨干 ──────────────────────────────────────────────────
        self.backbone = MODELS.build(backbone_cfg)

        # ── 冻结的原始分类头（从 checkpoint 加载）────────────────
        #    Pointcept 的 DefaultSegmentor 中 seg_head 通常是
        #    nn.Linear(backbone_out_channels, num_classes)
        #    这里用 dec_channels[0]（dec0 输出维度）作为 in_features
        dec0_channels = backbone_cfg.get('dec_channels', [64, 64, 128, 256])[0]
        self.frozen_seg_head = nn.Linear(dec0_channels, num_classes)

        if backbone_ckpt:
            self._load_backbone_and_seghead(backbone_ckpt, dec0_channels)

        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad_(False)
            for p in self.frozen_seg_head.parameters():
                p.requires_grad_(False)

        # ── Hook ──────────────────────────────────────────────────
        if hook_layer_cfg is None:
            hook_layer_cfg = [
                ["f3", "backbone.dec.dec3.block1"],
                ["f1", "backbone.dec.dec1.block1"],
                ["f0", "backbone.dec.dec0.block1"],
            ]
        self.hook_names = [c[0] for c in hook_layer_cfg]
        self.extractor  = PointceptFeatureExtractor()
        self.extractor.register(self, hook_layer_cfg)

        # ── Adapter ───────────────────────────────────────────────
        if in_dims is None:
            in_dims = [256, 64, 64]
        self.adapter = MultiScaleBiMambaAdapter(
            in_dims=in_dims,
            adapter_dim=adapter_dim,
            num_classes=num_classes,
            num_mamba_layers=num_mamba_layers,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            dropout=dropout,
        )

        # ── 损失函数 ──────────────────────────────────────────────
        # Pointcept 的 build_criteria 返回 Criteria 对象（非 nn.Module），
        # 所以不能放进 nn.ModuleList。我们用两个容器分别管理：
        #   - self.boundary_losses: nn.ModuleList（BoundaryLoss 是 nn.Module）
        #   - self.criteria_native: 普通 Python 对象（Pointcept Criteria）
        self.boundary_losses = nn.ModuleList()
        self.criteria_native = None  # Pointcept 原生 Criteria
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
                        warmup_iters=cfg_item.get('warmup_iters', 0),
                    ))
                else:
                    standard_losses.append(cfg_item)

            # 把所有原生 loss 作为完整列表一次性传给 Pointcept 解析器
            if standard_losses:
                self.criteria_native = build_criteria(standard_losses)

        # ── 打印统计 ─────────────────────────────────────────────
        adapter_params = sum(p.numel() for p in self.adapter.parameters()
                             if p.requires_grad)
        frozen_params  = sum(p.numel() for p in self.backbone.parameters()) + \
                         sum(p.numel() for p in self.frozen_seg_head.parameters())
        print(f"\n{'='*60}")
        print(f"[PTv3MambaAdapter V3] 架构总览")
        print(f"  Adapter 可训练参数: {adapter_params/1e6:.2f}M")
        print(f"  冻结参数 (骨干+seg_head): {frozen_params/1e6:.2f}M")
        print(f"  Hook 位置: {[c[1] for c in hook_layer_cfg]}")
        print(f"  Fusion: GatedConcatFusion (in_dims={in_dims} → {adapter_dim})")
        print(f"  Mamba: BiMamba x {num_mamba_layers}")
        print(f"  Residual: ZeroInit (epoch 0 → base_logits only)")
        print(f"{'='*60}\n")

    # ──────────────────────────────────────────────────────────────
    # Checkpoint 加载
    # ──────────────────────────────────────────────────────────────

    def _load_backbone_and_seghead(self, ckpt_path, dec0_channels):
        """
        从 checkpoint 加载骨干权重 + 原始 seg_head 权重。

        Pointcept 的 DefaultSegmentor 格式:
          state_dict = {'backbone.xxx': ..., 'seg_head.weight': ..., 'seg_head.bias': ...}

        两阶段回退：
          阶段 1: 有 'backbone.' 前缀 → 分离骨干和 seg_head
          阶段 2: 无前缀 → 全部加载到骨干（seg_head 用 Kaiming init）
        """
        ckpt = torch.load(ckpt_path, map_location='cpu')
        sd   = ckpt.get('state_dict', ckpt)
        sd   = OrderedDict(
            (k[7:] if k.startswith('module.') else k, v)
            for k, v in sd.items()
        )

        # 分离骨干参数和 seg_head 参数
        bb_sd      = OrderedDict()
        seghead_sd = OrderedDict()

        for k, v in sd.items():
            if k.startswith('backbone.'):
                bb_sd[k[9:]] = v        # 去掉 'backbone.' 前缀
            elif k.startswith('seg_head.'):
                seghead_sd[k[9:]] = v    # 去掉 'seg_head.' 前缀

        # ── 加载骨干 ───────────────────────────────────────────
        if len(bb_sd) == 0:
            print("[load_ckpt] 无 'backbone.' 前缀，回退到直接加载 ...")
            bb_sd = OrderedDict(
                (k, v) for k, v in sd.items()
                if not k.startswith('seg_head.')
            )
        missing, unexpected = self.backbone.load_state_dict(bb_sd, strict=False)
        loaded = len(bb_sd) - len(unexpected)
        print(f"[load_ckpt] 骨干: 加载 {loaded}/{len(bb_sd)} 个参数组"
              f"  |  missing={len(missing)}, unexpected={len(unexpected)}")

        backbone_total = sum(1 for _ in self.backbone.parameters())
        if len(missing) > backbone_total * 0.3:
            print("  ⚠️  大量骨干参数未加载！请确认 backbone_ckpt 路径正确。")
            print(f"  Missing (前5): {missing[:5]}")

        # ── 加载 seg_head ──────────────────────────────────────
        if len(seghead_sd) > 0:
            try:
                self.frozen_seg_head.load_state_dict(seghead_sd, strict=True)
                print(f"[load_ckpt] seg_head: 成功加载 {len(seghead_sd)} 个参数组"
                      f" (in={self.frozen_seg_head.in_features},"
                      f" out={self.frozen_seg_head.out_features})")
            except Exception as e:
                print(f"[load_ckpt] ⚠️ seg_head 加载失败: {e}")
                print("  将使用随机初始化的 seg_head（会影响 epoch 0 基准）")
        else:
            print("[load_ckpt] ⚠️ checkpoint 中无 'seg_head.' 参数")
            print("  frozen_seg_head 使用 Kaiming 初始化（epoch 0 基准可能偏低）")

    # ──────────────────────────────────────────────────────────────
    # 上采样特征
    # ──────────────────────────────────────────────────────────────

    def _upsample_features(self, xyz_full, offset_full):
        feat_list = []
        for name in self.hook_names:
            cached     = self.extractor.features[name]
            feat_sub   = cached['feat']
            xyz_sub    = cached['coord']
            offset_sub = cached['offset']

            if self._first_fwd:
                print(f"  [{name}] feat={tuple(feat_sub.shape)}, "
                      f"N_sub={xyz_sub.shape[0]}, N_full={xyz_full.shape[0]}")

            if xyz_sub.shape[0] == xyz_full.shape[0]:
                feat_list.append(feat_sub)
            else:
                ratio = xyz_full.shape[0] / max(xyz_sub.shape[0], 1)
                k_use = self.interp_k * 2 if ratio >= 4 else self.interp_k
                feat_list.append(interpolate_to_original(
                    feat_sub, xyz_sub, xyz_full,
                    offset_sub=offset_sub, offset_full=offset_full, k=k_use,
                ))
        return feat_list

    # ──────────────────────────────────────────────────────────────
    # 获取骨干最终输出特征（dec0 输出 → frozen seg_head → base_logits）
    # ──────────────────────────────────────────────────────────────

    def _get_base_logits(self, backbone_output):
        """
        从骨干的最终输出中提取特征，通过冻结的 seg_head 得到 base_logits。
        骨干输出是 Point 对象，其 .feat 就是 dec0 输出的特征。
        """
        if hasattr(backbone_output, 'feat'):
            feat = backbone_output.feat
        elif isinstance(backbone_output, dict):
            feat = backbone_output['feat']
        else:
            raise ValueError(f"无法解析骨干输出类型: {type(backbone_output)}")

        with torch.no_grad():
            base_logits = self.frozen_seg_head(feat)
        return base_logits

    # ──────────────────────────────────────────────────────────────
    # 损失计算
    # ──────────────────────────────────────────────────────────────

    def _compute_loss(self, logits, segment, grid_coord=None):
        total = 0.0
        # Pointcept 原生 Criteria（CrossEntropyLoss + LovaszLoss 等）
        if self.criteria_native is not None:
            total = total + self.criteria_native(logits, segment)
        # 自定义 BoundaryLoss（使用 grid_coord 做 O(N) 边界检测）
        for bl in self.boundary_losses:
            total = total + bl(logits, segment, grid_coord=grid_coord)
        return total

    # ──────────────────────────────────────────────────────────────
    # Forward
    # ──────────────────────────────────────────────────────────────

    def forward(self, input_dict):
        self.extractor.clear()

        # ✅ BUG1 修复：先 clone 坐标，再调用骨干
        xyz_full    = input_dict['coord'].clone()
        offset_full = input_dict['offset'].clone()
        # E5: 取 grid_coord 用于 O(N) 边界检测
        grid_coord  = input_dict.get('grid_coord', None)

        # ── 骨干前向（冻结，不计算梯度）──────────────────────────
        # 显式关闭 autocast：spconv 的 implicit GEMM 在 float16 下
        # 可能找不到合适的 CUDA kernel，导致 assert 崩溃。
        # 骨干已冻结不算梯度，用 float32 跑不影响训练速度。
        self.backbone.eval()
        with torch.no_grad(), torch.amp.autocast('cuda', enabled=False):
            # 确保输入特征是 float32
            if 'feat' in input_dict and input_dict['feat'].dtype == torch.float16:
                input_dict['feat'] = input_dict['feat'].float()
            backbone_output = self.backbone(input_dict)

        # ── Base logits（冻结 seg_head，保底 69 mIoU）───────────
        base_logits = self._get_base_logits(backbone_output)

        # ── 多尺度特征上采样 ────────────────────────────────────
        feature_list = self._upsample_features(xyz_full, offset_full)

        if self._first_fwd:
            print(f"  [base_logits] shape={tuple(base_logits.shape)}")
            self._first_fwd = False

        # ── Adapter 残差 ─────────────────────────────────────────
        residual_logits = self.adapter(feature_list, xyz_full)

        # ── 最终输出 = base + residual ──────────────────────────
        final_logits = base_logits + residual_logits

        if self.training:
            loss = self._compute_loss(final_logits, input_dict['segment'],
                                       grid_coord=grid_coord)
            return dict(loss=loss)
        else:
            result = dict(seg_logits=final_logits)
            if 'segment' in input_dict:
                result['loss'] = self._compute_loss(
                    final_logits, input_dict['segment'], grid_coord=grid_coord)
            return result