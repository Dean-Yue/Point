"""
PointNet++ + Multi-Scale Bi-Mamba Adapter — E8 (速度优化版)
放置路径: models/pointnet2_mamba_adapter.py

优化点 (vs V1):
  1. knn_upsample_batch: torch.gather 全向量化，消除 Python for 循环
  2. Z-order sort: 批量 morton code + batch argsort，无 per-sample 循环
  3. unsort: torch.gather 替代 for 循环
  4. 4090 上预期 ~3-5x 加速
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from mamba_ssm import Mamba
except ImportError:
    raise ImportError("请先安装 mamba-ssm: pip install mamba-ssm")

from pointnet2_utils import PointNetSetAbstraction, PointNetFeaturePropagation
try:
    from pointnet2_ops import pointnet2_utils as _p2o
    HAS_POINTNET2_OPS = True
except Exception:
    HAS_POINTNET2_OPS = False


# ═════════════════════════════════════════════════════════════════
# 1. Z-order 空间排序 — 批量版
# ═════════════════════════════════════════════════════════════════

def _spread_bits(v):
    """Morton code 位展开 (支持批量 tensor)"""
    v = v & 0x3FF
    v = (v | (v << 16)) & 0xFF0000FF
    v = (v | (v << 8))  & 0x0F00F00F
    v = (v | (v << 4))  & 0xC30C30C3
    v = (v | (v << 2))  & 0x49249249
    return v


def zorder_sort_batch(xyz_batch: torch.Tensor):
    """
    批量 Z-order 排序，无 Python for 循环。

    Args:
        xyz_batch: (B, N, 3)
    Returns:
        order:  (B, N) — 排序索引
        inv:    (B, N) — 逆排序索引 (用于 unsort)
    """
    B, N, _ = xyz_batch.shape
    xyz_f = xyz_batch.detach().float()

    # 逐样本归一化到 [0, 1023]
    mn = xyz_f.min(dim=1, keepdim=True).values  # (B, 1, 3)
    mx = xyz_f.max(dim=1, keepdim=True).values  # (B, 1, 3)
    xyz_i = ((xyz_f - mn) / (mx - mn + 1e-8) * 1023).long().clamp(0, 1023)

    x, y, z = xyz_i[..., 0], xyz_i[..., 1], xyz_i[..., 2]  # (B, N)
    morton = _spread_bits(x) | (_spread_bits(y) << 1) | (_spread_bits(z) << 2)

    order = morton.argsort(dim=1)               # (B, N)
    inv = order.argsort(dim=1)                   # (B, N) — 逆排列
    return order, inv


# ═════════════════════════════════════════════════════════════════
# 2. KNN 上采样 — 全向量化
# ═════════════════════════════════════════════════════════════════

def knn_upsample_batch(feat_sub, xyz_sub, xyz_full, k=3):
    """
    将子分辨率特征上采样到全分辨率 — 全向量化，内存高效。

    Args:
        feat_sub: (B, C, N_sub)
        xyz_sub:  (B, 3, N_sub)
        xyz_full: (B, 3, N_full)
    Returns:
        (B, N_full, C)
    """
    B, C, N_sub = feat_sub.shape
    N_full = xyz_full.shape[2]

    # Fast path: use pointnet2_ops CUDA interpolation when k=3.
    # three_nn / three_interpolate are the native PointNet++ kernels.
    if HAS_POINTNET2_OPS and k == 3:
        xyz_sub_t = xyz_sub.transpose(1, 2).contiguous().float()    # (B, N_sub, 3)
        xyz_full_t = xyz_full.transpose(1, 2).contiguous().float()  # (B, N_full, 3)
        dist, idx = _p2o.three_nn(xyz_full_t, xyz_sub_t)            # (B, N_full, 3)
        weight = 1.0 / (dist + 1e-8)
        weight = weight / weight.sum(dim=2, keepdim=True)
        out = _p2o.three_interpolate(
            feat_sub.contiguous(),               # (B, C, N_sub)
            idx.int().contiguous(),              # (B, N_full, 3)
            weight.contiguous(),                 # (B, N_full, 3)
        )                                        # (B, C, N_full)
        return out.transpose(1, 2).contiguous()  # (B, N_full, C)

    xyz_sub_t  = xyz_sub.transpose(1, 2).float()    # (B, N_sub, 3)
    xyz_full_t = xyz_full.transpose(1, 2).float()   # (B, N_full, 3)
    feat_sub_t = feat_sub.transpose(1, 2)           # (B, N_sub, C)

    # 距离 + KNN
    dist = torch.cdist(xyz_full_t, xyz_sub_t)       # (B, N_full, N_sub)
    actual_k = min(k, N_sub)
    knn_dist, knn_idx = dist.topk(actual_k, dim=2, largest=False)

    # 距离反比权重
    weight = 1.0 / (knn_dist + 1e-8)
    weight = weight / weight.sum(dim=2, keepdim=True)  # (B, N_full, k)

    # 内存高效索引: 展平 batch 维度用 advanced indexing
    # knn_idx: (B, N_full, k) → 需要加 batch offset 映射到展平的 feat
    batch_offset = torch.arange(B, device=feat_sub.device).view(B, 1, 1) * N_sub
    flat_idx = (knn_idx + batch_offset).reshape(-1)           # (B*N_full*k,)
    flat_feat = feat_sub_t.reshape(B * N_sub, C)              # (B*N_sub, C)
    gathered = flat_feat[flat_idx].reshape(B, N_full, actual_k, C)  # (B, N_full, k, C)

    return (weight.unsqueeze(-1) * gathered).sum(dim=2)  # (B, N_full, C)


# ═════════════════════════════════════════════════════════════════
# 3. Gated Concat Fusion
# ═════════════════════════════════════════════════════════════════

class GatedConcatFusion(nn.Module):
    def __init__(self, in_dims, adapter_dim, edge_scale_idx=-1):
        super().__init__()
        self.num_scales = len(in_dims)
        self.adapter_dim = adapter_dim

        self.projections = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d, adapter_dim),
                nn.LayerNorm(adapter_dim),
                nn.GELU(),
            ) for d in in_dims
        ])

        self.compress = nn.Sequential(
            nn.Linear(self.num_scales * adapter_dim, adapter_dim),
            nn.LayerNorm(adapter_dim),
            nn.GELU(),
        )

        self.gates = nn.ModuleList([
            nn.Linear(adapter_dim, adapter_dim)
            for _ in range(self.num_scales)
        ])

        edge_idx = edge_scale_idx if edge_scale_idx >= 0 \
            else self.num_scales + edge_scale_idx
        for i, gate in enumerate(self.gates):
            nn.init.zeros_(gate.weight)
            if i == edge_idx:
                nn.init.constant_(gate.bias, 1.0)
            else:
                nn.init.zeros_(gate.bias)

    def forward(self, feature_list):
        projected = [proj(f) for proj, f in zip(self.projections, feature_list)]
        concat_feat = torch.cat(projected, dim=-1)
        compressed = self.compress(concat_feat)
        gated = sum(
            torch.sigmoid(gate(proj)) * compressed
            for gate, proj in zip(self.gates, projected)
        ) / self.num_scales
        return gated


# ═════════════════════════════════════════════════════════════════
# 4. Bi-directional Mamba Block
# ═════════════════════════════════════════════════════════════════

class BiMambaBlock(nn.Module):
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
        normed = self.norm(x)
        out_fwd = self.mamba_fwd(normed)
        out_bwd = self.mamba_bwd(normed.flip(1)).flip(1)
        return x + 0.5 * (out_fwd + out_bwd)


# ═════════════════════════════════════════════════════════════════
# 5. Zero-Init Residual Head
# ═════════════════════════════════════════════════════════════════

class ZeroInitResidualHead(nn.Module):
    def __init__(self, adapter_dim, num_classes, dropout=0.1):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(adapter_dim, adapter_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(adapter_dim // 2, num_classes),
        )
        last_linear = self.head[-1]
        nn.init.zeros_(last_linear.weight)
        nn.init.zeros_(last_linear.bias)

    def forward(self, x):
        return self.head(x)


# ═════════════════════════════════════════════════════════════════
# 6. Multi-Scale Bi-Mamba Adapter — 全向量化
# ═════════════════════════════════════════════════════════════════

class MultiScaleBiMambaAdapter(nn.Module):
    def __init__(self, in_dims, adapter_dim=128, num_classes=13,
                 num_mamba_layers=2, d_state=16, d_conv=4, expand=2,
                 dropout=0.1):
        super().__init__()
        self.adapter_dim = adapter_dim
        self.fusion = GatedConcatFusion(in_dims, adapter_dim, edge_scale_idx=-1)
        self.bi_mamba_layers = nn.ModuleList([
            BiMambaBlock(adapter_dim, d_state=d_state,
                         d_conv=d_conv, expand=expand)
            for _ in range(num_mamba_layers)
        ])
        self.residual_head = ZeroInitResidualHead(
            adapter_dim, num_classes, dropout=dropout)

    def forward(self, feature_list, xyz_batch):
        """
        全向量化 forward，无 Python for 循环。

        Args:
            feature_list: list of (B, N, C_i)
            xyz_batch: (B, N, 3)
        Returns:
            (B, N, num_classes)
        """
        B, N, D = xyz_batch.shape

        # ── 门控融合 (batch 展平) ─────────────────────────────
        flat_features = [f.reshape(B * N, -1) for f in feature_list]
        fused = self.fusion(flat_features).reshape(B, N, -1)  # (B, N, D)

        # ── Z-order 排序 (批量，无循环) ───────────────────────
        order, inv = zorder_sort_batch(xyz_batch)     # (B, N), (B, N)

        # 用 gather 排序特征
        order_exp = order.unsqueeze(-1).expand_as(fused)  # (B, N, D_adapter)
        sorted_fused = torch.gather(fused, 1, order_exp)  # (B, N, D_adapter)

        # ── BiMamba ────────────────────────────────────────────
        x_seq = sorted_fused
        for bi_mamba in self.bi_mamba_layers:
            x_seq = bi_mamba(x_seq)

        # ── 还原顺序 (gather，无循环) ─────────────────────────
        inv_exp = inv.unsqueeze(-1).expand_as(x_seq)
        final_feat = torch.gather(x_seq, 1, inv_exp)     # (B, N, D_adapter)

        # ── 残差 logits ────────────────────────────────────────
        return self.residual_head(
            final_feat.reshape(B * N, -1)
        ).reshape(B, N, -1)


# ═════════════════════════════════════════════════════════════════
# 7. 完整模型: PointNet++ frozen + PMA
# ═════════════════════════════════════════════════════════════════

class PointNet2MambaAdapter(nn.Module):
    """
    冻结 PointNet++ + Multi-Scale Bi-Mamba Adapter

    架构:
      Frozen backbone → base_logits (保底 54.3 mIoU)
      Multi-scale features (fp4/fp2/fp1) → Adapter → residual_logits
      final_logits = base_logits + residual_logits
    """

    def __init__(self, num_classes,
                 adapter_dim=128,
                 num_mamba_layers=2,
                 d_state=16,
                 d_conv=4,
                 expand=2,
                 dropout=0.1):
        super().__init__()
        self.num_classes = num_classes
        self._first_fwd = True
        # Safety knob: scale residual logits before adding to base logits.
        # Set by trainer for warmup; default keeps original behavior.
        self.residual_scale = 1.0

        # ── PointNet++ Encoder ────────────────────────────────────
        self.sa1 = PointNetSetAbstraction(
            1024, 0.1, 32, 9 + 3, [32, 32, 64], False)
        self.sa2 = PointNetSetAbstraction(
            256, 0.2, 32, 64 + 3, [64, 64, 128], False)
        self.sa3 = PointNetSetAbstraction(
            64, 0.4, 32, 128 + 3, [128, 128, 256], False)
        self.sa4 = PointNetSetAbstraction(
            16, 0.8, 32, 256 + 3, [256, 256, 512], False)

        # ── PointNet++ Decoder ────────────────────────────────────
        self.fp4 = PointNetFeaturePropagation(768, [256, 256])
        self.fp3 = PointNetFeaturePropagation(384, [256, 256])
        self.fp2 = PointNetFeaturePropagation(320, [256, 128])
        self.fp1 = PointNetFeaturePropagation(128, [128, 128, 128])

        # ── 冻结的原始分类头 ─────────────────────────────────────
        self.seg_conv1 = nn.Conv1d(128, 128, 1)
        self.seg_bn1   = nn.BatchNorm1d(128)
        self.seg_drop1 = nn.Dropout(0.5)
        self.seg_conv2 = nn.Conv1d(128, num_classes, 1)

        # ── Adapter ───────────────────────────────────────────────
        in_dims = [256, 128, 128]  # fp4, fp2, fp1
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

    def load_pretrained_and_freeze(self, ckpt_path):
        """加载 PointNet++ 预训练权重，冻结骨干+seg_head。"""
        ckpt = torch.load(ckpt_path, map_location='cpu')
        sd = ckpt.get('model_state_dict', ckpt.get('state_dict', ckpt))
        # 兼容 DataParallel / DDP 保存格式
        sd = {
            (k[7:] if k.startswith('module.') else k): v
            for k, v in sd.items()
        }

        mapped_sd = {}
        for k, v in sd.items():
            if k.startswith('conv1.'):
                mapped_sd['seg_conv1.' + k[6:]] = v
            elif k.startswith('bn1.'):
                mapped_sd['seg_bn1.' + k[4:]] = v
            elif k.startswith('drop1.'):
                mapped_sd['seg_drop1.' + k[6:]] = v
            elif k.startswith('conv2.'):
                mapped_sd['seg_conv2.' + k[6:]] = v
            else:
                mapped_sd[k] = v

        missing, unexpected = self.load_state_dict(mapped_sd, strict=False)
        adapter_missing = [k for k in missing if 'adapter' in k]
        real_missing = [k for k in missing if 'adapter' not in k]

        print(f"\n{'='*60}")
        print(f"[PointNet2MambaAdapter] 预训练权重加载")
        print(f"  成功加载: {len(mapped_sd) - len(unexpected)} 个参数组")
        print(f"  Adapter 待训练: {len(adapter_missing)}")
        if real_missing:
            print(f"  ⚠️ 骨干未加载: {real_missing}")
        if unexpected:
            print(f"  ⚠️ 未使用: {unexpected}")

        frozen_count = 0
        trainable_count = 0
        for name, param in self.named_parameters():
            if 'adapter' in name:
                param.requires_grad_(True)
                trainable_count += param.numel()
            else:
                param.requires_grad_(False)
                frozen_count += param.numel()

        print(f"  冻结参数: {frozen_count / 1e6:.2f}M")
        print(f"  Adapter 可训练: {trainable_count / 1e6:.2f}M")
        print(f"{'='*60}\n")

    def train(self, mode=True):
        self.adapter.train(mode)
        for module in [self.sa1, self.sa2, self.sa3, self.sa4,
                       self.fp4, self.fp3, self.fp2, self.fp1,
                       self.seg_conv1, self.seg_bn1, self.seg_drop1,
                       self.seg_conv2]:
            module.eval()
        self.training = mode
        return self

    def set_residual_scale(self, scale: float):
        self.residual_scale = float(scale)

    def forward(self, xyz):
        """
        Args:
            xyz: (B, 9, N)
        Returns:
            output: (B, N, num_classes)
            l4_points: (B, 512, 16)
        """
        # ── 骨干前向（冻结）────────────────────────────────────
        with torch.no_grad():
            l0_points = xyz
            l0_xyz = xyz[:, :3, :]

            l1_xyz, l1_points = self.sa1(l0_xyz, l0_points)
            l2_xyz, l2_points = self.sa2(l1_xyz, l1_points)
            l3_xyz, l3_points = self.sa3(l2_xyz, l2_points)
            l4_xyz, l4_points = self.sa4(l3_xyz, l3_points)

            l3_dec = self.fp4(l3_xyz, l4_xyz, l3_points, l4_points)
            l2_dec = self.fp3(l2_xyz, l3_xyz, l2_points, l3_dec)
            l1_dec = self.fp2(l1_xyz, l2_xyz, l1_points, l2_dec)
            l0_dec = self.fp1(l0_xyz, l1_xyz, None, l1_dec)

            base_feat = self.seg_drop1(
                F.relu(self.seg_bn1(self.seg_conv1(l0_dec))))
            base_logits = self.seg_conv2(base_feat)

        # ── 多尺度特征上采样 ───────────────────────────────────
        B, _, N = l0_xyz.shape

        feat_s0_up = knn_upsample_batch(
            l3_dec.detach(), l3_xyz.detach(),
            l0_xyz.detach(), k=3)                        # (B, N, 256)

        feat_s1_up = knn_upsample_batch(
            l1_dec.detach(), l1_xyz.detach(),
            l0_xyz.detach(), k=3)                        # (B, N, 128)

        feat_s2 = l0_dec.detach().transpose(1, 2)        # (B, N, 128)
        xyz_full = l0_xyz.detach().transpose(1, 2)       # (B, N, 3)

        if self._first_fwd:
            print(f"\n[PointNet2MambaAdapter] 首次前向:")
            print(f"  Scale 0 (fp4→full): {tuple(l3_dec.shape)} → ({B},{N},256)")
            print(f"  Scale 1 (fp2→full): {tuple(l1_dec.shape)} → ({B},{N},128)")
            print(f"  Scale 2 (fp1):      ({B},{N},128)")
            print(f"  base_logits: {tuple(base_logits.shape)}")
            self._first_fwd = False

        # ── Adapter ────────────────────────────────────────────
        feature_list = [feat_s0_up, feat_s1_up, feat_s2]
        residual_logits = self.adapter(feature_list, xyz_full)
        residual_logits = residual_logits.permute(0, 2, 1)

        # ── Final ─────────────────────────────────────────────
        final_logits = base_logits.detach() + self.residual_scale * residual_logits

        output = F.log_softmax(final_logits, dim=1)
        output = output.permute(0, 2, 1)

        return output, l4_points.detach()


# ═════════════════════════════════════════════════════════════════
# 8. 兼容接口
# ═════════════════════════════════════════════════════════════════

def get_model(num_classes,
              adapter_dim=128,
              num_mamba_layers=2,
              dropout=0.1):
    return PointNet2MambaAdapter(
        num_classes=num_classes,
        adapter_dim=adapter_dim,
        num_mamba_layers=num_mamba_layers,
        dropout=dropout,
    )


class get_loss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, pred, target, trans_feat=None, weight=None):
        return F.nll_loss(pred, target, weight=weight)


# ═════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    import time

    print("=" * 60)
    print("PointNet2MambaAdapter 速度测试")
    print("=" * 60)

    model = get_model(13).cuda()
    total = sum(p.numel() for p in model.parameters()) / 1e6
    adapter_p = sum(p.numel() for p in model.adapter.parameters()) / 1e6
    print(f"总参数: {total:.2f}M | Adapter: {adapter_p:.2f}M")

    model.train()

    # Warmup
    xyz = torch.rand(16, 9, 4096).cuda()
    for _ in range(3):
        out, _ = model(xyz)
        loss = F.nll_loss(out.reshape(-1, 13), torch.randint(0, 13, (16*4096,)).cuda())
        loss.backward()

    # Benchmark
    torch.cuda.synchronize()
    t0 = time.time()
    N_ITER = 50
    for _ in range(N_ITER):
        out, _ = model(xyz)
        loss = F.nll_loss(out.reshape(-1, 13), torch.randint(0, 13, (16*4096,)).cuda())
        loss.backward()
    torch.cuda.synchronize()
    elapsed = time.time() - t0

    print(f"\n{N_ITER} iterations, B=16, N=4096")
    print(f"总耗时: {elapsed:.2f}s | 每 iter: {elapsed/N_ITER*1000:.1f}ms")
    print(f"预计每 epoch (假设 500 iter): {elapsed/N_ITER*500/60:.1f} min")
    print("✅ 测试通过！")
