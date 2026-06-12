import torch
import time
from models.pointnet2_utils import PointNetSetAbstraction
from mamba_ssm import Mamba

print("--- 性能照妖镜 ---")
B, C, N = 32, 3, 4096
xyz = torch.rand(B, C, N).cuda()
points = xyz.clone()

# 测试 1: PointNet++ 算子
sa1 = PointNetSetAbstraction(1024, 0.1, 32, 3 + 3, [32, 32, 64], False).cuda()
torch.cuda.synchronize()
t0 = time.time()
l1_xyz, l1_points = sa1(xyz, points)
torch.cuda.synchronize()
print(f"1. PointNet++ SA1 单层耗时: {(time.time() - t0)*1000:.2f} ms (正常应 < 50ms)")

# 测试 2: Mamba 算子
mamba = Mamba(d_model=128, d_state=16, d_conv=4, expand=2).cuda()
seq = torch.rand(B, N, 128).cuda()
torch.cuda.synchronize()
t1 = time.time()
out = mamba(seq)
torch.cuda.synchronize()
print(f"2. Mamba 单层前向耗时: {(time.time() - t1)*1000:.2f} ms (正常应 < 20ms)")