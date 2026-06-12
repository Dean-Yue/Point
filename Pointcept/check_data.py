from pointcept.datasets import build_dataset
from pointcept.utils.config import Config
from torch.utils.data import DataLoader

# 加载你的 config
cfg = Config.fromfile("configs/s3dis/semseg-ptv3-mamba-adapter.py")

# 构建训练集
train_dataset = build_dataset(cfg.data.train)

# 手动抓取第一个样本，看看 Transform 到底生成了什么鬼东西
sample = train_dataset[0]

print("=== DataLoader 真实输出体检报告 ===")
print(f"坐标 (coord) 形状: {sample['coord'].shape}")
print(f"体素坐标 (grid_coord) 形状: {sample['grid_coord'].shape}")
print(f"特征 (feat) 形状: {sample['feat'].shape}")

if sample['feat'].shape[1] != 6:
    print(f"🚨 警告：你的特征维度是 {sample['feat'].shape[1]}，而不是你预期的 6！")
else:
    print("✅ 特征维度为 6，完美匹配。")

if sample['coord'].shape[0] == 0:
    print("🚨 致命错误：点云数量为 0，这会导致 spconv 崩溃！")