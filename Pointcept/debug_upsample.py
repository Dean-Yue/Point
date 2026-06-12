import sys
print("[探针 0] 开始运行脚本...")

try:
    import torch
    print(f"[探针 1] PyTorch 加载成功, 版本: {torch.__version__}, CUDA可用: {torch.cuda.is_available()}")
    
    from pointcept.models import build_model
    print("[探针 2] Pointcept 模块加载成功")
except Exception as e:
    print(f"[-] 导入阶段发生严重错误: {e}")
    sys.exit(1)

cfg = dict(
    type="PTv3MambaAdapter",
    backbone_cfg=dict(type="PT-v3m1", in_channels=6),
    # ⚠️ 请确保这个路径是真的存在的，否则 load_state_dict 会报错
    backbone_ckpt="exp/s3dis/semseg-ptv3m1-0-base/model/model_best.pth",
    freeze_backbone=True,
    hook_layer_cfg=[
        ['f1', 'backbone.enc.enc1.block1'],
        ['f2', 'backbone.enc.enc2.block1'],
        ['f3', 'backbone.enc.enc3.block5'],
    ],
    in_dims=[64, 128, 256],
)

print("[探针 3] 配置字典构建完成，准备构建模型 (这步最容易卡住)...")
try:
    model = build_model(cfg).cuda().eval()
    print("[探针 4] 模型构建并加载到 GPU 成功！")
except Exception as e:
    print(f"[-] 模型构建失败，报错原因: {e}")
    sys.exit(1)

# ---------------------------------------------------------
# 🚨 极高危区域：PTv3 对输入格式极其苛刻
# ---------------------------------------------------------
print("[探针 5] 准备生成 Dummy 数据...")
N = 40000
# 为了防止 spconv 底层 C++ 崩溃，我们尽量把数据做得像真实点云
# 坐标缩放到 0~10 的范围，而不是标准正态分布的负数
coord = (torch.rand(N, 3) * 10).cuda() 
feat = torch.randn(N, 6).cuda()
offset = torch.tensor([N], dtype=torch.int32).cuda()

# PTv3 通常需要 grid_coord (体素化坐标) 来进行稀疏卷积
# 我们模拟一个 voxel size 为 0.02 的 grid_coord
grid_size = 0.02
grid_coord = torch.div(coord, grid_size, rounding_mode='trunc').int()

dummy = dict(
    coord = coord,
    grid_coord = grid_coord, # 加入这行防崩溃
    feat = feat,
    offset = offset,
)
print("[探针 6] Dummy 数据生成完毕，准备进入前向传播...")

try:
    with torch.no_grad():
        print("[探针 7] 正在清理 extractor...")
        model.extractor.clear()
        
        print("[探针 8] 正在通过 Backbone (准备抓取特征)...")
        _ = model.backbone(dummy)
        print("[探针 9] Backbone 前向传播存活！")

        print("\n=== 下采样后各层点数 ===")
        for name in model.hook_names:
            cached = model.extractor.features[name]
            M = cached['feat'].shape[0]
            C = cached['feat'].shape[1]
            print(f"  {name}: feat({M}, {C})  coord({cached['coord'].shape})")

        print("\n[探针 10] 准备测试完整 Adapter 前向传播 (含上采样)...")
        model.extractor.clear()
        out = model(dummy)
        print(f"  输出 logits: {out['seg_logits'].shape}") 
        print("  上采样成功 ✓" if out['seg_logits'].shape[0] == N else "  上采样失败 ✗")

except Exception as e:
    print(f"[-] 前向传播阶段崩溃: {e}")