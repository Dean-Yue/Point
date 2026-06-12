# configs/s3dis/semseg-ptv3-mamba-adapter.py  — V3
#
# 方案B：多尺度 Decoder Hook（dec3 + dec1 + dec0）
#
# 消融切换说明（只改 hook_layer_cfg / in_dims）：
#   E6 单层 dec0        → 解注释"方案A"
#   E7 两层 dec1+dec0   → 解注释"方案C"
#   E3 方案B，无边界损失 → 当前配置（BoundaryLoss 注释保留）
#   E5 方案B + 边界损失  → 解注释 BoundaryLoss 那行

_base_ = ["../_base_/default_runtime.py"]

batch_size  = 4
num_worker  = 12
mix_prob    = 0.8
empty_cache = False
enable_amp  = True

enable_wandb  = True
wandb_project = "S3DIS-Baselines"

model = dict(
    type="PTv3MambaAdapter",
    backbone_cfg=dict(
        type="PT-v3m1",
        in_channels=6,
        order=("z", "z-trans", "hilbert", "hilbert-trans"),
        stride=(2, 2, 2, 2),
        enc_depths=(2, 2, 2, 6, 2),
        enc_channels=(32, 64, 128, 256, 512),
        enc_num_head=(2, 4, 8, 16, 32),
        enc_patch_size=(1024, 1024, 1024, 1024, 1024),
        dec_depths=(2, 2, 2, 2),
        dec_channels=(64, 64, 128, 256),
        dec_num_head=(4, 4, 8, 16),
        dec_patch_size=(1024, 1024, 1024, 1024),
        mlp_ratio=4,
        qkv_bias=True,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        drop_path=0.3,
        shuffle_orders=True,
        pre_norm=True,
        enable_rpe=False,
        enable_flash=True,
        upcast_attention=False,
        upcast_softmax=False,
        enc_mode=False,
        pdnorm_bn=False,
        pdnorm_ln=False,
        pdnorm_decouple=True,
        pdnorm_adaptive=False,
        pdnorm_affine=True,
        pdnorm_conditions=("ScanNet", "S3DIS", "Structured3D"),
    ),

    loss_cfg=[
        dict(type="CrossEntropyLoss", loss_weight=1.0, ignore_index=-1),
        dict(type="LovaszLoss", mode="multiclass", loss_weight=1.0, ignore_index=-1),
        # E5: 解注释下行启用边界损失
        # dict(type="BoundaryLoss", loss_weight=1.0, ignore_index=-1,
        #      boundary_weight=3.0, knn_k=16),
    ],

    backbone_ckpt="exp/s3dis/semseg-ptv3m1-0-base/model/model_best.pth",
    freeze_backbone=True,

    # ─── Hook 策略（按实验切换）────────────────────────────────
    #
    # dec_channels=(64, 64, 128, 256)  →  索引低=分辨率高
    #   dec0: 64 ch,  全分辨率（不需插值）
    #   dec1: 64 ch,  1/2 分辨率
    #   dec2: 128 ch, 1/4 分辨率
    #   dec3: 256 ch, 1/8 分辨率

    # ── E6: 单层 dec0（baseline）─────────────────────────────
    # hook_layer_cfg=[["f0", "backbone.dec.dec0.block1"]],
    # in_dims=[64],
    # adapter_dim=128,
    # num_mamba_layers=1,

    # ── E7: 两层 dec1+dec0 ───────────────────────────────────
    # hook_layer_cfg=[
    #     ["f1", "backbone.dec.dec1.block1"],  # 64 ch，需插值
    #     ["f0", "backbone.dec.dec0.block1"],  # 64 ch，全分辨率
    # ],
    # in_dims=[64, 64],
    # adapter_dim=128,
    # num_mamba_layers=2,

    # ── E3/E5: 方案B — dec3+dec1+dec0（当前激活）─────────────
    hook_layer_cfg=[
        ["f3", "backbone.dec.dec3.block1"],  # 256 ch，1/8 分辨率，高层语义
        ["f1", "backbone.dec.dec1.block1"],  # 64 ch， 1/2 分辨率，中层细节
        ["f0", "backbone.dec.dec0.block1"],  # 64 ch， 全分辨率
    ],
    in_dims=[256, 64, 64],
    adapter_dim=128,
    num_classes=13,
    num_mamba_layers=2,
    interp_k=3,
)

# ── 优化器 ────────────────────────────────────────────────────
# ✅ BUG4 修复：恢复合理的训练 schedule
#   - epoch=50（Adapter 参数少，30-50 epoch 足够收敛）
#   - eval_epoch=1（每 epoch 都评估，完整观察收敛曲线）
#   - loop=30（与原版保持一致）
epoch      = 900
eval_epoch = 30
optimizer  = dict(type="AdamW", lr=1e-3, weight_decay=0.05)
scheduler  = dict(
    type="OneCycleLR",
    max_lr=1e-3,
    pct_start=0.05,
    anneal_strategy="cos",
    div_factor=10.0,
    final_div_factor=1000.0,
)

dataset_type = "S3DISDataset"
data_root    = "data/s3dis"

data = dict(
    num_classes=13,
    ignore_index=-1,
    names=[
        "ceiling", "floor", "wall", "beam", "column",
        "window", "door", "table", "chair", "sofa",
        "bookcase", "board", "clutter",
    ],
    train=dict(
        type=dataset_type,
        split=("Area_1", "Area_2", "Area_3", "Area_4", "Area_6"),
        data_root=data_root,
        transform=[
            dict(type="CenterShift", apply_z=True),
            dict(type="RandomDropout", dropout_ratio=0.2, dropout_application_ratio=0.2),
            dict(type="RandomRotate", angle=[-1, 1], axis="z", center=[0, 0, 0], p=0.5),
            dict(type="RandomRotate", angle=[-1 / 64, 1 / 64], axis="x", p=0.5),
            dict(type="RandomRotate", angle=[-1 / 64, 1 / 64], axis="y", p=0.5),
            dict(type="RandomScale", scale=[0.9, 1.1]),
            dict(type="RandomFlip", p=0.5),
            dict(type="RandomJitter", sigma=0.005, clip=0.02),
            dict(type="ChromaticAutoContrast", p=0.2, blend_factor=None),
            dict(type="ChromaticTranslation", p=0.95, ratio=0.05),
            dict(type="ChromaticJitter", p=0.95, std=0.05),
            dict(type="GridSample", grid_size=0.02, hash_type="fnv",
                 mode="train", return_grid_coord=True),
            dict(type="SphereCrop", sample_rate=0.6, mode="random"),
            dict(type="SphereCrop", point_max=122880, mode="random"),
            dict(type="CenterShift", apply_z=False),
            dict(type="NormalizeColor"),
            dict(type="ToTensor"),
            dict(type="Collect",
                 keys=("coord", "grid_coord", "segment"),
                 feat_keys=("color", "normal")),
        ],
        test_mode=False,
        loop=30,
    ),
    val=dict(
        type=dataset_type,
        split="Area_5",
        data_root=data_root,
        transform=[
            dict(type="CenterShift", apply_z=True),
            dict(type="Copy", keys_dict={"segment": "origin_segment"}),
            dict(type="GridSample", grid_size=0.02, hash_type="fnv",
                 mode="train", return_grid_coord=True, return_inverse=True),
            dict(type="CenterShift", apply_z=False),
            dict(type="NormalizeColor"),
            dict(type="ToTensor"),
            dict(type="Collect",
                 keys=("coord", "grid_coord", "segment", "origin_segment", "inverse"),
                 feat_keys=("color", "normal")),
        ],
        test_mode=False,
    ),
    test=dict(
        type=dataset_type,
        split="Area_5",
        data_root=data_root,
        transform=[
            dict(type="CenterShift", apply_z=True),
            dict(type="NormalizeColor"),
        ],
        test_mode=True,
        test_cfg=dict(
            voxelize=dict(type="GridSample", grid_size=0.02,
                          hash_type="fnv", mode="test", return_grid_coord=True),
            crop=None,
            post_transform=[
                dict(type="CenterShift", apply_z=False),
                dict(type="ToTensor"),
                dict(type="Collect",
                     keys=("coord", "grid_coord", "index"),
                     feat_keys=("color", "normal")),
            ],
            aug_transform=[
                [dict(type="RandomScale", scale=[0.9, 0.9])],
                [dict(type="RandomScale", scale=[0.95, 0.95])],
                [dict(type="RandomScale", scale=[1, 1])],
                [dict(type="RandomScale", scale=[1.05, 1.05])],
                [dict(type="RandomScale", scale=[1.1, 1.1])],
                [dict(type="RandomScale", scale=[0.9, 0.9]),  dict(type="RandomFlip", p=1)],
                [dict(type="RandomScale", scale=[0.95, 0.95]), dict(type="RandomFlip", p=1)],
                [dict(type="RandomScale", scale=[1, 1]),       dict(type="RandomFlip", p=1)],
                [dict(type="RandomScale", scale=[1.05, 1.05]), dict(type="RandomFlip", p=1)],
                [dict(type="RandomScale", scale=[1.1, 1.1]),   dict(type="RandomFlip", p=1)],
            ],
        ),
    ),
)

hooks = [
    dict(type="CheckpointLoader"),
    dict(type="IterationTimer", warmup_iter=2),
    dict(type="InformationWriter"),
    dict(type="SemSegEvaluator"),
    dict(type="CheckpointSaver", save_freq=None),
]
