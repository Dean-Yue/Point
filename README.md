# 点云语义分割实验项目

本目录是一个点云深度学习实验集合，主要围绕 **S3DIS 室内场景语义分割** 展开，同时保留了 ModelNet 分类和 ShapeNet 部件分割代码。

当前主要实验路线为：

1. 使用 **Pointcept / Point Transformer V3 (PTv3)** 训练 S3DIS 基线。
2. 冻结 PTv3 或 PointNet++ 骨干，训练 **Mamba Adapter**。
3. 在基线或 Adapter 上加入 **Boundary Loss**，增强类别边界处的分割能力。
4. 使用训练好的模型对 S3DIS 或 `Pointcept/data/Mydata` 中的自采点云进行推理。

> 推荐将 `Pointcept` 作为主项目使用。两个 PointNet++ 目录主要用于基线对照、CUDA 算子和轻量 Adapter 实验。

## 目录结构

```text
Point/
├── README.md
├── Pointcept/
├── Pointnet2_PyTorch/
└── Pointnet_Pointnet2_pytorch/
```

### 根目录

| 路径 | 内容 |
| --- | --- |
| `Pointcept/` | 主实验框架。包含 PTv3、S3DIS 配置、自定义 Mamba Adapter、Boundary Loss、训练结果和自采数据。 |
| `Pointnet2_PyTorch/` | Erik Wijmans 的 PointNet++ PyTorch 实现，包含 CUDA 算子、Hydra 和旧版 PyTorch Lightning 训练代码。 |
| `Pointnet_Pointnet2_pytorch/` | Yan Xu 的 PointNet/PointNet++ 实现，包含分类、部件分割、S3DIS 语义分割及本项目新增的 Mamba/Boundary 实验。 |

### `Pointcept/`

| 路径 | 内容 |
| --- | --- |
| `configs/` | 模型、数据集、优化器和训练策略配置；本项目主要使用 `configs/s3dis/`。 |
| `data/` | 数据目录。当前包含自采点云 `Mydata/`；标准 S3DIS 需要准备到 `data/s3dis/`。 |
| `exp/` | 训练日志、配置快照、预测结果和 checkpoint。 |
| `libs/` | `pointops`、`pointgroup_ops` 等 C++/CUDA 扩展。 |
| `pointcept/datasets/` | 数据集定义、数据增强和预处理脚本。 |
| `pointcept/engines/` | 训练、测试、分布式启动和 hook。`test2.py`、`test3.py` 是本地实验版本。 |
| `pointcept/models/` | PTv1/v2/v3、SpUNet、PointGroup 等模型；自定义模型见 `ptv3_mamba_adapter.py` 和 `ptv3_boundary.py`。 |
| `pointcept/utils/` | 配置、日志、通信、优化器、可视化等公共工具。 |
| `scripts/` | Linux 下的训练、测试和镜像构建脚本。 |
| `tools/` | 标准入口：`train.py`、`test.py`；另有 S3DIS 六折测试和边界可视化工具。 |
| `environment.yml` | Pointcept Conda 环境，默认 PyTorch 2.5.0 + CUDA 12.4。 |

主要自定义配置：

| 配置 | 用途 |
| --- | --- |
| `configs/s3dis/semseg-pt-v3m1-0-base.py` | PTv3 S3DIS 基线。 |
| `configs/s3dis/semseg-ptv3-boundary.py` | PTv3 + Boundary Loss。 |
| `configs/s3dis/semseg-ptv3-mamba-adapter.py` | 冻结 PTv3 + Mamba Adapter。 |
| `configs/s3dis/semseg-ptv3-mamba-boundary.py` | 冻结 PTv3 + Mamba Adapter + Boundary Loss。 |
| `configs/s3dis/myconfig.py` | 使用 PTv3 基线对 `data/Mydata` 自采点云进行推理。 |

### `Pointnet2_PyTorch/`

| 路径 | 内容 |
| --- | --- |
| `pointnet2/` | PointNet++ 网络、ModelNet40/S3DIS 数据加载器和 Hydra 训练入口。 |
| `pointnet2/config/` | 分类、语义分割、SSG、MSG 等配置。 |
| `pointnet2_ops_lib/` | Ball Query、FPS、Grouping、Interpolation 等 CUDA 算子。 |
| `tests/` | 分类和语义分割测试。 |
| `requirements.txt` | 旧版 Hydra、PyTorch Lightning 等依赖。 |

该仓库已停止维护，依赖版本较旧，建议单独创建环境，不要直接装入 Pointcept 环境。

### `Pointnet_Pointnet2_pytorch/`

| 路径 | 内容 |
| --- | --- |
| `data_utils/` | ModelNet、ShapeNet、S3DIS 数据加载与预处理。 |
| `models/` | PointNet、PointNet++ SSG/MSG 和自定义 `pointnet2_mamba_adapter.py`。 |
| `log/` | 分类、部件分割、语义分割的日志与预训练权重。 |
| `visualizer/` | 点云渲染工具；也可直接使用 MeshLab 查看导出的 `.obj`。 |
| `train_*.py` | 各任务训练入口。 |
| `test_*.py` | 各任务测试/整场景推理入口。 |
| `train_semseg_adapter.py` | 冻结 PointNet++，训练 Mamba Adapter。 |
| `train_semseg_boundary.py` | PointNet++ + Boundary Loss。 |
| `train_semseg_adapter_boundary.py` | PointNet++ + Mamba Adapter + Boundary Loss。 |
| `test_semseg_adapter.py` | Adapter 整场景推理和可视化。 |

## 环境配置

### 1. Pointcept 主环境

推荐系统：

- Ubuntu 18.04 或更高版本
- NVIDIA GPU
- CUDA 12.4（与当前 `environment.yml` 一致）
- Conda / Miniconda

Pointcept 的 CUDA 扩展、FlashAttention 和 Mamba 在原生 Windows 下安装较麻烦。Windows 用户建议使用 WSL2 或 Linux 服务器。

```bash
cd Pointcept
conda env create -f environment.yml
conda activate pointcept-torch2.5.0-cu12.4

# 自定义 Adapter 额外依赖
pip install mamba-ssm

export PYTHONPATH=.
```

验证环境：

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -c "import pointops, spconv, mamba_ssm; print('environment ok')"
```

如果不需要记录到 Weights & Biases，可在运行命令中加入：

```text
--options enable_wandb=False
```

### 2. `Pointnet_Pointnet2_pytorch` 环境

原仓库测试环境为 Python 3.7、PyTorch 1.6、CUDA 10.1。普通 PointNet/PointNet++ 基线可使用该历史环境；自定义 Mamba Adapter 建议另建现代 CUDA 环境。

```bash
conda create -n pointnet2 python=3.10 -y
conda activate pointnet2

# 按本机 CUDA 版本安装 PyTorch，下面仅为示例
pip install torch torchvision torchaudio
pip install numpy tqdm h5py matplotlib mamba-ssm
```

可选：安装更快的 PointNet++ CUDA 插值算子。

```bash
cd Pointnet2_PyTorch
pip install ./pointnet2_ops_lib
cd ../Pointnet_Pointnet2_pytorch
```

未安装该算子时，Mamba Adapter 会回退到 PyTorch 实现，但速度和显存占用可能更差。

### 3. 旧版 `Pointnet2_PyTorch` 环境

仅在需要复现该仓库的 Hydra/Lightning 训练时使用：

```bash
cd Pointnet2_PyTorch
conda create -n pointnet2-legacy python=3.7 -y
conda activate pointnet2-legacy

# 先安装与 CUDA 匹配的旧版 PyTorch，再执行：
pip install -r requirements.txt
pip install -e .
```

该项目使用仅支持 GPU 的自定义 CUDA 算子，且 `hydra-core==0.11.3`、`pytorch-lightning==0.7.1` 与新版本 API 不兼容。

## Pointcept 训练

以下命令均在 `Pointcept/` 下执行：

```bash
export PYTHONPATH=.
```

### 1. 训练 PTv3 基线

```bash
python tools/train.py \
  --config-file configs/s3dis/semseg-pt-v3m1-0-base.py \
  --num-gpus 1 \
  --options \
  save_path=exp/s3dis/semseg-ptv3m1-0-base \
  enable_wandb=False
```

关键输出：

```text
exp/s3dis/semseg-ptv3m1-0-base/
├── config.py
├── model/model_best.pth
├── model/model_last.pth
└── train.log
```

### 2. 训练 PTv3 + Boundary Loss

```bash
python tools/train.py \
  --config-file configs/s3dis/semseg-ptv3-boundary.py \
  --num-gpus 1 \
  --options \
  save_path=exp/s3dis/PTv3-boundary \
  enable_wandb=False
```

### 3. 训练 PTv3 Mamba Adapter

先确认配置中的基线权重存在：

```text
exp/s3dis/semseg-ptv3m1-0-base/model/model_best.pth
```

然后执行：

```bash
python tools/train.py \
  --config-file configs/s3dis/semseg-ptv3-mamba-adapter.py \
  --num-gpus 1 \
  --options \
  save_path=exp/s3dis/PTv3-Mamba-Result \
  enable_wandb=False
```

该配置会冻结 PTv3 骨干，只优化多尺度双向 Mamba Adapter。

### 4. 训练 Adapter + Boundary Loss

```bash
python tools/train.py \
  --config-file configs/s3dis/semseg-ptv3-mamba-boundary.py \
  --num-gpus 1 \
  --options \
  save_path=exp/s3dis/PTv3-Mamba-BoundaryV2 \
  enable_wandb=False
```

### 5. 恢复训练

```bash
python tools/train.py \
  --config-file exp/s3dis/PTv3-Mamba-Result/config.py \
  --num-gpus 1 \
  --options \
  save_path=exp/s3dis/PTv3-Mamba-Result \
  resume=True \
  weight=exp/s3dis/PTv3-Mamba-Result/model/model_last.pth \
  enable_wandb=False
```

Linux 下也可使用 `scripts/train.sh`：

```bash
sh scripts/train.sh \
  -g 1 \
  -d s3dis \
  -c semseg-pt-v3m1-0-base \
  -n semseg-ptv3m1-0-base
```

## Pointcept 推理与评估

### S3DIS Area 5

基线模型：

```bash
python tools/test.py \
  --config-file configs/s3dis/semseg-pt-v3m1-0-base.py \
  --num-gpus 1 \
  --options \
  save_path=exp/s3dis/semseg-ptv3m1-0-base \
  weight=exp/s3dis/semseg-ptv3m1-0-base/model/model_best.pth \
  enable_wandb=False
```

Mamba Adapter：

```bash
python tools/test.py \
  --config-file configs/s3dis/semseg-ptv3-mamba-adapter.py \
  --num-gpus 1 \
  --options \
  save_path=exp/s3dis/PTv3-Mamba-Result \
  weight=exp/s3dis/PTv3-Mamba-Result/model/model_best.pth \
  enable_wandb=False
```

预测标签会保存为：

```text
<save_path>/result/<scene_name>_pred.npy
```

### 自采会议室点云

`configs/s3dis/myconfig.py` 中保存了旧服务器的绝对权重路径，运行时应使用 `--options weight=...` 覆盖：

```bash
python tools/test.py \
  --config-file configs/s3dis/myconfig.py \
  --num-gpus 1 \
  --options \
  save_path=exp/myResult \
  weight=exp/s3dis/semseg-ptv3m1-0-base/model/model_best.pth \
  enable_wandb=False
```

输出示例：

```text
exp/myResult/result/Mydata-MyconferenceRoom_1_pred.npy
```

## PointNet/PointNet++ 训练与推理

以下命令在 `Pointnet_Pointnet2_pytorch/` 下执行。

### 分类

```bash
python train_classification.py \
  --model pointnet2_cls_ssg \
  --log_dir pointnet2_cls_ssg

python test_classification.py \
  --log_dir pointnet2_cls_ssg
```

数据应位于 `data/modelnet40_normal_resampled/`。

### ShapeNet 部件分割

```bash
python train_partseg.py \
  --model pointnet2_part_seg_msg \
  --normal \
  --log_dir pointnet2_part_seg_msg

python test_partseg.py \
  --normal \
  --log_dir pointnet2_part_seg_msg
```

数据应位于 `data/shapenetcore_partanno_segmentation_benchmark_v0_normal/`。

### S3DIS PointNet++ + Boundary Loss

仓库中的原始 `train_semseg.py` 已被删除，当前可使用 Boundary 版本训练普通 PointNet++：

```bash
python train_semseg_boundary.py \
  --model pointnet2_sem_seg \
  --log_dir pointnet2_sem_seg_boundary \
  --test_area 5 \
  --use_boundary_loss \
  --gpu 0
```

### S3DIS PointNet++ Mamba Adapter

仓库已包含 PointNet++ 基线权重：

```text
log/sem_seg/pointnet2_sem_seg/checkpoints/best_model.pth
```

训练 Adapter：

```bash
python train_semseg_adapter.py \
  --pretrained_path log/sem_seg/pointnet2_sem_seg/checkpoints/best_model.pth \
  --log_dir pointnet2_mamba_adapter \
  --epoch 800 \
  --batch_size 16 \
  --test_area 5 \
  --gpu 0
```

训练 Adapter + Boundary Loss：

```bash
python train_semseg_adapter_boundary.py \
  --pretrained_path log/sem_seg/pointnet2_sem_seg/checkpoints/best_model.pth \
  --log_dir pointnet2_mamba_adapter_boundary \
  --test_area 5 \
  --gpu 0
```

Adapter 整场景推理：

```bash
python test_semseg_adapter.py \
  --log_dir pointnet2_mamba_adapter \
  --pretrained_path log/sem_seg/pointnet2_sem_seg/checkpoints/best_model.pth \
  --test_area 5 \
  --visual
```

结果保存到：

```text
log/sem_seg/pointnet2_mamba_adapter/
├── eval.txt
└── visual/
    ├── <scene>.txt
    ├── <scene>_pred.obj
    └── <scene>_gt.obj
```

## 旧版 PointNet++ 训练

在 `Pointnet2_PyTorch/` 下执行：

```bash
# ModelNet40 分类
python pointnet2/train.py task=cls

# MSG 分类
python pointnet2/train.py task=cls model=msg

# S3DIS 语义分割
python pointnet2/train.py task=semseg

# 多 GPU
python pointnet2/train.py task=cls gpus=[0,1]
```

该实现会在数据不存在时尝试自动下载，训练输出默认写入 `outputs/`。它没有独立的现代推理 CLI，验证由 PyTorch Lightning 训练流程完成。

## 已有权重

当前工作区已经包含以下可直接使用的 checkpoint：

- `Pointcept/exp/s3dis/semseg-ptv3m1-0-base/model/model_best.pth`
- `Pointcept/exp/s3dis/PTv3-boundary/model/model_best.pth`
- `Pointcept/exp/s3dis/PTv3-Mamba-Result/model/model_best.pth`
- `Pointcept/exp/s3dis/PTv3-Mamba-BoundaryV2/model/model_best.pth`
- `Pointnet_Pointnet2_pytorch/log/sem_seg/pointnet2_sem_seg/checkpoints/best_model.pth`
- `Pointnet_Pointnet2_pytorch/log/classification/*/checkpoints/best_model.pth`
- `Pointnet_Pointnet2_pytorch/log/part_seg/pointnet2_part_seg_msg/checkpoints/best_model.pth`

## 常见问题

### 找不到 `mamba_ssm`

```bash
pip install mamba-ssm
```

Mamba 的 CUDA 扩展必须与当前 PyTorch/CUDA ABI 匹配。

### 找不到 `pointops`

请从 `Pointcept/` 根目录创建环境，或手动安装：

```bash
pip install ./libs/pointops
```

### 找不到 `data/s3dis`

Pointcept 的 S3DIS 配置固定读取 `Pointcept/data/s3dis`。请预处理到该目录，或者建立软链接。

### 显存不足

优先在配置中减小：

- `batch_size`
- `num_worker`
- `SphereCrop.point_max`
- 测试增强 `aug_transform` 的数量

也可以保留 `enable_amp=True` 使用混合精度。

### WandB 登录失败

在命令末尾加入：

```text
--options enable_wandb=False
```
