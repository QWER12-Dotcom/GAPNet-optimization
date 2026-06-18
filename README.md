# GAPNet 训练优化方法

本仓库基于 GAPNet 官方 PyTorch 实现，从训练策略优化角度对原始 GAPNet 进行了系统性改进。改进后的模型在保持 1.99M 
参数量的轻量级特性前提下，在多个 SOD 基准数据集上达到或超越了原始 GAPNet 的性能水平。相关改进已应用于“面向轻量级显著
目标检测的 GAPNet 训练优化方法”论文中。

## 原始项目
本代码基于 [GAPNet 官方代码库](https://github.com/yuhuan-wu/GAPNet) 修改，原作者论文发表于 Machine Intelligence Research (MIR) 2025。
主要改进包括：
- **混合损失函数（BCE+Dice+IoU）** ：在原始 BCE+Dice 损失基础上引入 IoU 损失项，强化边界感知与区域重叠优化。
- **OneCycleLR 学习率调度**：替代原始多项式衰减策略，通过“预热-上升-余弦衰减”加速收敛并提升精度。
- **数据增强优化**：修正归一化顺序，新增随机旋转与颜色抖动变换，提升模型泛化能力。
- **混合精度训练（AMP）** ：采用 PyTorch 自动混合精度训练，降低显存占用约 30%~40%，训练速度提升约 33%。
- **训练稳定性优化**：自定义批处理策略统一标签类型，修正标签插值方式为最近邻插值，调整模型保存阈值至 35%。

论文：面向轻量级显著目标检测的 GAPNet 训练优化方法


## Requirements

- Python 3.8+
- PyTorch 1.12+ and TorchVision（CUDA 11.3+ recommended）
- OpenCV
- NumPy
- tqdm
- timm（用于 Vision Transformer 相关模块）
- Optional（for FLOPs and speed reporting during test）：fvcore

Install via pip：

```bash
pip install -r requirements.txt
# for FLOPs/speed reports used in [scripts/test.py](scripts/test.py)：
pip install fvcore
```
## Repository structure

- Models
  -models/model.py：GAPNet for SOD with MobileNetV2 backbone and transformer-based fusion.
  - models/MobileNetV2.py：MobileNetV2 骨干网络定义与权重加载.
  - models/vit_fusion.py：Transformer 融合模块（Block, BlockEA）. 
  - models/utils.py：工具函数（ConvBNReLU, ReceptiveVit 等）.
- Training and testing scripts
  - SOD：scripts/train.sh, scripts/train.py, scripts/test.sh, scripts/test.py
- Utilities: transforms.py, dataset.py, saleval.py
- Pretrained: put checkpoints under ./pretrained/（e.g., pretrained/gapnet.pth, pretrained/model_38.pth）


## Pretrained models

本仓库包含两类预训练模型：原作者提供的官方权重和你训练改进后的模型权重。

### 官方预训练模型
#### 文件	用途
- gapnet.pth	GAPNet 官方预训练权重，用于基线对比测试
- mobilenet_v2-b0353104.pth	ImageNet 预训练 MobileNetV2 骨干（训练初始化）
- Place weights under ./pretrained/：

- gapnet.pth：trained checkpoint for SOD. Use it directly with the provided test scripts.

- mobilenet*.pth：ImageNet-pretrained MobileNetV2 backbone for initializing SOD training. The code auto-loads it when arch=mobilenetv2 and pretrained=True.

### 论文改进模型
#### 文件说明用途
model_38.pth	第38轮训练权重，DUTS-TE F-measure 0.8621	论文表1核心结果
model_41.pth	第41轮训练权重，MAE 最优	论文表1对比结果
model_45.pth	第45轮训练权重，HKU-IS 0.9298	论文表1最佳结果
```text
pretrained/
├── gapnet.pth                 # 原作者官方权重（基线对比）
├── mobilenet_v2-b0353104.pth  # ImageNet 预训练骨干
├── model_38.pth               # 第38轮模型（推荐使用）
├── model_41.pth               # 第41轮模型
└── model_45.pth               # 第45轮模型
```
## Prepare the data

Download and unzip:
- SOD datasets：HF：SOD_datasets.zip Baidu Pan

Place them as:
```text
GAPNet-master/
├─ data/                      # default training root for SOD
│  ├─ DUTS-TR/ ...           # images + masks for SOD training
│  ├─ DUTS-TE/ ...           # test images + masks
│  ├─ DUT-OMRON/ ...
│  ├─ HKU-IS/ ...
│  ├─ ECSSD/ ...
│  ├─ PASCAL-S/ ...
│  ├─ DUTS-TE.txt
│  ├─ DUT-OMRON.txt
│  ├─ HKU-IS.txt
│  ├─ ECSSD.txt
│  └─ PASCAL-S.txt
```

Notes on list files:
- SOD .txt format expected by scripts/test.py：each line "relative/path/to/image relative/path/to/label"（relative to --data_dir）".


## How to train: SOD

- Quick start with defaults (MobileNetV2 backbone,multi-scale):

```bash
# edit GPU ids and savedir if needed in scripts/train.sh
bash scripts/train.sh
```
- Important args in scripts/train.sh：
```bash
Important args in scripts/train.sh:
  --data_dir ./data/ by default(set in scripts/train.py default). Put SOD training data under ./data/.
  --arch mobilenetv2
  --max_epochs 60, --batch_size 16, --num_workers 6
  --lr 1e-4, --lr_mode poly(with OneCycleLR)
  --ms 1(multi-scale training), --ms1 1(random resize during training)
  --supervision 8(multi-scale supervision), --group_lr 1(backbone lr/10)
  --bcedice 1(BCE+Dice+IoU loss), --adam_beta2 0.99
  Checkpoints saved to --savedir, e.g., ./snapshots/gapnet_improved/seed2023-.../model_XX.pth
```
- Training command example
```bash
python scripts/train.py \
  --arch mobilenetv2 \
  --data_dir ./data/ \
  --savedir ./snapshots/gapnet_improved \
  --width 384 --height 384 \
  --batch_size 16 \
  --lr 1e-4 \
  --max_epochs 60 \
  --ms 1 --ms1 1 \
  --supervision 8 \
  --group_lr 1 \
  --bcedice 1 \
  --gpu_id 0
```
- Resume training
```bash
python scripts/train.py \
  ...（other args） \
  --resume ./snapshots/gapnet_improved/seed2023-/checkpoint.pth.tar
```
## How to test: SOD

- Edit scripts/test.sh to point --pretrained to your checkpoint, e.g.：

```bash
PYTHONPATH=$(pwd)：$PYTHONPATH python3 scripts/test.py \
  --data_dir ./data \
  --arch mobilenetv2 \
  --pretrained ./pretrained/model_38.pth \
  --savedir ./outputs_38
```
- Test with different checkpoints
```bash
# 测试官方预训练模型（基线对比）
python scripts/test.py \
  --data_dir ./data \
  --arch mobilenetv2 \
  --pretrained ./pretrained/gapnet.pth \
  --savedir ./outputs_pretrained

# 测试第38轮模型（推荐）
python scripts/test.py \
  --data_dir ./data \
  --arch mobilenetv2 \
  --pretrained ./pretrained/model_38.pth \
  --savedir ./outputs_38

# 测试第45轮模型（HKU-IS 最佳）
python scripts/test.py \
  --data_dir ./data \
  --arch mobilenetv2 \
  --pretrained ./pretrained/model_45.pth \
  --savedir ./outputs_45
```

This will:
- Report FLOPs and FPS（requires fvcore）.
- Save per-dataset predictions under ./outputs_*/<DatasetName>/.

## Reproducing paper settings
## Training uses：
```text
Optimizer Adam with betas (0.9, 0.99), weight_decay 1e-4
--OneCycleLR schedule with max_lr 1e-4, pct_start 0.05, cosine annealing
--Mixed precision training(AMP)with GradScaler
--Input sizes for augmentation：320/352/384；test size 384
--BCE + Dice + IoU loss with IoU weight 0.5
--Data augmentation：RandomFlip, RandomCropResize, RandomRotate(±10°), RandomColorJitter(±20%)
--Diverse supervision and global guidance implemented in the model and loss
--You can modify these via CLI flags in [scripts/train.py](scripts/train.py) and [scripts/train_video.py](scripts/train_video.py).
```
## Key differences from original GAPNet：
```text
   Aspect	         Original GAPNet	      This Work
Loss function	            BCE + Dice	          BCE + Dice + IoU
LR schedule 	          Polynomial decay	      OneCycleLR
Data augmentation	  RandomFlip + Crop 	+ RandomRotate + ColorJitter, fixed normalization order
Training precision	       FP32	        FP16 + FP32 mixed precision
Label interpolation	     Bilinear	           Nearest-neighbor
Model saving threshold	     50% epochs	              35% epochs
```

- You can modify these via CLI flags in scripts/train.py.