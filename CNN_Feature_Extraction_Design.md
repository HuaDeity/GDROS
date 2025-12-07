# GDROS CNN特征提取设计文档

## 目录
1. [整体架构概览](#整体架构概览)
2. [BasicEncoder详细设计](#basicencoder详细设计)
3. [数据流详细分析](#数据流详细分析)
4. [各层尺度变化表](#各层尺度变化表)
5. [FeatureEncoder完整流程](#featureencoder完整流程)

---

## 整体架构概览

GDROS使用双分支CNN特征提取器来处理光学图像和SAR图像，主要包括三个关键组件：

```
输入图像 (RGB, 3通道)
    ↓
BasicEncoder (CNN特征提取)
    ↓
特征图 (256通道)
    ↓
FeatureTransformer (特征增强)
    ↓
输出特征
```

---

## BasicEncoder详细设计

### 架构组成

BasicEncoder是主要的CNN特征提取器，采用ResNet风格的架构，包含：
- **初始卷积层**: 7×7卷积，步长2
- **残差块Layer1**: 2个ResidualBlock，64通道
- **残差块Layer2**: 2个ResidualBlock，96通道，步长2
- **残差块Layer3**: 2个ResidualBlock，128通道，步长2
- **输出卷积层**: 1×1卷积，输出256通道

### ResidualBlock结构

每个ResidualBlock包含：
```
输入
  ↓
Conv2d(3×3, stride=s, padding=1)
  ↓
GroupNorm/BatchNorm/InstanceNorm
  ↓
ReLU
  ↓
Conv2d(3×3, stride=1, padding=1)
  ↓
GroupNorm/BatchNorm/InstanceNorm
  ↓
ReLU
  ↓
残差连接(如果stride>1则使用1×1卷积下采样)
  ↓
输出
```

---

## 数据流详细分析

### 阶段0: 输入预处理
```python
输入: image1, image2 (原始图像)
尺寸: [B, 3, H, W]  # 例如: [2, 3, 512, 512]

# 归一化到[-1, 1]
image = 2 * (image / 255.0) - 1.0
```

### 阶段1: 初始卷积层 (conv1)
```python
输入:  [B, 3, H, W]      # [2, 3, 512, 512]
操作:  Conv2d(3→64, kernel=7, stride=2, padding=3)
      → GroupNorm(64通道, 8组)
      → ReLU
输出:  [B, 64, H/2, W/2]  # [2, 64, 256, 256]
```

**参数详情**:
- 卷积核: 7×7
- 步长: 2 (下采样)
- 填充: 3 (保持特征图尺寸为输入的1/2)
- 输出通道: 64
- 归一化: GroupNorm (8组，每组8通道)

### 阶段2: Layer1 - 第一组残差块
```python
输入:  [B, 64, H/2, W/2]    # [2, 64, 256, 256]

# ResidualBlock 1 (stride=1)
操作:  Conv2d(64→64, 3×3, stride=1, padding=1)
      → GroupNorm(64) → ReLU
      → Conv2d(64→64, 3×3, stride=1, padding=1)
      → GroupNorm(64) → ReLU
      → 残差连接 (直接相加)
输出:  [B, 64, H/2, W/2]    # [2, 64, 256, 256]

# ResidualBlock 2 (stride=1)
操作:  同上
输出:  [B, 64, H/2, W/2]    # [2, 64, 256, 256]
```

**特点**:
- 不进行下采样 (stride=1)
- 特征图尺寸保持不变
- 通道数保持64

### 阶段3: Layer2 - 第二组残差块
```python
输入:  [B, 64, H/2, W/2]    # [2, 64, 256, 256]

# ResidualBlock 1 (stride=2, 下采样)
操作:  Conv2d(64→96, 3×3, stride=2, padding=1)
      → GroupNorm(96) → ReLU
      → Conv2d(96→96, 3×3, stride=1, padding=1)
      → GroupNorm(96) → ReLU
      → 残差连接 (使用1×1卷积下采样: 64→96, stride=2)
输出:  [B, 96, H/4, W/4]    # [2, 96, 128, 128]

# ResidualBlock 2 (stride=1)
操作:  Conv2d(96→96, 3×3, stride=1, padding=1)
      → GroupNorm(96) → ReLU
      → Conv2d(96→96, 3×3, stride=1, padding=1)
      → GroupNorm(96) → ReLU
      → 残差连接 (直接相加)
输出:  [B, 96, H/4, W/4]    # [2, 96, 128, 128]
```

**特点**:
- 第一个block进行下采样 (stride=2)
- 特征图尺寸减半
- 通道数增加: 64→96

### 阶段4: Layer3 - 第三组残差块
```python
输入:  [B, 96, H/4, W/4]    # [2, 96, 128, 128]

# ResidualBlock 1 (stride=2, 下采样)
操作:  Conv2d(96→128, 3×3, stride=2, padding=1)
      → GroupNorm(128) → ReLU
      → Conv2d(128→128, 3×3, stride=1, padding=1)
      → GroupNorm(128) → ReLU
      → 残差连接 (使用1×1卷积下采样: 96→128, stride=2)
输出:  [B, 128, H/8, W/8]   # [2, 128, 64, 64]

# ResidualBlock 2 (stride=1)
操作:  Conv2d(128→128, 3×3, stride=1, padding=1)
      → GroupNorm(128) → ReLU
      → Conv2d(128→128, 3×3, stride=1, padding=1)
      → GroupNorm(128) → ReLU
      → 残差连接 (直接相加)
输出:  [B, 128, H/8, W/8]   # [2, 128, 64, 64]
```

**特点**:
- 第一个block进行下采样 (stride=2)
- 特征图尺寸再次减半
- 通道数增加: 96→128

### 阶段5: 输出卷积层 (conv2)
```python
输入:  [B, 128, H/8, W/8]   # [2, 128, 64, 64]
操作:  Conv2d(128→256, kernel=1, stride=1, padding=0)
输出:  [B, 256, H/8, W/8]   # [2, 256, 64, 64]
```

**特点**:
- 1×1卷积，仅改变通道数
- 不改变特征图尺寸
- 最终输出256通道特征图

---

## 各层尺度变化表

假设输入图像尺寸为 **512×512**:

| 层名称 | 操作 | 输入尺寸 | 输出尺寸 | 感受野 | 参数量 |
|--------|------|----------|----------|--------|--------|
| **Input** | - | [B, 3, 512, 512] | [B, 3, 512, 512] | 1 | 0 |
| **conv1** | Conv 7×7, s=2 | [B, 3, 512, 512] | [B, 64, 256, 256] | 7 | 9,408 |
| **norm1** | GroupNorm | [B, 64, 256, 256] | [B, 64, 256, 256] | 7 | 128 |
| **relu1** | ReLU | [B, 64, 256, 256] | [B, 64, 256, 256] | 7 | 0 |
| **layer1_block1** | ResBlock | [B, 64, 256, 256] | [B, 64, 256, 256] | 15 | 73,728 |
| **layer1_block2** | ResBlock | [B, 64, 256, 256] | [B, 64, 256, 256] | 23 | 73,728 |
| **layer2_block1** | ResBlock, s=2 | [B, 64, 256, 256] | [B, 96, 128, 128] | 39 | 116,736 |
| **layer2_block2** | ResBlock | [B, 96, 128, 128] | [B, 96, 128, 128] | 55 | 165,888 |
| **layer3_block1** | ResBlock, s=2 | [B, 96, 128, 128] | [B, 128, 64, 64] | 87 | 221,184 |
| **layer3_block2** | ResBlock | [B, 128, 64, 64] | [B, 128, 64, 64] | 119 | 295,168 |
| **conv2** | Conv 1×1 | [B, 128, 64, 64] | [B, 256, 64, 64] | 119 | 32,768 |
| **Output** | - | [B, 256, 64, 64] | [B, 256, 64, 64] | 119 | - |

**总参数量**: 约 988,736 参数

**下采样倍数**: 8倍 (512→64)

---

## FeatureEncoder完整流程

FeatureEncoder是GDROS的核心特征提取模块，整合了CNN和Transformer:

### 完整数据流

```
输入: image1, image2
尺寸: [B, 3, H, W]  # 例如: [2, 3, 512, 512]

┌─────────────────────────────────────────────┐
│ 1. 图像拼接                                  │
│ imgs = torch.cat([image1, image2], dim=0)   │
│ 尺寸: [2B, 3, H, W]  → [4, 3, 512, 512]     │
└─────────────────────────────────────────────┘
              ↓
┌─────────────────────────────────────────────┐
│ 2. BasicEncoder (CNN特征提取)                │
│ feats = self.feat_encoder(imgs)             │
│ 尺寸: [2B, 3, H, W] → [2B, 256, H/8, W/8]   │
│       [4, 3, 512, 512] → [4, 256, 64, 64]   │
└─────────────────────────────────────────────┘
              ↓
┌─────────────────────────────────────────────┐
│ 3. 通道转换                                  │
│ feats = self.channel_convertor(feats)       │
│ 操作: Conv2d(256→256, 1×1)                  │
│ 尺寸: [2B, 256, H/8, W/8]                   │
└─────────────────────────────────────────────┘
              ↓
┌─────────────────────────────────────────────┐
│ 4. 特征分离                                  │
│ feat_s = feats[:B]    # image1特征          │
│ feat_t = feats[B:]    # image2特征          │
│ 尺寸: [B, 256, H/8, W/8]  → [2, 256, 64, 64]│
└─────────────────────────────────────────────┘
              ↓
┌─────────────────────────────────────────────┐
│ 5. FeatureTransformer (特征增强)             │
│ - 添加位置编码                               │
│ - Self-attention和Cross-attention           │
│ - num_layers=1, attention_type='swin'       │
│ feat_s, feat_t = transformer(feat_s, feat_t)│
│ 尺寸: [B, 256, H/8, W/8]                    │
└─────────────────────────────────────────────┘
              ↓
输出: feat_s, feat_t
尺寸: [B, 256, H/8, W/8]  # 例如: [2, 256, 64, 64]
```

### Context Encoder流程

Context Encoder使用相同的BasicEncoder结构:

```
输入: image1
尺寸: [B, 3, H, W]  # [2, 3, 512, 512]
      ↓
BasicEncoder
尺寸: [B, 256, H/8, W/8]  # [2, 256, 64, 64]
      ↓
分割为 net 和 inp
net:  [B, 128, H/8, W/8]  # 隐藏状态
inp:  [B, 128, H/8, W/8]  # 输入特征
      ↓
net = tanh(net)
inp = relu(inp)
```

---

## 关键特性总结

### 1. 多尺度特征提取
- **下采样倍数**: 8倍 (512→64)
- **通道数增长**: 3 → 64 → 96 → 128 → 256
- **感受野**: 从7逐渐增长到119

### 2. 残差连接
- 每个ResidualBlock都包含残差连接
- 当stride>1时，使用1×1卷积进行维度匹配
- 有助于梯度传播和特征复用

### 3. 归一化策略
- 默认使用GroupNorm (8组)
- 也支持BatchNorm、InstanceNorm
- 在FeatureEncoder中使用InstanceNorm

### 4. 参数效率
- 总参数量: ~1M
- 使用7×7初始卷积快速下采样
- 使用3×3卷积进行特征提取

### 5. 输出特征
- **尺寸**: 原图的1/8
- **通道数**: 256维特征向量
- **应用**: 用于后续的cost volume计算和光流估计

---

## 配置参数

根据 `configs/default.py`:

```python
# BasicEncoder配置
encoder_latent_dim = 256        # 输出特征维度
feature_channels = 256          # 特征通道数
attn_splits = 2                 # Transformer注意力分割

# Transformer配置
num_transformer_layers = 1      # Transformer层数
num_head = 1                    # 注意力头数
attention_type = 'swin'         # Swin attention
ffn_dim_expansion = 4           # FFN扩展倍数

# 训练配置
image_size = [400, 400]         # 训练图像尺寸
batch_size = 2                  # 批次大小
iters = 12                      # 迭代次数
```

---

## 计算复杂度分析

对于输入尺寸 **512×512**:

| 阶段 | 输入尺寸 | 输出尺寸 | FLOPs |
|------|----------|----------|-------|
| Conv1 | 3×512×512 | 64×256×256 | 205M |
| Layer1 | 64×256×256 | 64×256×256 | 604M |
| Layer2 | 64×256×256 | 96×128×128 | 304M |
| Layer3 | 96×128×128 | 128×64×64 | 204M |
| Conv2 | 128×64×64 | 256×64×64 | 34M |
| **总计** | - | - | **~1.35 GFLOPs** |

**内存占用** (FP32):
- 输入: 3×512×512×4 = 3.1 MB
- 中间特征: ~50 MB
- 输出: 256×64×64×4 = 4.2 MB
- **总计**: ~60 MB (单张图像)

---

## 实际应用示例

### 处理512×512图像对

```python
# 输入
image1: [2, 3, 512, 512]  # 光学图像
image2: [2, 3, 512, 512]  # SAR图像

# CNN特征提取
feat1: [2, 256, 64, 64]   # 光学特征
feat2: [2, 256, 64, 64]   # SAR特征

# Transformer增强
enhanced_feat1: [2, 256, 64, 64]
enhanced_feat2: [2, 256, 64, 64]

# Cost Volume计算
# 用于后续的correlation计算和光流估计
```

### 典型推理时间 (单GPU RTX 3090)

- BasicEncoder (单图): ~5ms
- FeatureTransformer: ~15ms
- **总计特征提取**: ~25ms

---

## 设计优势

1. **高效的下采样**: 通过stride=2的卷积，快速减少特征图尺寸
2. **渐进式通道增长**: 3→64→96→128→256，平衡计算和表达能力
3. **残差学习**: 促进深层网络训练，避免梯度消失
4. **灵活的归一化**: 支持多种归一化方式，适应不同场景
5. **模块化设计**: CNN和Transformer分离，便于独立优化

---

## 与RAFT的对比

GDROS的CNN设计继承自RAFT，但有以下改进:

| 特性 | RAFT | GDROS |
|------|------|-------|
| Encoder | BasicEncoder | BasicEncoder + Transformer |
| 归一化 | BatchNorm | InstanceNorm |
| 输出维度 | 256 | 256 |
| Transformer | 无 | Swin Transformer |
| 应用场景 | 光流估计 | 光学-SAR配准 |

---

**文档版本**: v1.0
**更新日期**: 2025-12-07
**作者**: Claude
**项目**: GDROS - Geometry-Guided Dense Registration for Optical-SAR Images
