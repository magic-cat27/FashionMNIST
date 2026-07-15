# 位置可变的 FashionMNIST 图像分类

基于 CNN 和 Vision Transformer (ViT) 对**位置可变**的 FashionMNIST 进行分类实验。

## 项目结构

```
FashionMNIST/
├── cnn_mnist.py                                     # 模型、数据集、训练工具（核心代码）
├── canvas_fashion_mnist.ipynb                       # 位置可变 FashionMNIST 实验 Notebook
├── origin_cnn_fashionmnist.ipynb                    # 原始 28×28 FashionMNIST (未加入画布)
├── 3. 位置可变的 FashionMNIST 数据生成 .pdf            # 需求文档：数据生成
├── 5. 实验实现 .pdf                                  # 需求文档：实验实现
├── data.ods                                         # 实验结果记录表
├── data/
│   ├── FashionMNIST/                                # FashionMNIST 原始数据
│   └── MNIST/                                       # MNIST 原始数据
├── model/                                           # 训练好的模型 checkpoint
├── plot/                                            # 训练曲线图
└── README.md
```

## 数据集：TranslatedFashionMNIST

将原始 28×28 FashionMNIST 图像放置到 64×64 的画布上，支持两种模式：

| 模式 | 行为 | 变量 |
|------|------|------|
| **A（随机）** | 28×28 图像在画布内随机平移 | `is_random=True` |
| **B（居中）** | 28×28 图像固定在画布正中央 | `is_random=False` |

每张图保存三类信息：`images` (N, 1, 64, 64)、`labels` (N,)、`positions` (N, 2)。

惰性生成设计：`__getitem__` 按需创建 canvas，内存只占一个 batch 的大小。

## 模型架构

### Fashion_MNISTCNN

三层卷积 + MaxPool + 全连接：

```
(1, 64, 64) → Conv1(32) → Pool → (32, 32, 32)
            → Conv2(64) → Pool → (64, 16, 16)
            → Conv3(128) → Pool → (128, 8, 8)
            → Flatten(8192) → FC(256) → FC(10)
```

参数量：~2.19M

### Fashion_MNISTViT

标准 ViT，绝对位置编码：

```
(1, 64, 64) → PatchEmbed(8×8) → (64, 128) patches
            → + CLS token → (65, 128)
            → + Position Embedding → (65, 128)
            → TransformerEncoder ×4 → (65, 128)
            → CLS → LayerNorm → Linear(10)
```

参数量：~3.26M

### Fashion_MNISTViT_Position

改进的 2D 分解位置编码：

```
pos(row, col) = x_embed[col] + y_embed[row]
```

将位置编码从 `(65, 128)` = 8320 参数压缩为 `(8, 128) × 2` = 2048 参数。对未见过行列组合的泛化能力更强。

参数量：~3.24M

## 实验结果

| # | 模型 | 数据模式 | Train Acc | Val Acc | Test Acc |
|---|------|----------|-----------|---------|----------|
| 1 | CNN (baseline) | 原始 28×28 | 98.68% | 92.87% | 91.95% |
| 2 | CNN | 居中 (B) | 95.13% | 92.82% | 92.03% |
| 3 | CNN | 随机 (A) | 89.76% | 85.58% | 84.94% |
| 4 | CNN + ones canvas | 居中 (B) | 94.88% | 93.07% | 92.06% |
| 5 | CNN + ones canvas | 随机 (A) | 91.77% | 85.03% | 84.27% |
| 6 | ViT | 居中 (B) | 87.65% | 87.52% | 86.71% |
| 7 | ViT | 随机 (A) | 77.68% | 76.85% | 76.11% |
| 8 | **ViT + 2D Pos** | 居中 (B) | 88.35% | 88.32% | 86.11% |
| 9 | **ViT + 2D Pos** | 随机 (A) | 79.33% | 76.92% | 76.64% |

### 关键发现

1. **CNN 对位置变化更鲁棒**：随机模式仅降 ~7%，CNN 的卷积平移等变性天然适应位置变化。
2. **ViT 对位置变化敏感**：绝对位置编码下，随机模式降 ~10%。因为绝对位置编码学到的是"位置 0~63 各是什么"，训练和测试的位置分布偏移会导致性能下降。
3. **2D 分解位置编码与标准ViT无异**：仍为绝对位置编码，故该编码方式并没有显著提升。后续改进方向：相对位置编码[RoPE](https://arxiv.org/abs/2104.09864)
4. **用 zeros or ones 做画布背景对 CNN 影响不大**：背景是 0 还是 1 对卷积滤波器来说只是 bias 偏移。

## 实验对照（需求中的 4 组 Setting）

| Setting | 训练 | 测试 | Train→Test Gap |
|---------|------|------|-----------------|
| 1 | A | A | ViT: -1.53%, CNN: -4.82% |
| 2 | B | B | ViT: -0.94%, CNN: -3.10% |
| 3 | A | B | 待跑 |
| 4 | B | A | 待跑 |

