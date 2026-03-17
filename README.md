# U-Mamba Liver Tumor Segmentation

基于 U-Mamba 架构的肝脏肿瘤图像分割项目。U-Mamba 结合了 CNN 和 Mamba（状态空间模型）的优势，在医学图像分割任务上表现出色。

## 项目结构

```
liver_tumor_segmentation/
├── models/
│   └── umamba.py          # U-Mamba 模型实现
├── utils/
│   ├── dataset.py         # 数据加载和预处理
│   └── metrics.py          # 评估指标和损失函数
├── data/                   # 数据目录
│   ├── train/
│   │   ├── images/        # 训练图像
│   │   └── masks/         # 训练标签
│   ├── val/
│   │   ├── images/        # 验证图像
│   │   └── masks/         # 验证标签
│   └── test/
│       ├── images/        # 测试图像
│       └── masks/         # 测试标签
├── train.py               # 训练脚本
├── eval.py                # 评估脚本
├── inference.py           # 推理脚本
├── config.yaml            # 配置文件
├── requirements.txt       # 依赖包
└── README.md             # 项目说明
```

## 环境配置

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 准备数据

将数据组织成以下结构：

```
data/
├── train/
│   ├── images/          # 训练图像（NIfTI格式：.nii 或 .nii.gz）
│   │   ├── segmentation-1.nii
│   │   ├── segmentation-2.nii
│   │   ├── segmentation-28.nii
│   │   └── ...
│   └── masks/           # 训练标签（NIfTI格式：.nii 或 .nii.gz）
│       ├── segmentation-1.nii    # 与 images 中文件名一致
│       ├── segmentation-2.nii
│       ├── segmentation-28.nii
│       └── ...
├── val/
│   ├── images/
│   └── masks/
└── test/
    ├── images/
    └── masks/
```

**注意：** 
- **文件命名格式**：`segmentation-28.nii`（图像和标签使用相同文件名）
- 图像和标签文件名必须完全一致
- 支持 3D NIfTI 格式，默认使用中间切片
- 标签应为二值图像（0=背景，非0=肿瘤）
- 代码会自动按数字顺序排序文件（自然排序：1, 2, ..., 10, ..., 28）

## 使用方法

### 训练模型

```bash
python train.py \
    --data_dir ./data \
    --output_dir ./outputs \
    --batch_size 8 \
    --epochs 100 \
    --learning_rate 1e-4 \
    --img_size 256
```

或使用配置文件：

```bash
python train.py --config config.yaml
```

### 评估模型

```bash
python eval.py \
    --checkpoint ./outputs/checkpoints/best.pth \
    --data_dir ./data \
    --mode test \
    --save_dir ./results
```

### 单张图像推理

```bash
python inference.py \
    --image_path ./data/test/images/sample.nii.gz \
    --checkpoint ./outputs/checkpoints/best.pth \
    --output_path ./prediction.png \
    --save_mask
```

对于 3D NIfTI 文件，可以使用 `--slice_idx` 参数指定切片索引（默认使用中间切片）：

```bash
python inference.py \
    --image_path ./data/test/images/sample.nii.gz \
    --checkpoint ./outputs/checkpoints/best.pth \
    --slice_idx 50 \
    --output_path ./prediction.png
```

## 模型架构

U-Mamba 是一个混合架构，结合了：

1. **U-Net 结构**：编码器-解码器架构，保留空间信息
2. **Mamba 块**：状态空间模型，高效处理长序列
3. **Patch Embedding**：将图像分割成补丁进行处理

### 主要特点

- **高效性**：Mamba 的线性复杂度使其比 Transformer 更高效
- **长距离依赖**：能够捕获图像中的长距离依赖关系
- **医学图像优化**：针对医学图像分割任务进行了优化

## 评估指标

项目使用以下指标评估模型性能：

- **Dice Score**：衡量分割重叠度
- **IoU (Intersection over Union)**：交并比
- **Pixel Accuracy**：像素准确率
- **Sensitivity**：敏感性（召回率）
- **Specificity**：特异性

## 损失函数

使用组合损失函数：

```
Loss = dice_weight * DiceLoss + ce_weight * CrossEntropyLoss
```

默认权重：`dice_weight=0.5`, `ce_weight=0.5`

## 数据增强

训练时自动应用以下数据增强：

- 随机旋转90度
- 水平/垂直翻转
- 平移、缩放、旋转
- 亮度/对比度调整
- 高斯噪声

## 训练监控

使用 TensorBoard 监控训练过程：

```bash
tensorboard --logdir ./outputs/logs
```

## 模型参数

默认模型配置：

- **输入通道数**：1（灰度图像）
- **类别数**：2（背景 + 肿瘤）
- **基础维度**：64
- **各阶段深度**：[2, 2, 2, 2]
- **图像大小**：256×256
- **补丁大小**：4×4

## 注意事项

1. **内存要求**：建议使用 GPU 训练，至少 8GB 显存
2. **数据格式**：主要支持 NIfTI 格式（.nii 或 .nii.gz），也兼容 PNG、JPG 格式
3. **3D 数据处理**：对于 3D NIfTI 文件，默认使用中间切片（Z轴中间位置）
4. **图像尺寸**：建议使用 256×256 或 512×512
5. **类别平衡**：如果数据不平衡，建议调整损失函数权重
6. **NIfTI 归一化**：使用百分位数归一化（1% 和 99%）以处理异常值

## 引用

如果使用本项目，请引用相关论文：

```bibtex
@article{umamba2024,
  title={U-Mamba: Enhancing Long-range Dependency for Biomedical Image Segmentation},
  author={...},
  journal={...},
  year={2024}
}
```

## 许可证

MIT License

## 贡献

欢迎提交 Issue 和 Pull Request！

## 联系方式

如有问题，请提交 Issue。

