# 基于MobileNetV3的垃圾分类深度学习实验

[![Python](https://img.shields.io/badge/Python-3.7+-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-Apache--2.0-green.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20Linux%20%7C%20macOS-lightgrey.svg)]()

本项目使用卷积神经网络（MobileNetV3）对265类生活垃圾进行图像分类，实现智能垃圾分类功能。项目基于PyTorch框架开发，包含完整的数据处理、模型训练、验证和部署流程。

**项目特点：**
- 🎯 265个生活垃圾类别的精确分类
- 🚀 基于MobileNetV3的轻量化模型设计
- 📊 完整的训练监控和可视化工具
- 🔍 详细的模型验证和测试流程
- 📈 损失曲线和性能指标分析

> 📝 **说明**：本项目包含实验报告文档 `深度学习实验报告.docx`，可直接用于作业提交。项目基于《PyTorch计算机视觉与深度学习》中的车牌识别项目架构扩展实现。



## 🔧 环境配置

### 硬件要求
- **GPU**: NVIDIA GTX 4060 (8GB显存) 或更高
- **RAM**: 16GB+ 推荐
- **存储**: 至少20GB可用空间

### 软件环境
- **IDE**: PyCharm / VS Code
- **Python**: 3.8+
- **环境管理**: Miniconda/Anaconda
- **版本控制**: Git

### 数据集
- **来源**: [魔搭社区 - garbage265数据集](https://www.modelscope.cn/datasets/tany0699/garbage265/files)
- **大小**: 13GB，包含147,674张图像
- **类别**: 265类生活垃圾

### 依赖安装

1. 创建虚拟环境：
```bash
conda create -n garbage_classification python=3.8
conda activate garbage_classification
```

2. 安装依赖库：
```bash
pip install -r requirements.txt
```

⚠️ **提示**:推荐使用GPU进行训练



## 📁 项目结构

```
Deep_Learning_Sxperiment-Report/
├── 📄 Full_data_version.py          # 全量数据训练脚本（高精度）
├── 📄 Medium_precision_data_version.py  # 中等精度训练脚本
├── 📄 Quick_Data_Version.py         # 快速训练脚本（低精度）
├── 📄 Loss_curve_generation.py      # 损失曲线可视化工具
├── 📄 Model_Validation.py           # 模型验证和测试脚本
├── 📄 requirements.txt              # 项目依赖列表
├── 📄 README.md                     # 项目说明文档
├── 📂 Reference_Documentation/      # 参考文档
│   ├── 📄 dataset.pdf               # 数据集说明文档
│   ├── 📄 train.pdf                 # 训练相关文档
│   └── 📄 utils.pdf                 # 工具函数文档
├── 📂 png/                          # 图片资源
│   ├── 📄 training_loss_curve.png   # 训练损失曲线图
│   ├── 📄 image-20251202172108616.png
│   └── 📄 image-20251202172232326.png
├── 📂 runs/                         # 训练输出目录
│   ├── 📄 mobilenetv3_garbage265_*.pth    # 训练模型权重
│   └── 📄 class_indices.json        # 类别索引映射
├── 📂 test/                         # 测试图片
│   ├── 📄 06d974aaaf44_1434.jpg
│   ├── 📄 0fdb73587b8b_194.jpg
│   └── 📄 d87a773e0a81_78.jpg
├── 📂 train_loss.png               # 训练损失图
├── 📂 training_loss_curve.png      # 训练曲线总览
└── 📄 深度学习实验报告.docx          # 实验报告文档
```





## 🚀 快速开始

如果已经下载了plt权重文件，则可以直接跳转到 步骤4 进行推理

### 步骤1: 下载和准备数据集

#### 1.1 克隆数据集仓库

```bash
# 确保安装Git LFS
git lfs install

# 克隆数据集
git clone https://www.modelscope.cn/datasets/tany0699/garbage265.git
```

#### 1.2 下载附加数据文件

访问 [魔搭社区数据文件页面](https://www.modelscope.cn/datasets/tany0699/garbage265/files) 手动下载额外的数据文件

```
https://www.modelscope.cn/datasets/tany0699/garbage265/files
```

![数据集下载页面](png/image-20251202172108616.png)

#### 1.3 组织数据集结构

解压下载的文件，确保数据集按以下结构组织：

![正确的数据集结构](png/image-20251202172232326.png)

> 📋 **提示**: 保持数据集根目录结构完整，确保训练脚本能正确访问所有类别文件夹





### 步骤2: 模型训练

⚠️ **重要提醒**: 
- 训练过程请勿中断，否则需要重新开始
- 训练完成后，请保存控制台日志用于后续分析
- 建议选择中等精度模型进行实验，效果与时间平衡最佳

#### 2.1 训练脚本选择

项目提供三种不同规模的训练脚本，适应不同的硬件配置和实验需求：

| 脚本文件 | 训练规模 | GPU要求 | 预计耗时 | 推荐场景 |
|---------|---------|---------|----------|----------|
| `Full_data_version.py` | 全量数据训练 | RTX 4060 8GB+ | ~19小时 | 生产环境、高精度要求 |
| `Medium_precision_data_version.py` | 中等精度训练 | RTX 4060 8GB | ~30分钟 | **实验研究、推荐选择** |
| `Quick_Data_Version.py` | 快速原型训练 | RTX 4060 8GB | ~12分钟 | 算法验证、快速测试 |

#### 2.2 启动训练

选择合适的训练脚本并执行：

```bash
# 中等精度训练（推荐）
python Medium_precision_data_version.py

# 或根据需求选择其他训练脚本
python Full_data_version.py
python Quick_Data_Version.py
```

#### 2.3 训练输出成果

每次训练完成后，你将获得以下成果文件：

1. **🎯 模型权重**: `runs/mobilenetv3_garbage265_*.pth`
2. **📊 训练曲线**: `training_loss_curve.png` - 损失和准确率变化
3. **🔥 混淆矩阵**: `confusion_matrix.png` - 分类性能可视化
4. **📝 训练日志**: `runs/training.log` - 详细的训练过程记录





### 步骤3: 损失曲线可视化

#### 3.1 曲线生成工具

使用 `Loss_curve_generation.py` 脚本生成训练损失曲线图。该工具会从训练控制台日志中提取损失数据并生成可视化图表。

#### 3.2 提取训练数据

从训练控制台日志中提取关键指标数据：

```python
# 示例：从训练日志中提取的损失数据
epoch_losses = [2.1496, 1.6523, 1.4392, 1.2518, 1.1285]
epochs = [1, 2, 3, 4, 5]
val_accuracies = [59.94, 62.48, 65.31, 67.44, 68.63]  # 验证准确率(%)
val_f1_scores = [53.28, 55.85, 58.54, 61.15, 62.69]  # F1分数(%)
```

#### 3.3 运行可视化脚本

```bash
python Loss_curve_generation.py
```

#### 3.4 生成效果

脚本将生成包含训练损失、验证准确率和F1分数的综合图表：

![训练损失曲线](png/training_loss_curve.png)

> 💡 **提示**: 建议将控制台训练日志与可视化脚本结合使用，AI助手可以帮助自动化数据提取和图表生成过程





### 步骤4: 模型验证与测试

#### 4.1 模型验证脚本

使用 `Model_Validation.py` 脚本对训练好的模型进行验证和测试，评估模型在垃圾分类任务上的性能表现。

#### 4.2 配置验证参数

在 `Model_Validation.py` 中配置以下关键参数：

**🔧 模型权重路径**:
```python
model.load_state_dict(torch.load('runs/mobilenetv3_garbage265_second.pth', map_location=device))
```

**🖼️ 测试图片路径**:
```python
img_path = "./test/06d974aaaf44_1434.jpg"
```

#### 4.3 运行验证测试

```bash
python Model_Validation.py
```

#### 4.4 验证输出

验证过程将输出：
- 🏷️ **预测类别**: 模型的分类结果
- 📊 **置信度分数**: 预测结果的置信度
- 🎯 **分类准确性**: 模型的整体性能指标
- 📈 **详细分析**: 各类别的识别效果

## ✅ 完整实验流程总结

以上四个步骤涵盖了完成垃圾分类深度学习实验的完整流程：

1. **📥 数据准备** → 下载并组织265类垃圾数据集
2. **🚀 模型训练** → 使用MobileNetV3进行分类模型训练  
3. **📊 可视化分析** → 生成损失曲线和性能图表
4. **🔍 模型验证** → 测试模型在实际垃圾分类中的效果

> 📝 **适用性说明**: 本实验流程具有通用性，对于其他图像分类数据集，只需进行相应的路径和类别数量调整即可复用。

## 🎯 项目特色

- **📚 完整的实验报告**: 包含详细的实验过程和结果分析
- **🛠️ 多样化训练选项**: 提供高、中、低三种精度的训练脚本
- **📈 专业可视化工具**: 自动生成训练曲线和性能分析图表
- **🔬 学术研究友好**: 可直接用于课程作业和学术研究
- **💡 易于扩展**: 支持自定义数据集和模型架构调整



# 数据集描述

## 数据集简介

147674张带中文标签的生活垃圾图像集，包含可回收垃圾、厨余垃圾、有害垃圾、其他垃圾4个标准垃圾大类，覆盖常见的食品，厨房用品，家具，家电等265个垃圾小类。其中训练集133038张图像，验证集14642张图像，均从海量中文互联网社区语料进行提取，整理出频率较高的常见生活垃圾名称，数据大小为13GB。  

## 数据集支持的任务

中文类别名称的生活垃圾分类

## 数据集的格式和结构

### 数据格式

数据集包括训练集train和验证集val，train和val文件夹之下按文件夹进行分类，共有265个子文件夹，同类别标签的图片在同一个文件夹下，图片格式为JPG。同时包含与标注文件中label id相对应的中文类名文件classname.txt。

### 数据集加载方式

```python
from modelscope.msdatasets import MsDataset
from modelscope.utils.constant import DownloadMode

ms_train_dataset = MsDataset.load(
            'garbage265', namespace='tany0699',
            subset_name='default', split='train',
            download_mode=DownloadMode.REUSE_DATASET_IF_EXISTS) # 加载训练集
print(next(iter(ms_train_dataset)))

val_dataset = MsDataset.load(
    'garbage265', 
    namespace='tany0699',
    subset_name='default', 
    split='validation',
    download_mode=DownloadMode.REUSE_DATASET_IF_EXISTS
)

# 查看数据样本
train_sample = next(iter(train_dataset))
val_sample = next(iter(val_dataset))
print(f"训练样本: {train_sample}")
print(f"验证样本: {val_sample}")
```

### 数据分片

本数据集包含train和val数据集。

| 子数据集 |  train |    val | test |
| -------- | -----: | -----: | ---: |
| default  | 训练集 | 验证集 |    / |


### Clone with HTTP

```bash
git clone https://www.modelscope.cn/datasets/tany0699/garbage265.git
```



## 💡 实验总结与建议

### 实验成果

通过本项目实验，我们成功实现了：

- **🎯 分类准确率**: 在265类垃圾分类任务上达到68.63%的验证准确率
- **📊 模型性能**: F1分数达到62.69%，具备良好的分类能力
- **⏱️ 训练效率**: 中等精度模型仅需30分钟完成训练
- **🛠️ 工程完整**: 实现了从数据准备到模型部署的完整流程

### 实验注意事项

1. **⚠️ 训练稳定性**: 训练过程中请确保电源稳定，避免意外断电导致训练中断
2. **💾 数据管理**: 建议定期备份训练好的模型权重和实验结果
3. **🔧 参数调优**: 可根据实际需求调整学习率、批大小等超参数
4. **📈 性能监控**: 建议监控GPU内存使用情况，避免内存溢出

### 扩展方向

- **🔍 迁移学习**: 尝试使用其他预训练模型（如ResNet、EfficientNet）
- **📊 数据增强**: 增加更多数据增强策略提高模型泛化能力
- **🎛️ 超参优化**: 使用网格搜索或贝叶斯优化寻找最佳超参数
- **🌐 部署应用**: 将训练好的模型部署到Web或移动端应用

## 📄 文档说明

> ⚠️ **重要声明**: 
> - 提供的 `深度学习实验报告.docx` 文档仅适用于学校作业提交
> - 实验报告内容经过AI辅助生成，如需用于正式研究请进一步验证和完善
> - 代码实现基于PyTorch深度学习框架，具有少量的学习参考价值

## 📞 技术支持

如在实验过程中遇到问题，建议：

1. **🔍 检查环境**: 确认CUDA、PyTorch等依赖版本兼容性
2. **📚 参考文档**: 查看 `Reference_Documentation/` 目录下的技术文档
3. **🐛 错误排查**: 仔细阅读控制台错误信息，通常能提供有用的调试线索

---

*本项目旨在为深度学习初学者提供完整的垃圾分类实验参考，欢迎学习交流和改进建议！* 🚀
=======
