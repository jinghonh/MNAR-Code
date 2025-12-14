# 快速入门指南

本指南帮助你快速上手使用新的数据管理结构。

## 📋 目录

1. [安装与配置](#安装与配置)
2. [数据处理](#数据处理)
3. [查看数据](#查看数据)
4. [使用数据](#使用数据)
5. [常见问题](#常见问题)

## 1. 安装与配置

```bash
# 进入项目目录
cd "Time Series Data"

# 安装依赖
pip install -r requirements.txt

# 查看项目结构
python show_structure.py
```

## 2. 数据处理

### 方式A：一键处理（推荐新手）

生成最常用的配置：

```bash
# 生成MBOV-High 20%缺失率的数据
python src/process_all_stations_v2.py
```

这会创建：
- `data/processed/PRSA/complete/` - 完整数据
- `data/processed/PRSA/MBOV-High_20/` - 20%缺失数据

### 方式B：批量生成多个配置

```bash
# 同时生成多种缺失率
python src/process_all_stations_v2.py \
    --missing-configs "MBOV-High:0.1,MBOV-High:0.2,MBOV-High:0.3"

# 同时生成多种缺失类型
python src/process_all_stations_v2.py \
    --missing-configs "MBOV-High:0.2,MBOV-Low:0.2,MBRV:0.2,MCAR:0.2"
```

### 方式C：自定义处理

```bash
python src/process_all_stations_v2.py \
    --dataset-name PRSA \
    --data-dir data/raw/PRSA_Data_20130301-20170228 \
    --output-dir data/processed \
    --missing-configs "MBOV-High:0.2" \
    --train-ratio 0.7 \
    --val-ratio 0.15 \
    --test-ratio 0.15 \
    --seed 42
```

## 3. 查看数据

### 使用命令行工具

```bash
# 列出所有数据集
python src/utils/dataset_cli.py list

# 查看特定配置的详细信息
python src/utils/dataset_cli.py info PRSA \
    --missing-type MBOV-High \
    --missing-rate 0.2

# 比较不同配置
python src/utils/dataset_cli.py compare PRSA \
    complete MBOV-High:0.2 MBOV-Low:0.2
```

### 使用Python API

```python
from src.utils.data_manager import DataManager

# 创建管理器
manager = DataManager()

# 查看摘要
manager.print_summary()

# 列出所有数据集
datasets = manager.list_datasets()
print(datasets)
```

## 4. 使用数据

### 在Python代码中加载数据

```python
from src.utils.data_manager import DataManager

# 创建管理器
manager = DataManager(base_dir="data/processed")

# 加载数据
train, val, test, scaler, metadata = manager.load_dataset(
    dataset_name="PRSA",
    missing_type="MBOV-High",
    missing_rate=0.2
)

# 查看数据
print(f"训练集: {train.shape}")
print(f"验证集: {val.shape}")
print(f"测试集: {test.shape}")
print(f"缺失率: {metadata['missing_rate']}")

# 使用scaler进行反标准化
# original_scale = scaler.inverse_transform(train)
```

### 在模型训练中使用

```python
from src.utils.data_manager import DataManager
import torch
from torch.utils.data import DataLoader, TensorDataset

# 加载数据
manager = DataManager()
train, val, test, scaler, metadata = manager.load_dataset(
    dataset_name="PRSA",
    missing_type="MBOV-High",
    missing_rate=0.2
)

# 转换为PyTorch张量
train_tensor = torch.FloatTensor(train.values)
val_tensor = torch.FloatTensor(val.values)

# 创建DataLoader
train_dataset = TensorDataset(train_tensor)
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)

# 训练模型
# for batch in train_loader:
#     ...
```

### 运行示例代码

```bash
# 运行使用示例
python examples/data_processing_example.py
```

## 5. 常见问题

### Q1: 数据存储在哪里？

**A:** 处理后的数据存储在层级结构中：

```
data/processed/
└── {数据集名称}/
    └── {缺失类型}_{缺失率}/
        ├── train.csv
        ├── val.csv
        ├── test.csv
        ├── scaler.pkl (仅complete目录)
        ├── missing_mask.csv
        └── metadata.json
```

### Q2: 如何生成不同缺失率的数据？

**A:** 使用`--missing-configs`参数：

```bash
python src/process_all_stations_v2.py \
    --missing-configs "MBOV-High:0.1,MBOV-High:0.2,MBOV-High:0.3"
```

### Q3: 如何避免数据被覆盖？

**A:** 新结构会自动为不同的配置创建不同的目录：
- `MBOV-High_10/` - 10%缺失率
- `MBOV-High_20/` - 20%缺失率
- `MBOV-High_30/` - 30%缺失率

它们互不干扰，可以同时存在。

### Q4: Scaler在哪里？

**A:** Scaler只保存在`complete/`目录下。当加载其他配置时，DataManager会自动从`complete/`目录加载scaler。

### Q5: 如何删除不需要的配置？

**A:** 使用CLI工具：

```bash
python src/utils/dataset_cli.py delete PRSA \
    --missing-type MBOV-High \
    --missing-rate 0.3 \
    --force
```

或者直接删除对应目录：

```bash
rm -rf data/processed/PRSA/MBOV-High_30/
```

### Q6: metadata.json包含什么信息？

**A:** 包含完整的数据集信息：

```json
{
  "dataset_name": "PRSA",
  "missing_type": "MBOV-High",
  "missing_rate": 0.2,
  "created_at": "2025-10-08T14:30:00",
  "n_samples": {...},
  "n_features": 11,
  "features": [...],
  "split_ratios": {...},
  "preprocessing": {...},
  "missing_params": {...}
}
```

### Q7: 如何处理其他数据集？

**A:** 使用`--dataset-name`参数：

```bash
python src/process_all_stations_v2.py \
    --dataset-name MyDataset \
    --data-dir data/raw/MyDataset \
    --missing-configs "MBOV-High:0.2"
```

### Q8: 如何查看某个配置的缺失位置？

**A:** 查看`missing_mask.csv`文件：

```python
import pandas as pd

mask = pd.read_csv(
    "data/processed/PRSA/MBOV-High_20/missing_mask.csv",
    index_col=0,
    parse_dates=True
)

# True表示该位置是人工设置的缺失
print(mask.head())
```

## 📚 进一步学习

- **详细的项目结构**: [PROJECT_STRUCTURE.md](PROJECT_STRUCTURE.md)
- **数据管理完整指南**: [docs/DATA_MANAGEMENT_GUIDE.md](docs/DATA_MANAGEMENT_GUIDE.md)
- **项目总体介绍**: [README.md](README.md)

## 💡 最佳实践

1. **先生成complete数据**：总是先生成complete配置，因为它包含scaler
2. **使用有意义的数据集名称**：便于管理多个数据集
3. **定期查看数据摘要**：使用`dataset_cli.py list`查看所有配置
4. **保留metadata**：不要删除metadata.json，它对实验追踪很重要
5. **使用版本控制**：虽然数据不入Git，但脚本和配置要版本控制

## 🎯 典型工作流程

```bash
# 1. 查看项目结构
python show_structure.py

# 2. 处理数据（生成多个配置）
python src/process_all_stations_v2.py \
    --missing-configs "MBOV-High:0.1,MBOV-High:0.2,MBOV-High:0.3"

# 3. 查看生成的数据
python src/utils/dataset_cli.py list

# 4. 查看特定配置
python src/utils/dataset_cli.py info PRSA --missing-type MBOV-High --missing-rate 0.2

# 5. 运行示例代码
python examples/data_processing_example.py

# 6. 在你的代码中使用
# （参考上面的"使用数据"部分）
```

---

**需要帮助？** 查看详细文档或提交Issue。

