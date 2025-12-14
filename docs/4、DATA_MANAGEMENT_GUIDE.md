# 数据管理指南

本文档说明如何使用新的层级化数据组织结构来管理不同的数据集、缺失类型和缺失率。

## 📁 新的目录结构

```
data/processed/
├── PRSA/                      # 数据集名称
│   ├── complete/              # 完整数据（无人工缺失）
│   │   ├── train.csv
│   │   ├── val.csv
│   │   ├── test.csv
│   │   ├── scaler.pkl
│   │   └── metadata.json
│   │
│   ├── MBOV-High_10/          # MBOV-High, 10%缺失率
│   │   ├── train.csv
│   │   ├── val.csv
│   │   ├── test.csv
│   │   ├── missing_mask.csv
│   │   └── metadata.json
│   │
│   ├── MBOV-High_20/          # MBOV-High, 20%缺失率
│   ├── MBOV-High_30/          # MBOV-High, 30%缺失率
│   ├── MBOV-Low_20/           # MBOV-Low, 20%缺失率
│   ├── MBRV_20/               # MBRV, 20%缺失率
│   └── MCAR_20/               # MCAR, 20%缺失率
│
└── OtherDataset/              # 其他数据集
    └── complete/
```

## 🎯 核心优势

### 1. **避免数据覆盖**
- 不同缺失类型保存在不同目录
- 不同缺失率保存在不同目录
- 可以同时保存多个实验配置

### 2. **清晰的组织结构**
- 一级目录：数据集名称（如PRSA、PM25等）
- 二级目录：缺失配置（类型_缺失率）
- 易于查找和管理

### 3. **完整的元数据**
- 每个配置都有metadata.json
- 记录所有处理参数
- 便于实验追踪和复现

## 🚀 快速开始

### 1. 数据处理

#### 方式A：使用新版批处理脚本（推荐）

```bash
# 生成单个配置
python src/process_all_stations_v2.py \
    --dataset-name PRSA \
    --missing-configs "MBOV-High:0.2"

# 同时生成多个配置
python src/process_all_stations_v2.py \
    --dataset-name PRSA \
    --missing-configs "MBOV-High:0.1,MBOV-High:0.2,MBOV-High:0.3,MBOV-Low:0.2,MCAR:0.2"

# 自定义参数
python src/process_all_stations_v2.py \
    --dataset-name PRSA \
    --data-dir data/raw/PRSA_Data_20130301-20170228 \
    --output-dir data/processed \
    --missing-configs "MBOV-High:0.2,MBRV:0.2" \
    --train-ratio 0.7 \
    --val-ratio 0.15 \
    --test-ratio 0.15 \
    --seed 42
```

#### 方式B：使用Python API

```python
from src.utils.data_manager import DataManager
from src.preprocessing.data_preprocessing import DataPreprocessor, split_data, standardize_data
from src.missing_generation.missing_generator import MissingGenerator

# 创建管理器
data_manager = DataManager(base_dir="data/processed")

# 预处理数据
preprocessor = DataPreprocessor()
df = preprocessor.preprocess("data/raw/xxx.csv")

# 划分和标准化
train, val, test = split_data(df, 0.7, 0.15, 0.15)
train_s, val_s, test_s, scaler = standardize_data(train, val, test)

# 保存完整数据
data_manager.save_dataset(
    dataset_name="PRSA",
    train=train_s,
    val=val_s,
    test=test_s,
    scaler=scaler,
    missing_type="complete",
    missing_rate=0.0
)

# 生成缺失数据
generator = MissingGenerator(missing_type='MBOV-High', missing_rate=0.2)
df_mnar, metadata = generator.generate(df)

# 划分和标准化缺失数据
train_m, val_m, test_m = split_data(df_mnar, 0.7, 0.15, 0.15)
train_ms, val_ms, test_ms, _ = standardize_data(train_m, val_m, test_m, scaler=scaler)

# 保存缺失数据
data_manager.save_dataset(
    dataset_name="PRSA",
    train=train_ms,
    val=val_ms,
    test=test_ms,
    missing_type="MBOV-High",
    missing_rate=0.2,
    metadata=metadata
)
```

### 2. 数据加载

```python
from src.utils.data_manager import DataManager

# 创建管理器
manager = DataManager(base_dir="data/processed")

# 加载特定配置的数据
train, val, test, scaler, metadata = manager.load_dataset(
    dataset_name="PRSA",
    missing_type="MBOV-High",
    missing_rate=0.2
)

print(f"训练集形状: {train.shape}")
print(f"验证集形状: {val.shape}")
print(f"测试集形状: {test.shape}")
print(f"缺失率: {metadata['missing_rate']}")
```

### 3. 数据集管理

```bash
# 列出所有数据集
python src/utils/dataset_cli.py list

# 查看特定配置的详细信息
python src/utils/dataset_cli.py info PRSA --missing-type MBOV-High --missing-rate 0.2

# 比较不同配置
python src/utils/dataset_cli.py compare PRSA complete MBOV-High:0.2 MBOV-Low:0.2

# 删除特定配置
python src/utils/dataset_cli.py delete PRSA --missing-type MBOV-High --missing-rate 0.3
```

## 📋 命名规范

### 目录命名

```
{DatasetName}/{MissingType}_{MissingRate}/

规则：
- DatasetName: 数据集名称，如 PRSA, PM25, etc.
- MissingType: 缺失类型，如 MBOV-High, MBOV-Low, MBRV, Mixed, MCAR
- MissingRate: 缺失率百分比整数，如 10, 20, 30 (对应0.1, 0.2, 0.3)

特例：
- 完整数据: complete/ (无MissingRate)
```

### 文件命名

每个配置目录下包含：

| 文件名 | 说明 | 是否必需 |
|--------|------|---------|
| `train.csv` | 训练集数据 | 是 |
| `val.csv` | 验证集数据 | 是 |
| `test.csv` | 测试集数据 | 是 |
| `scaler.pkl` | 标准化器 | complete目录必需 |
| `missing_mask.csv` | 缺失位置掩码 | 缺失数据目录建议有 |
| `metadata.json` | 元数据信息 | 是 |

## 📊 元数据格式

`metadata.json` 包含完整的配置信息：

```json
{
  "dataset_name": "PRSA",
  "missing_type": "MBOV-High",
  "missing_rate": 0.2,
  "created_at": "2025-10-08T14:30:00",
  
  "n_samples": {
    "train": 24000,
    "val": 5142,
    "test": 5142,
    "total": 34284
  },
  
  "n_features": 11,
  "features": ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3", "TEMP", "PRES", "DEWP", "RAIN", "WSPM"],
  
  "split_ratios": {
    "train": 0.7,
    "val": 0.15,
    "test": 0.15
  },
  
  "preprocessing": {
    "normalization": "standard",
    "include_wind_direction": false,
    "excluded_columns": []
  },
  
  "missing_params": {
    "type": "MBOV-High",
    "description": "基于高值的缺失...",
    "target_columns": ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3"]
  },
  
  "seed": 42,
  "config_path": "data/processed/PRSA/MBOV-High_20"
}
```

## 🔧 常见使用场景

### 场景1：对比不同缺失率的影响

```bash
# 生成10%, 20%, 30%三种缺失率
python src/process_all_stations_v2.py \
    --missing-configs "MBOV-High:0.1,MBOV-High:0.2,MBOV-High:0.3"

# 训练模型并比较
python src/train.py --missing-type MBOV-High --missing-rate 0.1
python src/train.py --missing-type MBOV-High --missing-rate 0.2
python src/train.py --missing-type MBOV-High --missing-rate 0.3
```

### 场景2：对比不同缺失类型

```bash
# 生成多种缺失类型（相同缺失率）
python src/process_all_stations_v2.py \
    --missing-configs "MBOV-High:0.2,MBOV-Low:0.2,MBRV:0.2,MCAR:0.2"

# 对比结果
python src/utils/dataset_cli.py compare PRSA \
    MBOV-High:0.2 MBOV-Low:0.2 MBRV:0.2 MCAR:0.2
```

### 场景3：处理多个数据集

```bash
# 处理PRSA数据集
python src/process_all_stations_v2.py \
    --dataset-name PRSA \
    --data-dir data/raw/PRSA_Data_20130301-20170228 \
    --missing-configs "MBOV-High:0.2"

# 处理另一个数据集
python src/process_all_stations_v2.py \
    --dataset-name PM25 \
    --data-dir data/raw/PM25_Data \
    --missing-configs "MBOV-High:0.2"

# 查看所有数据集
python src/utils/dataset_cli.py list
```

### 场景4：批量实验

创建实验配置文件 `experiments.sh`:

```bash
#!/bin/bash

# 生成多种配置的数据
configs=(
    "MBOV-High:0.1"
    "MBOV-High:0.2"
    "MBOV-High:0.3"
    "MBOV-Low:0.2"
    "MBRV:0.2"
    "MCAR:0.2"
)

for config in "${configs[@]}"; do
    python src/process_all_stations_v2.py \
        --missing-configs "$config"
done

# 对每个配置训练模型
for config in "${configs[@]}"; do
    IFS=':' read -r type rate <<< "$config"
    python src/train.py \
        --missing-type "$type" \
        --missing-rate "$rate" \
        --output-dir "results/exp_${type}_${rate}"
done
```

## 💡 最佳实践

### 1. 数据版本控制

```python
# 在metadata中添加版本信息
metadata = {
    "version": "1.0",
    "description": "初始版本，使用线性插值填充原始缺失值",
    "changes": [
        "2025-10-08: 初始创建"
    ]
}

data_manager.save_dataset(..., metadata=metadata)
```

### 2. 实验追踪

```python
# 记录实验配置
experiment_config = {
    "experiment_id": "exp_001",
    "data_config": {
        "dataset": "PRSA",
        "missing_type": "MBOV-High",
        "missing_rate": 0.2
    },
    "model_config": {
        "type": "VAE",
        "latent_dim": 16
    }
}

# 保存到results目录
import json
with open("results/exp_001/config.json", "w") as f:
    json.dump(experiment_config, f, indent=2)
```

### 3. 数据完整性检查

```python
from src.utils.data_manager import DataManager

manager = DataManager()

# 检查数据完整性
datasets = manager.list_datasets()
for dataset_name, configs in datasets.items():
    print(f"\n检查数据集: {dataset_name}")
    for config in configs:
        try:
            train, val, test, scaler, metadata = manager.load_dataset(
                dataset_name=dataset_name,
                missing_type=config['missing_type'],
                missing_rate=config['missing_rate']
            )
            print(f"  ✓ {config['config_name']}: OK")
        except Exception as e:
            print(f"  ✗ {config['config_name']}: ERROR - {e}")
```

### 4. 清理旧数据

```bash
# 列出所有配置
python src/utils/dataset_cli.py list

# 删除不需要的配置
python src/utils/dataset_cli.py delete PRSA \
    --missing-type MBOV-High \
    --missing-rate 0.15 \
    --force
```

## ⚠️ 注意事项

1. **Scaler的位置**
   - Scaler只保存在`complete/`目录
   - 其他配置需要从`complete/`目录加载scaler
   - DataManager会自动处理这个逻辑

2. **缺失掩码**
   - `missing_mask.csv`记录人工设置的缺失位置
   - 用于评估时只在缺失位置计算指标
   - 与原始数据可能存在的缺失区分开

3. **路径一致性**
   - 确保所有脚本使用相同的base_dir
   - 建议在配置文件中统一管理

4. **大文件管理**
   - processed目录可能会很大
   - 使用`.gitignore`排除
   - 考虑使用DVC管理数据版本

## 🔄 从旧结构迁移

如果你有旧的数据结构，可以使用迁移脚本：

```python
# migration_script.py
from src.utils.data_manager import DataManager
import pandas as pd

old_dir = "old_data/processed"
manager = DataManager(base_dir="data/processed")

# 迁移示例
train = pd.read_csv(f"{old_dir}/train_mnar.csv", index_col=0, parse_dates=True)
val = pd.read_csv(f"{old_dir}/val_mnar.csv", index_col=0, parse_dates=True)
test = pd.read_csv(f"{old_dir}/test_mnar.csv", index_col=0, parse_dates=True)

manager.save_dataset(
    dataset_name="PRSA",
    train=train,
    val=val,
    test=test,
    missing_type="MBOV-High",
    missing_rate=0.2,
    metadata={"migrated_from": old_dir}
)
```

## 📚 相关文档

- [PROJECT_STRUCTURE.md](../PROJECT_STRUCTURE.md) - 完整的项目结构说明
- [README.md](../README.md) - 项目总体介绍
- API文档（待补充）

---

**最后更新**: 2025-10-08

