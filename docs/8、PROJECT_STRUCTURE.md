# 项目结构说明

## 📁 目录组织

```
Time Series Data/
│
├── data/                          # 数据目录
│   ├── raw/                       # 原始数据（不可修改）
│   │   ├── PRSA_Data_20130301-20170228/  # PRSA空气质量原始数据
│   │   │   ├── PRSA_Data_Aotizhongxin_20130301-20170228.csv
│   │   │   ├── PRSA_Data_Changping_20130301-20170228.csv
│   │   │   └── ... (其他站点数据)
│   │   └── other_dataset/         # 其他数据集
│   │
│   ├── interim/                   # 中间处理数据
│   │   ├── PRSA/                  # 按数据集组织
│   │   │   ├── cleaned/           # 清洗后的数据
│   │   │   └── encoded/           # 特征编码后的数据
│   │   └── other_dataset/
│   │
│   └── processed/                 # 最终处理好的数据（按数据集-缺失类型-缺失率组织）
│       ├── PRSA/                  # PRSA数据集
│       │   ├── complete/          # 完整数据（无人工缺失）
│       │   │   ├── train.csv
│       │   │   ├── val.csv
│       │   │   ├── test.csv
│       │   │   ├── scaler.pkl
│       │   │   └── metadata.json
│       │   │
│       │   ├── MBOV-High_10/      # MBOV-High 10%缺失率
│       │   │   ├── train.csv
│       │   │   ├── val.csv
│       │   │   ├── test.csv
│       │   │   ├── missing_mask.csv  # 缺失位置记录
│       │   │   └── metadata.json
│       │   │
│       │   ├── MBOV-High_20/      # MBOV-High 20%缺失率
│       │   ├── MBOV-High_30/      # MBOV-High 30%缺失率
│       │   ├── MBOV-Low_20/       # MBOV-Low 20%缺失率
│       │   ├── MBRV_20/           # MBRV 20%缺失率
│       │   ├── Mixed_20/          # Mixed 20%缺失率
│       │   └── MCAR_20/           # MCAR 20%缺失率
│       │
│       └── other_dataset/         # 其他数据集
│           └── complete/
│
├── src/                           # 源代码
│   ├── preprocessing/             # 数据预处理模块
│   │   ├── __init__.py
│   │   └── data_preprocessing.py  # 数据清洗、特征工程
│   │
│   ├── missing_generation/        # 缺失数据生成模块
│   │   ├── __init__.py
│   │   └── missing_generator.py   # MNAR缺失生成器
│   │
│   ├── models/                    # 模型定义
│   │   ├── __init__.py
│   │   ├── vae.py                 # VAE模型
│   │   ├── twin_autoencoder.py    # Twin Autoencoder
│   │   └── baseline.py            # 基线模型
│   │
│   ├── utils/                     # 工具函数
│   │   ├── __init__.py
│   │   ├── metrics.py             # 评估指标
│   │   ├── visualization.py       # 可视化工具
│   │   └── io.py                  # 数据读写工具
│   │
│   ├── process_all_stations.py    # 批量处理脚本
│   ├── train.py                   # 模型训练脚本
│   └── evaluate.py                # 模型评估脚本
│
├── configs/                       # 配置文件
│   ├── data_config.yaml           # 数据处理配置
│   ├── model_config.yaml          # 模型配置
│   └── experiment_config.yaml     # 实验配置
│
├── models/                        # 模型文件
│   ├── saved_models/              # 训练好的模型
│   │   ├── vae_best.pth
│   │   ├── twin_ae_best.pth
│   │   └── ...
│   │
│   └── checkpoints/               # 训练检查点
│       └── experiment_001/
│           ├── epoch_10.pth
│           ├── epoch_20.pth
│           └── ...
│
├── results/                       # 结果输出
│   ├── figures/                   # 图表
│   │   ├── missing_patterns/      # 缺失模式可视化
│   │   ├── imputation_results/    # 插补结果对比
│   │   └── model_performance/     # 模型性能图表
│   │
│   ├── logs/                      # 训练日志
│   │   ├── experiment_001.log
│   │   └── ...
│   │
│   └── metrics/                   # 评估指标
│       ├── experiment_001_metrics.csv
│       └── comparison_summary.csv
│
├── notebooks/                     # Jupyter Notebooks
│   ├── 01_data_exploration.ipynb  # 数据探索
│   ├── 02_missing_generation.ipynb # 缺失生成分析
│   ├── 03_model_training.ipynb    # 模型训练
│   └── 04_results_analysis.ipynb  # 结果分析
│
├── docs/                          # 文档
│   ├── references/                # 参考文献
│   │   ├── 2、可识别的生成模型用于缺失不随机数据插补.md
│   │   └── ... (其他参考文献)
│   │
│   ├── README.md                  # 项目说明
│   ├── CONVERSION_SUMMARY.md      # 转换说明
│   └── mnar_generation_and_preprocessing_plan.md  # MNAR生成计划
│
├── .gitignore                     # Git忽略文件
├── requirements.txt               # Python依赖
├── README.md                      # 主README
└── PROJECT_STRUCTURE.md           # 本文件

```

## 📝 目录说明

### 1. `data/` - 数据目录
- **`raw/`**: 存放原始数据，**不应修改**。保持数据的可追溯性。
  - 按数据集名称组织子目录
  
- **`interim/`**: 存放中间处理步骤的数据，如清洗后、特征编码后的数据。
  - 按数据集名称组织子目录
  
- **`processed/`**: 存放最终处理好的、可直接用于模型训练的数据。
  - **第一层**: 按数据集名称组织（如`PRSA/`, `other_dataset/`）
  - **第二层**: 按缺失配置组织
    - `complete/`: 完整数据（无人工缺失）
    - `{MissingType}_{Rate}/`: 特定缺失配置（如`MBOV-High_20/`表示MBOV-High类型20%缺失率）
  - **文件内容**:
    - `train.csv`, `val.csv`, `test.csv`: 数据文件
    - `scaler.pkl`: 标准化器（仅complete中有，其他引用）
    - `missing_mask.csv`: 缺失位置记录（仅缺失数据中有）
    - `metadata.json`: 数据集元信息

### 2. `src/` - 源代码目录
- **`preprocessing/`**: 数据预处理相关代码
  - 数据清洗
  - 缺失值填充
  - 特征工程
  - 数据标准化

- **`missing_generation/`**: 缺失数据生成
  - MBOV-High/Low（基于自身值）
  - MBRV（基于相关变量）
  - Mixed（混合机制）
  - MCAR（完全随机）

- **`models/`**: 模型定义
  - VAE（变分自编码器）
  - Twin Autoencoder（孪生自编码器）
  - 其他基线模型

- **`utils/`**: 工具函数
  - 评估指标计算
  - 数据可视化
  - IO操作

### 3. `configs/` - 配置文件目录
存放所有实验配置，方便复现和管理：
- 数据处理参数
- 模型超参数
- 实验设置

### 4. `models/` - 模型文件目录
- **`saved_models/`**: 保存训练完成的最佳模型
- **`checkpoints/`**: 保存训练过程中的检查点，用于恢复训练

### 5. `results/` - 结果目录
- **`figures/`**: 所有图表和可视化结果
- **`logs/`**: 训练和实验日志
- **`metrics/`**: 评估指标和性能统计

### 6. `notebooks/` - Notebook目录
用于交互式数据探索、分析和可视化

### 7. `docs/` - 文档目录
项目文档、参考文献、设计方案等

## 🔄 数据流程

```
原始数据 (data/raw/)
    ↓
数据清洗 (src/preprocessing/)
    ↓
中间数据 (data/interim/)
    ↓
特征工程 + 划分数据集
    ↓
完整数据 (data/processed/*/complete/)
    ↓
生成MNAR缺失 (src/missing_generation/)
    ↓
含缺失数据 (data/processed/*/mnar/)
    ↓
模型训练 (src/models/)
    ↓
保存模型 (models/saved_models/)
    ↓
评估与可视化
    ↓
结果输出 (results/)
```

## 💡 使用建议

1. **原始数据保护**: `data/raw/` 中的数据应该是只读的，所有处理都基于副本进行。

2. **版本控制**: 
   - 源代码和配置文件应纳入Git管理
   - 数据文件和模型文件通过`.gitignore`排除（太大）
   - 可以使用DVC（Data Version Control）管理数据版本

3. **实验管理**: 
   - 每个实验使用独立的配置文件
   - 在`results/`中为每个实验创建子目录
   - 保存完整的实验参数和结果

4. **可复现性**:
   - 所有随机种子都应在配置文件中指定
   - 记录完整的环境依赖（requirements.txt）
   - 保存数据处理的scaler等对象

## 🚀 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 处理数据
python src/process_all_stations.py --config configs/data_config.yaml

# 3. 训练模型
python src/train.py --config configs/model_config.yaml

# 4. 评估模型
python src/evaluate.py --model-path models/saved_models/vae_best.pth
```

## 📊 数据组织规范

### 目录命名规范

```
data/processed/{DatasetName}/{MissingType}_{MissingRate}/

例如：
- data/processed/PRSA/complete/           # PRSA完整数据
- data/processed/PRSA/MBOV-High_20/       # PRSA + MBOV-High + 20%缺失
- data/processed/PRSA/MBOV-Low_30/        # PRSA + MBOV-Low + 30%缺失
- data/processed/PRSA/MBRV_20/            # PRSA + MBRV + 20%缺失
```

### 文件命名规范

每个配置目录下包含：
```
train.csv      # 训练集
val.csv        # 验证集
test.csv       # 测试集
scaler.pkl     # 标准化器（仅complete/目录）
missing_mask.csv  # 缺失掩码（记录哪些位置是人工设置的缺失）
metadata.json  # 元信息（数据集描述、缺失参数等）
```

### 元数据格式 (metadata.json)

```json
{
  "dataset_name": "PRSA",
  "missing_type": "MBOV-High",
  "missing_rate": 0.2,
  "target_columns": ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3"],
  "split_ratios": {
    "train": 0.7,
    "val": 0.15,
    "test": 0.15
  },
  "preprocessing": {
    "normalization": "standard",
    "include_wind_direction": false
  },
  "created_at": "2025-10-08T12:34:56",
  "n_samples": {
    "train": 24000,
    "val": 5142,
    "test": 5142
  },
  "n_features": 11,
  "seed": 42
}
```

