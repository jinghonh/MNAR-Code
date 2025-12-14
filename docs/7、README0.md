# 时间序列数据MNAR缺失处理项目

一个用于处理时间序列数据中的MNAR（Missing Not At Random，非随机缺失）问题的完整研究项目。

## 📖 项目简介

本项目基于PRSA空气质量数据集，实现了：

1. **完整的数据预处理流程**
   - 数据清洗和插补
   - 特征工程
   - 数据标准化
   - 训练/验证/测试集划分

2. **多种MNAR缺失生成机制**
   - MBOV-High：基于高值的缺失
   - MBOV-Low：基于低值的缺失
   - MBRV：基于相关变量的缺失
   - Mixed：混合缺失机制
   - MCAR：完全随机缺失（对照组）

3. **深度学习插补模型**
   - VAE（变分自编码器）
   - Twin Autoencoder（孪生自编码器）
   - 其他基线模型

## 🗂️ 项目结构

详细的项目结构说明请查看：[PROJECT_STRUCTURE.md](PROJECT_STRUCTURE.md)

```
Time Series Data/
├── data/              # 数据（raw/interim/processed）
├── src/               # 源代码
├── configs/           # 配置文件
├── models/            # 模型文件
├── results/           # 实验结果
├── notebooks/         # Jupyter Notebooks
└── docs/              # 文档
```

## 🚀 快速开始

### 1. 环境配置

```bash
# 克隆或进入项目目录
cd "Time Series Data"

# 创建虚拟环境（推荐）
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 或 venv\Scripts\activate  # Windows

# 安装依赖
pip install -r requirements.txt
```

### 2. 数据准备

原始数据应放在 `data/raw/PRSA_Data_20130301-20170228/` 目录下。

### 3. 数据预处理（新版 - 推荐）

```bash
# 使用新的层级化目录结构处理数据
# 支持同时生成多种缺失配置，避免数据覆盖

# 生成多种缺失率的数据
python src/process_all_stations_v2.py \
    --dataset-name PRSA \
    --missing-configs "MBOV-High:0.1,MBOV-High:0.2,MBOV-High:0.3"

# 生成多种缺失类型的数据
python src/process_all_stations_v2.py \
    --dataset-name PRSA \
    --missing-configs "MBOV-High:0.2,MBOV-Low:0.2,MBRV:0.2,MCAR:0.2"

# 查看生成的数据集
python src/utils/dataset_cli.py list
```

**新版数据组织结构：**
```
data/processed/
├── PRSA/
│   ├── complete/          # 完整数据
│   ├── MBOV-High_10/      # MBOV-High 10%缺失
│   ├── MBOV-High_20/      # MBOV-High 20%缺失
│   ├── MBOV-Low_20/       # MBOV-Low 20%缺失
│   └── MCAR_20/           # MCAR 20%缺失
```

详细说明请查看：[数据管理指南](docs/DATA_MANAGEMENT_GUIDE.md)

### 4. 模型训练

```bash
# 训练模型
python src/train.py --config configs/model_config.yaml

# 评估模型
python src/evaluate.py --model-path models/saved_models/vae_best.pth
```

## 📊 数据集

### PRSA空气质量数据集

- **时间范围**: 2013年3月1日 - 2017年2月28日
- **站点数量**: 12个监测站
- **时间分辨率**: 每小时
- **特征变量**:
  - 污染物: PM2.5, PM10, SO2, NO2, CO, O3
  - 气象: TEMP (温度), PRES (气压), DEWP (露点), RAIN (降雨), WSPM (风速)
  - 风向: wd (分类变量)

### 数据处理流程

1. **清洗**: 处理原始缺失值
2. **特征工程**: 时间特征提取、风向编码
3. **划分**: 按时间顺序划分数据集
4. **标准化**: StandardScaler标准化
5. **MNAR生成**: 生成特定类型的缺失

## 🧪 实验配置

### 缺失类型与参数

| 缺失类型 | 说明 | 适用场景 |
|---------|------|---------|
| MBOV-High | 高值更容易缺失 | 传感器在极端高值时失效 |
| MBOV-Low | 低值更容易缺失 | 传感器在低值时精度下降 |
| MBRV | 基于相关变量 | 极端污染导致多传感器异常 |
| Mixed | 混合多种机制 | 复杂真实场景 |
| MCAR | 完全随机 | 对照基准 |

### 缺失率设置

推荐测试的缺失率：10%, 20%, 30%, 40%

## 📈 评估指标

- **RMSE** (Root Mean Squared Error)
- **MAE** (Mean Absolute Error)
- **MAPE** (Mean Absolute Percentage Error)
- **R²** Score

## 📝 使用示例

### Python代码示例

```python
from src.preprocessing.data_preprocessing import DataPreprocessor, split_data, standardize_data
from src.missing_generation.missing_generator import MissingGenerator

# 1. 数据预处理
preprocessor = DataPreprocessor(verbose=True)
df = preprocessor.preprocess('data/raw/PRSA_Data_20130301-20170228/PRSA_Data_Aotizhongxin_20130301-20170228.csv')

# 2. 生成MNAR缺失
generator = MissingGenerator(
    missing_type='MBOV-High',
    missing_rate=0.2,
    target_columns=['PM2.5', 'PM10', 'SO2'],
    seed=42
)
df_mnar, metadata = generator.generate(df)

# 3. 划分数据集
train, val, test = split_data(df_mnar, 0.7, 0.15, 0.15)

# 4. 标准化
train_s, val_s, test_s, scaler = standardize_data(train, val, test)
```

### 使用新的数据管理API（推荐）

```python
from src.utils.data_manager import DataManager

# 创建数据管理器
manager = DataManager(base_dir="Data/processed")

# 加载特定配置的数据
train, val, test, scaler, metadata = manager.load_dataset(
    dataset_name="PRSA",
    missing_type="MBOV-High",
    missing_rate=0.2
)

# 查看数据摘要
manager.print_summary()

# 列出所有可用配置
datasets = manager.list_datasets()
```

更多示例请参考：[examples/data_processing_example.py](examples/data_processing_example.py)

## 📂 数据组织结构

### 新版层级化结构（v2）

```
Data/processed/
├── PRSA/                      # 数据集名称
│   ├── complete/              # 完整数据（无人工缺失）
│   │   ├── train.csv
│   │   ├── val.csv
│   │   ├── test.csv
│   │   ├── scaler.pkl
│   │   └── metadata.json
│   │
│   ├── MBOV-High_10/          # MBOV-High, 10%缺失率
│   ├── MBOV-High_20/          # MBOV-High, 20%缺失率
│   ├── MBOV-High_30/          # MBOV-High, 30%缺失率
│   ├── MBOV-Low_20/           # MBOV-Low, 20%缺失率
│   ├── MBRV_20/               # MBRV, 20%缺失率
│   └── MCAR_20/               # MCAR, 20%缺失率
```

**优势：**
- ✅ 不同配置互不覆盖，可同时存在
- ✅ 清晰的命名规范：`{缺失类型}_{缺失率百分比}`
- ✅ 每个配置都有完整的元数据
- ✅ 便于批量实验和对比分析

详细说明请查看：
- [数据管理指南](docs/DATA_MANAGEMENT_GUIDE.md)
- [处理后数据说明](Data/processed/README.md)

## 🛠️ 命令行工具

### 数据集管理CLI

```bash
# 列出所有数据集和配置
python src/utils/dataset_cli.py list

# 查看特定配置的详细信息
python src/utils/dataset_cli.py info PRSA \
    --missing-type MBOV-High \
    --missing-rate 0.2

# 比较不同配置
python src/utils/dataset_cli.py compare PRSA \
    complete MBOV-High:0.2 MBOV-Low:0.2

# 删除特定配置
python src/utils/dataset_cli.py delete PRSA \
    --missing-type MBOV-High \
    --missing-rate 0.3
```

## 🔬 实验工作流

### 典型实验流程

```bash
# 1. 生成多种配置的数据
python src/process_all_stations_v2.py \
    --missing-configs "MBOV-High:0.1,MBOV-High:0.2,MBOV-High:0.3"

# 2. 查看生成的数据
python src/utils/dataset_cli.py list

# 3. 运行示例代码验证
python examples/data_processing_example.py

# 4. 训练模型（针对不同配置）
python src/train.py --missing-type MBOV-High --missing-rate 0.1
python src/train.py --missing-type MBOV-High --missing-rate 0.2
python src/train.py --missing-type MBOV-High --missing-rate 0.3

# 5. 对比实验结果
python src/evaluate.py --compare-configs
```

## 📖 文档

- **[快速入门](QUICKSTART.md)** - 新手入门指南
- **[项目结构](PROJECT_STRUCTURE.md)** - 完整的项目结构说明
- **[数据管理指南](docs/DATA_MANAGEMENT_GUIDE.md)** - 数据管理详细文档
- **[文件大小优化](docs/FILE_SIZE_OPTIMIZATION.md)** - 数据存储优化策略
- **[MNAR生成方案](docs/mnar_generation_and_preprocessing_plan.md)** - 缺失生成机制说明

## 📚 参考文献

项目参考了以下研究文献，详细内容见 `docs/references/` 目录：

1. 可识别的生成模型用于缺失不随机数据插补
2. 用于缺失不随机数据的深度生成插补模型
3. 用于非随机缺失数据插补的孪生自动编码器架构
4. 使用变分自动编码器进行基因组数据插补

## 🤝 贡献

欢迎提出问题和改进建议！

## 📄 许可证

本项目仅供学术研究使用。

## 📝 更新日志

- **2025-10-08**: 
  - ✨ 重构数据管理结构，支持多配置并存
  - ✨ 添加DataManager和CLI工具
  - 📝 更新文档和示例代码
  - 🔧 优化数据存储格式

## ⚙️ 系统要求

- Python 3.8+
- NumPy, Pandas, Scikit-learn
- PyTorch (用于深度学习模型)
- 详见 `requirements.txt`

## 🙏 致谢

感谢北京市环保局提供PRSA空气质量数据集。

---

**如有问题，请查看文档或提交Issue。**

