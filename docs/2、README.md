# PRSA空气质量数据处理工具

这是一套模块化的Python工具，用于处理PRSA空气质量数据集，包括数据预处理和多种MNAR缺失数据生成机制。

## 📁 项目结构

```
MNAR-v1/
├── data_preprocessing.py      # 数据预处理模块
├── missing_generator.py       # 缺失数据生成模块
├── process_all_stations.py   # 批量处理脚本
├── example_usage.py           # 使用示例
├── data_processing.ipynb      # Jupyter Notebook版本（原始）
└── PRSA_Data_20130301-20170228/  # 原始数据目录
    ├── PRSA_Data_Aotizhongxin_20130301-20170228.csv
    ├── PRSA_Data_Changping_20130301-20170228.csv
    └── ...
```

## 🚀 快速开始

### 1. 基本用法 - 处理所有站点

使用默认配置（MBOV-High，20%缺失率）处理所有12个站点：

```bash
cd MNAR-v1
python process_all_stations.py
```

这将：
- 预处理所有12个站点的数据
- 生成20%的基于高值的MNAR缺失
- 划分训练/验证/测试集（70%/15%/15%）
- 标准化数据
- 保存到 `../Data/processed_data/`

### 2. 自定义参数

```bash
python process_all_stations.py \
    --missing-type MBOV-Low \
    --missing-rate 0.3 \
    --train-ratio 0.6 \
    --val-ratio 0.2 \
    --test-ratio 0.2 \
    --seed 123
```

### 3. 只处理特定站点

```bash
python process_all_stations.py \
    --stations Aotizhongxin Dongsi Tiantan
```

### 4. 查看所有可用参数

```bash
python process_all_stations.py --help
```

## 📚 模块说明

### 1. `data_preprocessing.py` - 数据预处理

提供数据预处理的所有功能：

```python
from data_preprocessing import DataPreprocessor, split_data, standardize_data

# 创建预处理器
preprocessor = DataPreprocessor(verbose=True)

# 预处理数据
df = preprocessor.preprocess('path/to/data.csv')

# 划分数据集
train, val, test = split_data(df, 0.7, 0.15, 0.15)

# 标准化
train_s, val_s, test_s, scaler = standardize_data(train, val, test)
```

**主要功能:**
- ✅ 时间戳处理和索引设置
- ✅ 原始缺失值填充（线性插值）
- ✅ 风向One-Hot编码
- ✅ 数据集划分（按时间顺序）
- ✅ 标准化（只在训练集上fit）

### 2. `missing_generator.py` - 缺失数据生成

支持多种MNAR缺失机制的生成器类：

```python
from missing_generator import MissingGenerator

# 创建生成器
generator = MissingGenerator(
    missing_type='MBOV-High',  # 缺失类型
    missing_rate=0.2,          # 缺失率
    target_columns=['PM2.5', 'PM10', 'SO2'],  # 目标列
    seed=42,                   # 随机种子
    verbose=True
)

# 生成缺失数据
df_with_missing, metadata = generator.generate(df_complete)
```

**支持的缺失类型:**

#### 1. MBOV-High (基于自身高值的缺失)
```python
gen = MissingGenerator(missing_type='MBOV-High', missing_rate=0.2)
df_mnar, metadata = gen.generate(df)
```
- **机制**: 数值越高，越容易缺失
- **应用场景**: 模拟传感器在极端高值时失效

#### 2. MBOV-Low (基于自身低值的缺失)
```python
gen = MissingGenerator(missing_type='MBOV-Low', missing_rate=0.2)
df_mnar, metadata = gen.generate(df)
```
- **机制**: 数值越低，越容易缺失
- **应用场景**: 模拟传感器在低值时精度下降

#### 3. MBRV (基于相关变量的缺失)
```python
gen = MissingGenerator(missing_type='MBRV', missing_rate=0.2)
df_mnar, metadata = gen.generate(
    df,
    driver_column='PM2.5',      # 驱动变量
    driver_quantile=0.75,       # 阈值分位数
    conditional_prob=0.5        # 条件缺失概率
)
```
- **机制**: 当驱动变量（如PM2.5）超过阈值时，其他变量更容易缺失
- **应用场景**: 模拟极端污染事件导致多传感器异常

#### 4. Mixed (混合缺失机制)
```python
custom_config = {
    'PM2.5': {'type': 'MBOV-High', 'rate': 0.25},
    'SO2': {'type': 'MBOV-Low', 'rate': 0.15},
    'NO2': {'type': 'MCAR', 'rate': 0.10},
}

gen = MissingGenerator(missing_type='Mixed', missing_rate=0.2)
df_mnar, metadata = gen.generate(df, config=custom_config)
```
- **机制**: 不同变量使用不同的缺失策略
- **应用场景**: 模拟复杂的真实场景

#### 5. MCAR (完全随机缺失)
```python
gen = MissingGenerator(missing_type='MCAR', missing_rate=0.1)
df_mnar, metadata = gen.generate(df)
```
- **机制**: 完全随机缺失
- **应用场景**: 对比实验的基准

### 3. `process_all_stations.py` - 批量处理脚本

主处理脚本，整合预处理和缺失生成：

**命令行参数:**
- `--data-dir`: 原始数据目录（默认: `PRSA_Data_20130301-20170228`）
- `--output-dir`: 输出目录（默认: `../Data/processed_data`）
- `--missing-type`: 缺失类型（默认: `MBOV-High`）
- `--missing-rate`: 缺失率（默认: `0.2`）
- `--train-ratio`: 训练集比例（默认: `0.7`）
- `--val-ratio`: 验证集比例（默认: `0.15`）
- `--test-ratio`: 测试集比例（默认: `0.15`）
- `--stations`: 要处理的站点列表
- `--seed`: 随机种子（默认: `42`）
- `--no-merge`: 不合并所有站点数据

## 💡 使用示例

运行示例脚本查看各种用法：

```bash
python example_usage.py
```

示例包括：
1. 基本的数据预处理
2. 生成不同类型的缺失数据
3. 数据集划分和标准化
4. 自定义混合缺失配置
5. 保存和加载数据

## 📊 输出数据结构

处理后的数据保存在 `../Data/processed_data/`:

```
processed_data/
├── Aotizhongxin/
│   ├── train_complete.csv      # 完整训练数据（无缺失，已标准化）
│   ├── val_complete.csv        # 完整验证数据
│   ├── test_complete.csv       # 完整测试数据
│   ├── train_mnar.csv          # MNAR训练数据（含缺失，已标准化）
│   ├── val_mnar.csv            # MNAR验证数据
│   ├── test_mnar.csv           # MNAR测试数据
│   ├── scaler.pkl              # StandardScaler对象
│   └── missing_metadata.pkl    # 缺失生成元数据
│
├── Changping/
│   └── (相同结构)
│
├── ... (其他10个站点)
│
└── all_stations/               # 所有站点合并数据
    ├── train_complete.csv      # 包含'station'列
    ├── val_complete.csv
    ├── test_complete.csv
    ├── train_mnar.csv
    ├── val_mnar.csv
    └── test_mnar.csv
```

## 🔧 高级用法

### 1. 在代码中直接使用

```python
from data_preprocessing import DataPreprocessor, split_data, standardize_data
from missing_generator import MissingGenerator

# 预处理
preprocessor = DataPreprocessor()
df = preprocessor.preprocess('data.csv')

# 生成缺失
gen = MissingGenerator(missing_type='MBOV-High', missing_rate=0.2)
df_mnar, metadata = gen.generate(df)

# 划分和标准化
train, val, test = split_data(df_mnar, 0.7, 0.15, 0.15)
train_s, val_s, test_s, scaler = standardize_data(train, val, test)
```

### 2. 添加新的缺失类型

在 `missing_generator.py` 中添加新方法：

```python
def _generate_my_custom_missing(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
    """
    自定义缺失机制
    """
    df_missing = df.copy()
    
    # 实现你的缺失生成逻辑
    # ...
    
    metadata = {
        'type': 'MyCustom',
        'description': '我的自定义缺失机制'
    }
    
    return df_missing, metadata
```

然后在 `SUPPORTED_TYPES` 和 `generate()` 方法中注册：

```python
SUPPORTED_TYPES = ['MBOV-High', 'MBOV-Low', 'MBRV', 'Mixed', 'MCAR', 'MyCustom']

def generate(self, df, **kwargs):
    # ...
    elif self.missing_type == 'MyCustom':
        df_missing, metadata = self._generate_my_custom_missing(df)
```

### 3. 加载和使用处理后的数据

```python
import pandas as pd
import pickle

# 加载数据
train = pd.read_csv('Data/processed_data/Aotizhongxin/train_mnar.csv', 
                    index_col=0, parse_dates=True)

# 加载scaler（用于反标准化）
with open('Data/processed_data/Aotizhongxin/scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

# 加载元数据
with open('Data/processed_data/Aotizhongxin/missing_metadata.pkl', 'rb') as f:
    metadata = pickle.load(f)

print(f"缺失类型: {metadata['type']}")
print(f"缺失描述: {metadata['description']}")
```

## ⚠️ 注意事项

1. **数据已标准化**: 所有保存的数据都已经过标准化，可直接用于模型训练
2. **评估需反标准化**: 计算MSE、MAE等指标前需要使用scaler反标准化
3. **时间顺序**: 数据集划分严格按时间顺序，不可打乱
4. **风向列不标准化**: One-Hot编码的风向列（`wd_*`）未被标准化
5. **随机种子**: 使用相同的seed可以保证结果可复现

## 📋 依赖

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

或使用requirements.txt:
```bash
pip install -r requirements.txt
```

## 🎯 典型工作流程

```bash
# 1. 使用默认配置处理所有站点（MBOV-High, 20%缺失）
python process_all_stations.py

# 2. 生成不同缺失率的数据用于对比实验
python process_all_stations.py --missing-rate 0.1 --output-dir ../Data/missing_10
python process_all_stations.py --missing-rate 0.3 --output-dir ../Data/missing_30

# 3. 生成不同缺失类型的数据
python process_all_stations.py --missing-type MBOV-Low --output-dir ../Data/low_missing
python process_all_stations.py --missing-type MCAR --output-dir ../Data/mcar_missing

# 4. 在Python代码中加载和使用
# (见上面的示例代码)
```

## 📖 参考文献

- Zhang, S., Guo, B., Dong, A., He, J., Xu, Z. and Chen, S.X. (2017) Cautionary Tales on Air-Quality Improvement in Beijing. Proceedings of the Royal Society A, Volume 473, Issue 2205, September 2017.

## 📝 更新日志

- **2025-10-08**: 初始版本
  - 数据预处理模块
  - 5种MNAR缺失生成机制
  - 批量处理脚本
  - 使用示例

