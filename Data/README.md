# 处理后的时序数据说明

本文件夹包含经过预处理和MNAR缺失生成的PRSA空气质量数据集，可直接用于时序插补模型训练。

## 数据来源

- **原始数据**: PRSA_Data_20130301-20170228（北京市12个监测站的小时级空气质量数据）
- **时间范围**: 2013年3月1日 - 2017年2月28日
- **时间粒度**: 小时级
- **监测站点**: 12个（Aotizhongxin, Changping, Dingling, Dongsi, Guanyuan, Gucheng, Huairou, Nongzhanguan, Shunyi, Tiantan, Wanliu, Wanshouxigong）

## 预处理流程

1. **时间戳处理**: 将年月日小时合并为datetime索引
2. **缺失值填充**: 使用线性插值处理原始数据中的MAR/MCAR缺失
3. **特征编码**: 对风向(wd)进行One-Hot编码
4. **MNAR缺失生成**: 在空气质量指标(PM2.5, PM10, SO2, NO2, CO, O3)上生成20%的基于高值的MNAR缺失
5. **数据集划分**: 按时间顺序划分为训练集(70%)、验证集(15%)、测试集(15%)
6. **标准化**: 使用StandardScaler对数值特征进行标准化（仅在训练集上fit）

## 文件结构

```
processed_data/
├── [站点名称]/                    # 单个站点数据
│   ├── train_complete.csv         # 完整训练数据（无缺失，已标准化）
│   ├── val_complete.csv           # 完整验证数据（无缺失，已标准化）
│   ├── test_complete.csv          # 完整测试数据（无缺失，已标准化）
│   ├── train_mnar.csv             # MNAR训练数据（含20%缺失，已标准化）
│   ├── val_mnar.csv               # MNAR验证数据（含20%缺失，已标准化）
│   ├── test_mnar.csv              # MNAR测试数据（含20%缺失，已标准化）
│   ├── scaler.pkl                 # StandardScaler对象（用于反标准化）
│   └── mnar_thresholds.pkl        # MNAR缺失生成阈值
│
└── all_stations/                  # 所有站点合并数据
    ├── train_complete.csv         # 所有站点的完整训练数据
    ├── val_complete.csv
    ├── test_complete.csv
    ├── train_mnar.csv             # 所有站点的MNAR训练数据
    ├── val_mnar.csv
    └── test_mnar.csv
```

## 数据特征

### 空气质量指标（有MNAR缺失）
- `PM2.5`: 细颗粒物浓度 (μg/m³)
- `PM10`: 可吸入颗粒物浓度 (μg/m³)
- `SO2`: 二氧化硫浓度 (μg/m³)
- `NO2`: 二氧化氮浓度 (μg/m³)
- `CO`: 一氧化碳浓度 (μg/m³)
- `O3`: 臭氧浓度 (μg/m³)

### 气象特征（无缺失）
- `TEMP`: 温度 (°C)
- `PRES`: 气压 (hPa)
- `DEWP`: 露点温度 (°C)
- `RAIN`: 降雨量 (mm)
- `WSPM`: 风速 (m/s)
- `wd_*`: 风向（One-Hot编码，16个方向）

### 辅助特征（仅在合并数据中）
- `station`: 站点名称

## 使用示例

### 1. 加载单个站点数据

```python
import pandas as pd
import pickle

# 加载Aotizhongxin站点的数据
station = 'Aotizhongxin'
data_dir = 'processed_data/Aotizhongxin'

# 加载训练数据
train_complete = pd.read_csv(f'{data_dir}/train_complete.csv', index_col=0, parse_dates=True)
train_mnar = pd.read_csv(f'{data_dir}/train_mnar.csv', index_col=0, parse_dates=True)

# 加载scaler用于反标准化
with open(f'{data_dir}/scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

print(f"训练集形状: {train_mnar.shape}")
print(f"缺失率: {train_mnar.isnull().mean().mean():.2%}")
```

### 2. 加载所有站点合并数据

```python
# 加载所有站点的训练数据
train_all = pd.read_csv('processed_data/all_stations/train_mnar.csv', 
                        index_col=0, parse_dates=True)

# 按站点分组
for station in train_all['station'].unique():
    station_data = train_all[train_all['station'] == station]
    print(f"{station}: {len(station_data)} 样本")
```

### 3. 反标准化预测结果

```python
import numpy as np

# 假设你的模型预测了PM2.5的值
predicted_pm25_scaled = model.predict(X_test)  # 标准化的预测值

# 反标准化
# 注意：需要构造完整的特征矩阵，因为scaler是在所有特征上fit的
feature_cols = [col for col in train_complete.columns if not col.startswith('wd_')]
temp_df = test_complete[feature_cols].copy()
temp_df['PM2.5'] = predicted_pm25_scaled

# 反标准化
temp_df_original = scaler.inverse_transform(temp_df)
predicted_pm25_original = temp_df_original[:, feature_cols.index('PM2.5')]
```

## 数据统计

| 数据集 | 样本数（单站点） | 样本数（全部） | 特征数 |
|--------|------------------|----------------|--------|
| 训练集 | ~24,544         | ~294,528       | 27     |
| 验证集 | ~5,259          | ~63,108        | 27     |
| 测试集 | ~5,261          | ~63,132        | 27     |

**注**: 具体样本数可能因原始数据的有效记录数略有差异

## MNAR缺失机制

**方案**: 基于自身值的缺失(MBOV - Missingness Based on Own Values)

**实现逻辑**:
1. 对每个空气质量指标，计算其数值分布
2. 识别高值候选池（数值最高的40%数据点）
3. 从候选池中随机抽取50%，使总缺失率达到20%
4. 将选中的数据点设为NaN

**物理意义**: 模拟极端污染事件下传感器测量不稳定或超出量程的情况

## 适用场景

1. **时序插补模型训练**: 使用`*_mnar.csv`作为输入，`*_complete.csv`作为ground truth
2. **模型对比实验**: 所有站点使用相同的预处理和MNAR生成方案，确保公平对比
3. **跨站点泛化测试**: 在一个站点上训练，在其他站点上测试
4. **多任务学习**: 使用合并数据进行多站点联合训练

## 注意事项

⚠️ **重要提示**:

1. 所有数据已经过**标准化处理**，直接用于模型训练即可
2. 评估指标（如MSE、MAE）计算前需**反标准化**
3. `complete`数据是经过线性插值处理的"完整"数据，不是真实的原始数据
4. One-Hot编码的风向特征（`wd_*`）**未**被标准化
5. 数据集划分是**按时间顺序**的，不能随机打乱

## 更新日志

- **2025-10-08**: 初始版本，包含12个站点的预处理数据

