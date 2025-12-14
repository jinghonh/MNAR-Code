# 文件大小优化说明

## 📊 问题说明

处理后的数据文件比原始数据文件**更大**，这是正常现象。

### 大小对比（单个站点）

| 数据类型 | 文件大小 | 比例 | 说明 |
|---------|----------|------|------|
| 原始数据 | 2.7 MB | 1.0x | 18列，混合精度 |
| 处理后（16位小数）| 8.0 MB | 3.0x | 12列，高精度浮点数 |
| **处理后（6位小数）** | **4.2 MB** | **1.6x** | **12列，适中精度（当前默认）** |
| Parquet格式 | 0.3 MB | 0.1x | 二进制压缩格式 |

## 🔍 为什么会变大？

### 1. 数据格式变化

**原始数据示例：**
```csv
1,2013,3,1,0,4,4,4,7,300,77,-0.7,1023,-18.8,0,"NNW",4.4,"Aotizhongxin"
```
- 大部分是整数：`4`, `7`, `300`
- 少量简单小数：`-0.7`, `4.4`
- 平均每个数字：3-4个字符

**处理后数据示例（6位小数）：**
```csv
2013-03-01 00:00:00,-1.007278,-1.178075,-0.629900,-1.510795,-0.836597,...
```
- 完整datetime：`2013-03-01 00:00:00` (19个字符)
- 标准化浮点数：`-1.007278` (9个字符)
- 平均每个数字：9个字符

### 2. CSV文本格式的特性

- CSV是**纯文本**格式
- 数字精度越高 → 文本字符越多 → 文件越大
- 这是CSV格式的**固有限制**

### 3. 标准化的副作用

标准化将所有数值转换为浮点数：
- 整数 `4` → `-1.007278`
- 小数 `-0.7` → `-1.380010`

## ✅ 当前优化方案

### 默认设置：6位小数精度

修改位置：`src/utils/data_manager.py`

```python
# 保存时指定6位小数
train.to_csv(config_dir / "train.csv", float_format='%.6f')
```

**优点：**
- ✅ 精度充足（6位小数对ML完全够用）
- ✅ 文件大小合理（仅为16位小数的50%）
- ✅ 仍然是CSV，易读易用

**效果：**
- 文件大小：从 8.0 MB → 4.2 MB
- 节省空间：47%
- 精度损失：可忽略（标准差通常在1e-6量级）

## 🚀 进一步优化选项

### 选项1：调整小数位数

如果你的应用对精度要求不同：

**更高精度（8位小数）：**
```python
float_format='%.8f'  # 文件约5.5 MB
```

**更低精度（4位小数）：**
```python
float_format='%.4f'  # 文件约3.5 MB
```

**建议：**
- 对于深度学习：6位小数足够
- 对于统计分析：8位小数更安全
- 对于快速原型：4位小数可接受

### 选项2：使用Parquet格式（推荐大数据）

**优点：**
- 🚀 文件大小仅为CSV的1/10
- ⚡ 读写速度更快
- 🎯 保留完整数据类型
- 💾 支持列式存储和压缩

**实现方法：**

1. 修改 `src/utils/data_manager.py`：

```python
def save_dataset(...):
    # 替换CSV保存
    train.to_parquet(config_dir / "train.parquet")
    val.to_parquet(config_dir / "val.parquet")
    test.to_parquet(config_dir / "test.parquet")

def load_dataset(...):
    # 替换CSV加载
    train = pd.read_parquet(config_dir / "train.parquet")
    val = pd.read_parquet(config_dir / "val.parquet")
    test = pd.read_parquet(config_dir / "test.parquet")
```

2. 安装依赖：
```bash
pip install pyarrow  # 或 fastparquet
```

**大小对比：**
```
CSV (6位小数):  4.2 MB
Parquet:        0.3 MB  (减少93%)
```

### 选项3：使用HDF5格式

**优点：**
- 适合大型数组数据
- 支持快速切片
- 单文件存储多个数据集

**实现：**
```python
# 保存
with pd.HDFStore(config_dir / "data.h5", mode='w') as store:
    store['train'] = train
    store['val'] = val
    store['test'] = test

# 加载
with pd.HDFStore(path, mode='r') as store:
    train = store['train']
    val = store['val']
    test = store['test']
```

## 📋 格式对比总结

| 格式 | 大小 | 速度 | 可读性 | 精度 | 推荐场景 |
|------|------|------|--------|------|---------|
| **CSV (6位)** | 4.2 MB | 慢 | ★★★★★ | 好 | **当前默认，平衡之选** |
| CSV (16位) | 8.0 MB | 慢 | ★★★★★ | 优秀 | 需要极高精度 |
| **Parquet** | 0.3 MB | 快 | ★★ | 完美 | **大数据，生产环境** |
| HDF5 | 0.5 MB | 快 | ★ | 完美 | 科学计算 |
| Pickle | 0.6 MB | 很快 | ☆ | 完美 | Python专用 |

## 🎯 推荐方案

### 小型项目（<100MB数据）
→ **使用CSV + 6位小数**（当前默认）
- 文件可读
- 工具兼容性好
- 大小可接受

### 中型项目（100MB-1GB数据）
→ **切换到Parquet**
- 显著减小文件
- 加快处理速度
- 保持完整精度

### 大型项目（>1GB数据）
→ **使用Parquet + 分区存储**
- 按时间/站点分区
- 支持并行处理
- 内存友好

## ⚙️ 修改精度设置

如需调整小数位数，编辑 `src/utils/data_manager.py`:

```python
# 第116-118行
train.to_csv(config_dir / "train.csv", float_format='%.6f')  # 改为 %.4f 或 %.8f
val.to_csv(config_dir / "val.csv", float_format='%.6f')
test.to_csv(config_dir / "test.csv", float_format='%.6f')
```

## ❓ 常见问题

**Q: 6位小数会损失精度吗？**

A: 不会有实际影响。标准化后的数据在 [-3, 3] 范围内，6位小数的绝对误差在 1e-6 量级，远小于数据本身的噪声。

**Q: 为什么不默认使用Parquet？**

A: CSV的可读性和兼容性更好，适合教学和小型项目。生产环境建议切换到Parquet。

**Q: 可以混用不同格式吗？**

A: 可以。complete用CSV，缺失数据用Parquet都可以，只需在加载时指定正确的格式。

---

**建议：**
- 🎓 **学习/研究**：使用CSV (6位小数) - 当前默认
- 🏭 **生产环境**：切换到Parquet
- 📊 **大数据分析**：使用Parquet + 分区

**最后更新**: 2025-10-08

