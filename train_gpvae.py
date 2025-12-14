"""
GP-VAE模型在MNAR数据集上的训练脚本

该脚本旨在提供一个简洁、清晰的端到端示例，用于：
1. 加载一个指定的、包含MNAR缺失的数据集。
2. 配置并训练pypots库中的GP-VAE模型。
3. 在测试集上进行插补评估。
4. 保存训练好的模型、结果和评估指标。
"""

import sys
import os

script_dir = os.path.dirname(os.path.abspath(__file__))
# 构建 'models' 文件夹的绝对路径
models_dir = os.path.join(script_dir, 'models')

# 检查 'models' 目录是否已经在 Python 的搜索路径中
# 如果不在，则将其添加到搜索路径的最前面，使其具有最高优先级
if models_dir not in sys.path:
    sys.path.insert(0, models_dir)

import numpy as np
import pandas as pd
from pathlib import Path
import torch
import os
from typing import Optional

# 导入项目中的数据管理工具
from src.utils.data_manager import DataManager
# 导入pypots中的GP-VAE模型
from models.pypots.imputation import GPVAE
# 导入pypots中的评估指标计算工具
from models.pypots.utils.metrics import calc_mae, calc_mse, calc_mre
from models.pypots.optim.adam import Adam

# 1. --- 参数配置 ---
# ######################################################################################################
# 数据集配置
DATASET_NAME = "PRSA"
MISSING_TYPE = "MBOV-High"  # 根据您的数据集文件夹名称进行修改
MISSING_RATE = 0.2  # 对应文件夹中的 _10

# 模型与训练配置
DEVICE = "cuda:0"
EPOCHS = 300  # 训练轮数
PATIENCE = 30  # 早停耐心轮数
BATCH_SIZE = 1024
# NUM_WORKERS = min(4, os.cpu_count() or 1)
NUM_WORKERS = 0
PIN_MEMORY = "cuda" in DEVICE
# 时间窗口配置（启用滑动时间步）
WINDOW_SIZE = 24  # 每个样本包含的时间步长，例如24小时
# 步长设为WINDOW_SIZE表示无重叠，设为1可最大化覆盖但会显著增加样本量
WINDOW_STRIDE = WINDOW_SIZE // 4

# 结果保存路径
RESULT_SAVE_DIR = Path(f"results/gpvae/{DATASET_NAME}/{MISSING_TYPE}_{int(MISSING_RATE * 100)}")
RESULT_SAVE_DIR.mkdir(parents=True, exist_ok=True)
# ######################################################################################################


# 2. --- 数据加载与准备 ---
print("数据加载中······")
data_manager = DataManager(base_dir="Data/processed")

# 加载含有MNAR缺失的数据集
train_mnar, val_mnar, test_mnar, _, metadata = data_manager.load_dataset(
    dataset_name=DATASET_NAME,
    missing_type=MISSING_TYPE,
    missing_rate=MISSING_RATE
)
n_features = metadata['n_features']
print(f"MNAR数据集加载完成: {train_mnar.shape}, {val_mnar.shape}, {test_mnar.shape}")
print(f"数据包含 {n_features} 个特征。")

# 加载对应的完整数据集（用于评估）
train_comp, val_comp, test_comp, scaler, _ = data_manager.load_dataset(
    dataset_name=DATASET_NAME,
    missing_type="complete",
    missing_rate=0.0
)
print(f"完整数据集加载完成: {train_comp.shape}, {val_comp.shape}, {test_comp.shape}")

if scaler is None:
    print("警告：加载 complete 数据时未找到 scaler，假设数据已标准化。")
else:
    print("  ✓ 已加载 complete scaler；数据应已在保存环节标准化。")


def _filter_by_source(dataframe: pd.DataFrame, source: Optional[str]) -> pd.DataFrame:
    if source is None:
        return dataframe
    mask = dataframe.index.get_level_values('source') == source
    return dataframe[mask]


def _load_missing_mask(mask_path: Path, fallback_source: str) -> pd.DataFrame:
    try:
        mask = pd.read_csv(mask_path, index_col=[0, 1], parse_dates=[1])
        mask.index.set_names(['source', 'datetime'], inplace=True)
    except (ValueError, IndexError):
        mask = pd.read_csv(mask_path, index_col=0, parse_dates=True)
        mask.index.name = 'datetime'
        mask = mask.reset_index()
        if 'datetime' not in mask.columns:
            mask.rename(columns={'index': 'datetime'}, inplace=True)
        if 'source' not in mask.columns:
            mask['source'] = fallback_source
        mask['datetime'] = pd.to_datetime(mask['datetime'])
        mask.set_index(['source', 'datetime'], inplace=True)
    mask.sort_index(inplace=True)
    return mask


# --------------------------------------------------------------------------------------
# 数据对齐与筛选核心逻辑 (v3 - 可选按站点)
# --------------------------------------------------------------------------------------
# 1. 定义要使用的站点（None 表示使用所有站点）
SITE_TO_USE: Optional[str] = None
if SITE_TO_USE:
    print(f"筛选站点 '{SITE_TO_USE}' 的数据进行训练和评估...")
else:
    print(f"使用全部站点的数据进行训练和评估...")

# 2. 从'complete'数据集中筛选出目标站点的子集，确保索引唯一
train_comp_site = _filter_by_source(train_comp, SITE_TO_USE)
val_comp_site = _filter_by_source(val_comp, SITE_TO_USE)
test_comp_site = _filter_by_source(test_comp, SITE_TO_USE)

if SITE_TO_USE and train_comp_site.empty:
    raise ValueError(f"站点 '{SITE_TO_USE}' 在完整数据集中未找到记录。")

# 3. 在交集索引上与 'mnar' 数据集对齐
train_indices = train_comp_site.index.intersection(train_mnar.index)
val_indices = val_comp_site.index.intersection(val_mnar.index)
test_indices = test_comp_site.index.intersection(test_mnar.index)

print(f"训练集行数变化: 从 {len(train_comp_site)} (站点数据) 到 {len(train_indices)} (最终对齐)")
print(f"验证集行数变化: 从 {len(val_comp_site)} (站点数据) 到 {len(val_indices)} (最终对齐)")
print(f"测试集行数变化: 从 {len(test_comp_site)} (站点数据) 到 {len(test_indices)} (最终对齐)")

# 4. 使用最终的交集索引来安全地筛选所有数据集
train_mnar = train_mnar.loc[train_indices]
val_mnar = val_mnar.loc[val_indices]
test_mnar = test_mnar.loc[test_indices]

train_comp = train_comp_site.loc[train_indices]
val_comp = val_comp_site.loc[val_indices]
test_comp = test_comp_site.loc[test_indices]
# 确保每个分区的 complete 与 MNAR 索引完全一致，否则验证集的 loss 将不可靠
for label, comp_df, mnar_df in (
        ("训练", train_comp, train_mnar),
        ("验证", val_comp, val_mnar),
        ("测试", test_comp, test_mnar),
):
    if not comp_df.index.equals(mnar_df.index):
        raise RuntimeError(f"{label}集的 complete 与 MNAR 索引不一致，无法保证模型评估的 ground truth 正确。")
# --------------------------------------------------------------------------------------


# 加载缺失掩码（用于精确计算人工缺失部分的误差）
config_dir = data_manager.get_config_dir(DATASET_NAME, MISSING_TYPE, MISSING_RATE)
missing_mask_path = config_dir / "missing_mask.csv"
if missing_mask_path.exists():
    missing_mask = _load_missing_mask(
        missing_mask_path, fallback_source=SITE_TO_USE or "all_sites"
    )
    missing_mask = missing_mask.reindex(test_comp.index).fillna(False)
    print("缺失掩码加载完成。")
else:
    missing_mask = test_mnar.isna()
    print("警告：未找到missing_mask.csv，将使用测试集中的所有NaN值进行评估。")

feature_columns = train_mnar.columns.tolist()


def build_sliding_windows(
        mnar_df: pd.DataFrame,
        comp_df: pd.DataFrame,
        feature_cols,
        window_size: int,
        stride: int,
        mask_df: Optional[pd.DataFrame] = None
):
    """按站点分组构造滑动窗口，避免跨站点拼接。"""
    X_list, X_ori_list, mask_list = [], [], []
    for site, mnar_site in mnar_df.groupby(level="source"):
        # 按时间排序，保持窗口顺序
        mnar_site = mnar_site.sort_index(level="datetime")
        comp_site = comp_df.loc[mnar_site.index].sort_index(level="datetime")
        mask_site = None
        if mask_df is not None:
            mask_site = mask_df.loc[mnar_site.index].sort_index(level="datetime")

        values_mnar = mnar_site[feature_cols].values
        values_comp = comp_site[feature_cols].values
        values_mask = mask_site[feature_cols].values if mask_site is not None else None

        total = len(mnar_site)
        for start in range(0, total - window_size + 1, stride):
            end = start + window_size
            X_list.append(values_mnar[start:end])
            X_ori_list.append(values_comp[start:end])
            if values_mask is not None:
                mask_list.append(values_mask[start:end])

    if not X_list:
        raise ValueError(f"窗口长度 {window_size} 过大，未生成样本，请调小窗口或检查数据长度。")

    X_arr = np.stack(X_list, axis=0)
    X_ori_arr = np.stack(X_ori_list, axis=0)
    mask_arr = np.stack(mask_list, axis=0) if mask_list else None
    return X_arr, X_ori_arr, mask_arr


# 将数据转换为pypots所需的格式：一个包含numpy数组的字典
# pypots要求输入为 (n_samples, n_steps, n_features) 的三维数组
train_X, train_X_ori, _ = build_sliding_windows(
    train_mnar, train_comp, feature_columns, WINDOW_SIZE, WINDOW_STRIDE
)
val_X, val_X_ori, _ = build_sliding_windows(
    val_mnar, val_comp, feature_columns, WINDOW_SIZE, WINDOW_STRIDE
)
test_X, test_X_ori, test_eval_mask = build_sliding_windows(
    test_mnar, test_comp, feature_columns, WINDOW_SIZE, WINDOW_STRIDE, mask_df=missing_mask
)

train_set_pypots = {"X": train_X, "X_ori": train_X_ori}
val_set_pypots = {"X": val_X, "X_ori": val_X_ori}
test_set_pypots = {"X": test_X}

print(f"数据已转换为pypots格式（窗口={WINDOW_SIZE}, 步长={WINDOW_STRIDE}）。")
print("-" * 80)

# 3. --- 模型初始化 ---
print("开始初始化GP-VAE模型...")
gpvae = GPVAE(
    n_steps=WINDOW_SIZE,
    n_features=n_features,
    latent_size=n_features * 3,  # 潜变量维度，可以调整
    encoder_sizes=(64, 128),  # 编码器网络结构
    decoder_sizes=(128, 64),  # 解码器网络结构
    batch_size=BATCH_SIZE,
    epochs=EPOCHS,
    patience=PATIENCE,
    device=DEVICE,
    num_workers=NUM_WORKERS,
    pin_memory=PIN_MEMORY,
    optimizer=Adam(lr=5e-4),
)
print("模型初始化完成。")
print("-" * 80)

# 4. --- 模型训练 ---
print("开始模型训练...")
gpvae.fit(train_set=train_set_pypots, val_set=val_set_pypots)
print("模型训练完成。")
print("-" * 80)

# 5. --- 模型评估与结果保存 ---
print("开始在测试集上进行评估...")
# 执行插补，imputation的形状是 (n_samples, n_steps, n_features)
imputation_result = gpvae.impute(test_set_pypots)

# 结果是numpy数组，我们需要将其转换回DataFrame以便分析
# 兼容模型返回的维度：(n_samples, n_sampling_times, n_steps, n_features) 或 (n_samples, n_steps, n_features)
if imputation_result.ndim == 4:
    # 取第一个采样
    imputation_result = imputation_result[:, 0, ...]
n_windows, n_steps_out, _ = imputation_result.shape
imputation_df = pd.DataFrame(
    imputation_result.reshape(n_windows * n_steps_out, -1),
    index=pd.MultiIndex.from_product(
        [range(n_windows), range(n_steps_out)], names=["window", "step"]
    ),
    columns=feature_columns,
)

# 获取真实值和掩码的numpy数组（与滑动窗口对齐）
ground_truth = test_X_ori
eval_mask = test_eval_mask

# 计算评估指标（mask==1的位置会被纳入评估）
mae = calc_mae(imputation_result, ground_truth, eval_mask)
mse = calc_mse(imputation_result, ground_truth, eval_mask)
mre = calc_mre(imputation_result, ground_truth, eval_mask)

print(f"评估完成:")
print(f"  MAE: {mae:.4f}")
print(f"  MSE: {mse:.4f}")
print(f"  MRE: {mre:.4f}")
print("-" * 80)

# 保存结果
print("开始保存结果...")
# 1. 保存模型
model_save_path = RESULT_SAVE_DIR / "gpvae_model.pypots"
gpvae.save(model_save_path, overwrite=True)
print(f"  ✓ 模型已保存到: {model_save_path}")

# 2. 保存插补后的数据
imputation_save_path = RESULT_SAVE_DIR / "imputation.csv"
imputation_df.to_csv(imputation_save_path)
print(f"  ✓ 插补数据已保存到: {imputation_save_path}")

# 2.1 保存真实的填充值（全部为 complete 数据）
true_imputation_save_path = RESULT_SAVE_DIR / "imputation_true.csv"
true_imputation_df = pd.DataFrame(
    ground_truth.reshape(n_windows * n_steps_out, -1),
    index=imputation_df.index,
    columns=feature_columns,
)
true_imputation_df.to_csv(true_imputation_save_path)
print(f"  ✓ 真实值 imputation 文件已保存到: {true_imputation_save_path}")

# 3. 保存评估指标
metrics = {
    "MAE": mae,
    "MSE": mse,
    "MRE": mre
}
metrics_save_path = RESULT_SAVE_DIR / "metrics.json"
import json

with open(metrics_save_path, 'w') as f:
    json.dump(metrics, f, indent=4)
print(f"  ✓ 评估指标已保存到: {metrics_save_path}")

print("-" * 80)
print("所有任务完成！")
