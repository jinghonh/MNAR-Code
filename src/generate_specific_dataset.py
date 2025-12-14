"""
生成特定缺失配置的数据集

该脚本用于手动触发一个特定的缺失数据生成流程，
作为 process_all_stations.py 的一个更轻量级的替代方案。
"""

import os
import sys
from pathlib import Path

# 添加路径以导入模块
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent / "preprocessing"))
sys.path.insert(0, str(Path(__file__).parent / "missing_generation"))
sys.path.insert(0, str(Path(__file__).parent / "utils"))

from missing_generation.missing_generator import MissingGenerator
from utils.data_manager import DataManager, create_missing_mask


def generate_dataset(
        dataset_name: str = 'PRSA',
        base_dir: str = 'data/processed',
        missing_type: str = 'SC-MNAR',
        missing_rate: float = 0.2,
        missing_params: dict = None,
        target_columns: list = None,
        seed: int = 42
):
    """
    为指定配置生成并保存数据集
    """
    if missing_params is None:
        missing_params = {}
    if target_columns is None:
        target_columns = ['PM2.5', 'PM10', 'SO2', 'NO2', 'CO', 'O3']

    print(f"\n{'=' * 80}")
    print(f"开始生成数据集: {dataset_name} / {missing_type}_{int(missing_rate * 100)}")
    print(f"{'=' * 80}")

    data_manager = DataManager(base_dir=base_dir)

    # 1. 加载完整数据集
    try:
        print("\n步骤1: 加载完整数据集...")
        train_complete, val_complete, test_complete, scaler, complete_metadata = \
            data_manager.load_dataset(dataset_name, 'complete', 0.0, load_scaler=True)
        print("  ✓ 完整数据集加载成功。")
    except FileNotFoundError:
        print(f"错误: 未找到完整数据集 'data/processed/{dataset_name}/complete'。")
        print("请先运行 process_all_stations.py 生成完整数据集。")
        return

    df_complete = data_manager.reconstruct_df(train_complete, val_complete, test_complete)

    # 2. 生成缺失数据
    print("\n步骤2: 生成缺失数据...")
    generator = MissingGenerator(
        missing_type=missing_type,
        missing_rate=missing_rate,
        target_columns=target_columns,
        seed=seed,
        verbose=True
    )
    df_mnar, missing_metadata = generator.generate(
        df_complete.copy(),
        **missing_params
    )
    print("  ✓ 缺失数据生成完成。")

    # 3. 划分并标准化缺失数据
    print("\n步骤3: 划分和标准化...")
    train_mnar = df_mnar.loc[train_complete.index]
    val_mnar = df_mnar.loc[val_complete.index]
    test_mnar = df_mnar.loc[test_complete.index]

    # 使用从完整数据中得到的相同scaler进行标准化
    train_mnar_scaled, val_mnar_scaled, test_mnar_scaled, _ = \
        data_manager.standardize_with_scaler(
            scaler, train_mnar, val_mnar, test_mnar
        )
    print("  ✓ 数据划分和标准化完成。")

    # 4. 创建并保存缺失掩码
    print("\n步骤4: 创建缺失掩码...")
    mask_train = create_missing_mask(train_complete, train_mnar_scaled)
    mask_val = create_missing_mask(val_complete, val_mnar_scaled)
    mask_test = create_missing_mask(test_complete, test_mnar_scaled)
    missing_mask = data_manager.reconstruct_df(mask_train, mask_val, mask_test)
    print("  ✓ 缺失掩码创建完成。")

    # 5. 保存生成的数据集
    print("\n步骤5: 保存数据集...")

    # 准备元数据
    mnar_metadata = complete_metadata.copy()
    mnar_metadata.update({
        "description": missing_metadata.get('description', ''),
        "missing_params": missing_metadata,
        "target_columns": target_columns,
        "seed": seed,
    })

    saved_dir = data_manager.save_dataset(
        dataset_name=dataset_name,
        train=train_mnar_scaled,
        val=val_mnar_scaled,
        test=test_mnar_scaled,
        missing_type=missing_type,
        missing_rate=missing_rate,
        missing_mask=missing_mask,
        metadata=mnar_metadata
    )
    print(f"  ✓ 数据集成功保存到: {saved_dir}")
    print("\n" + "=" * 80)


if __name__ == "__main__":
    # 在这里配置你想要生成的特定数据集
    generate_dataset(
        dataset_name='PRSA',
        base_dir='data/processed',
        missing_type='SC-MNAR',
        missing_rate=0.2,
        missing_params={
            'sharpness': 10.0,
            'quantile_as_threshold': 0.75
        },
        seed=42
    )


# 添加以下代码，使得脚本可以通过exec直接运行
def main():
    generate_dataset(
        dataset_name='PRSA',
        base_dir='data/processed',
        missing_type='SC-MNAR',
        missing_rate=0.2,
        missing_params={
            'sharpness': 10.0,
            'quantile_as_threshold': 0.75
        },
        seed=42
    )


main()
