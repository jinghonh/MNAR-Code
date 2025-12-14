"""
批量处理所有站点数据 - V2版本

使用新的层级化数据组织结构：
data/processed/{dataset_name}/{missing_type}_{missing_rate}/

该脚本会：
1. 加载和预处理所有站点的原始数据
2. 划分训练/验证/测试集
3. 标准化数据
4. 生成MNAR缺失数据
5. 按照新的层级结构保存处理后的数据
"""

import os
import sys
import argparse
from pathlib import Path
from typing import List, Dict
import pandas as pd

# 添加路径以导入模块
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent / "preprocessing"))
sys.path.insert(0, str(Path(__file__).parent / "missing_generation"))
sys.path.insert(0, str(Path(__file__).parent / "utils"))

from preprocessing.data_preprocessing import (
    DataPreprocessor, 
    split_data, 
    standardize_data, 
    get_onehot_columns
)
from missing_generation.missing_generator import MissingGenerator
from utils.data_manager import DataManager, create_missing_mask


# 所有站点列表
STATIONS = [
    'Aotizhongxin', 'Changping', 'Dingling', 'Dongsi', 
    'Guanyuan', 'Gucheng', 'Huairou', 'Nongzhanguan',
    'Shunyi', 'Tiantan', 'Wanliu', 'Wanshouxigong'
]

# 默认的空气质量指标
AIR_QUALITY_VARS = ['PM2.5', 'PM10', 'SO2', 'NO2', 'CO', 'O3']


def process_dataset(
    dataset_name: str,
    data_files: List[str],
    data_manager: DataManager,
    preprocessor: DataPreprocessor,
    missing_configs: List[Dict],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    include_wind_direction: bool = False,
    merge_all: bool = True
) -> Dict:
    """
    处理整个数据集
    
    Parameters:
    -----------
    dataset_name : str
        数据集名称（如'PRSA'）
    data_files : list
        数据文件路径列表
    data_manager : DataManager
        数据管理器
    preprocessor : DataPreprocessor
        预处理器
    missing_configs : list
        缺失配置列表，每个元素是一个字典：
        {'type': 'MBOV-High', 'rate': 0.2, ...}
    train_ratio, val_ratio, test_ratio : float
        数据集划分比例
    include_wind_direction : bool
        是否保留风向特征
    merge_all : bool
        是否合并所有文件
        
    Returns:
    --------
    dict
        处理结果统计
    """
    print(f"\n{'='*80}")
    print(f"处理数据集: {dataset_name}")
    print(f"{'='*80}")
    
    # 1. 加载和预处理所有数据
    print(f"\n步骤1: 加载和预处理数据")
    print(f"文件数量: {len(data_files)}")
    
    all_data = []
    for i, file_path in enumerate(data_files, 1):
        if not os.path.exists(file_path):
            print(f"  警告: 文件 {file_path} 不存在，跳过")
            continue
        
        print(f"  [{i}/{len(data_files)}] 处理: {os.path.basename(file_path)}")
        df = preprocessor.preprocess(file_path, include_wind_direction=include_wind_direction)
        file_id = Path(file_path).stem.replace('PRSA_Data_', '').replace('_20130301-20170228', '')
        df['source'] = file_id
        
        all_data.append(df)
    
    # 合并所有数据
    if merge_all and len(all_data) > 1:
        print(f"\n合并 {len(all_data)} 个数据源...")
        df_complete = pd.concat(all_data, axis=0)
    else:
        df_complete = all_data[0] if all_data else pd.DataFrame()
    
    if df_complete.empty:
        print("错误: 没有成功加载任何数据")
        return {}
    
    # 统一索引：使用 (source, datetime) 作为唯一标识
    df_complete.index.name = 'datetime'
    df_complete = df_complete.reset_index()
    if 'datetime' not in df_complete.columns:
        df_complete.rename(columns={'index': 'datetime'}, inplace=True)
    df_complete['datetime'] = pd.to_datetime(df_complete['datetime'])
    sort_cols = ['datetime']
    if 'source' in df_complete.columns:
        sort_cols.append('source')
    df_complete.sort_values(by=sort_cols, inplace=True)
    df_complete.set_index(['source', 'datetime'], inplace=True)

    print(f"  合并后数据形状: {df_complete.shape}")
    
    # 2. 划分数据集
    print(f"\n步骤2: 划分数据集")
    train_complete, val_complete, test_complete = split_data(
        df_complete, train_ratio, val_ratio, test_ratio
    )
    print(f"  训练集: {len(train_complete)} 样本 ({train_ratio*100:.0f}%)")
    print(f"  验证集: {len(val_complete)} 样本 ({val_ratio*100:.0f}%)")
    print(f"  测试集: {len(test_complete)} 样本 ({test_ratio*100:.0f}%)")
    
    # 3. 标准化数据
    print(f"\n步骤3: 标准化数据")
    wd_cols = get_onehot_columns(df_complete) if include_wind_direction else []
    
    train_scaled, val_scaled, test_scaled, scaler = standardize_data(
        train_complete, val_complete, test_complete, exclude_cols=wd_cols
    )
    print(f"  ✓ 数据标准化完成")
    if wd_cols:
        print(f"  排除的列: {len(wd_cols)} 个风向列")
    
    # 4. 保存完整数据（无人工缺失）
    print(f"\n步骤4: 保存完整数据")
    complete_metadata = {
        "description": "完整数据集，无人工缺失",
        "split_ratios": {
            "train": train_ratio,
            "val": val_ratio,
            "test": test_ratio
        },
        "preprocessing": {
            "normalization": "standard",
            "include_wind_direction": include_wind_direction,
            "excluded_columns": wd_cols
        },
        "source_files": [os.path.basename(f) for f in data_files],
        "n_source_files": len(data_files),
        "merged": merge_all
    }
    
    data_manager.save_dataset(
        dataset_name=dataset_name,
        train=train_scaled,
        val=val_scaled,
        test=test_scaled,
        scaler=scaler,
        missing_type="complete",
        missing_rate=0.0,
        metadata=complete_metadata
    )
    
    # 5. 生成和保存不同缺失配置的数据
    print(f"\n步骤5: 生成缺失数据")
    print(f"缺失配置数量: {len(missing_configs)}")
    
    stats_list = []
    
    for i, config in enumerate(missing_configs, 1):
        print(f"\n  [{i}/{len(missing_configs)}] 配置: {config['type']} @ {config['rate']*100:.0f}%")
        
        # 创建缺失生成器
        generator = MissingGenerator(
            missing_type=config['type'],
            missing_rate=config['rate'],
            target_columns=config.get('target_columns', AIR_QUALITY_VARS),
            seed=config.get('seed', 42),
            verbose=False
        )
        
        # 生成缺失数据（在划分前的完整数据上生成）
        df_mnar, missing_metadata = generator.generate(
            df_complete.copy(),
            **config.get('params', {})
        )
        
        # 用相同的索引划分缺失数据
        # 注意：当有重复索引时，使用iloc而不是loc
        train_mnar, val_mnar, test_mnar = split_data(
            df_mnar, train_ratio, val_ratio, test_ratio
        )
        
        # 标准化缺失数据（使用相同的scaler）
        train_mnar_scaled, val_mnar_scaled, test_mnar_scaled, _ = standardize_data(
            train_mnar, val_mnar, test_mnar, exclude_cols=wd_cols, scaler=scaler
        )
        
        # 创建缺失掩码
        mask_train = create_missing_mask(train_scaled, train_mnar_scaled)
        mask_val = create_missing_mask(val_scaled, val_mnar_scaled)
        mask_test = create_missing_mask(test_scaled, test_mnar_scaled)
        missing_mask = pd.concat([mask_train, mask_val, mask_test])
        
        # 准备元数据
        mnar_metadata = {
            "description": missing_metadata.get('description', ''),
            "split_ratios": {
                "train": train_ratio,
                "val": val_ratio,
                "test": test_ratio
            },
            "preprocessing": {
                "normalization": "standard",
                "include_wind_direction": include_wind_direction,
                "excluded_columns": wd_cols
            },
            "missing_params": missing_metadata,
            "target_columns": config.get('target_columns', AIR_QUALITY_VARS),
            "seed": config.get('seed', 42),
            "source_files": [os.path.basename(f) for f in data_files],
            "n_source_files": len(data_files),
            "merged": merge_all
        }
        
        # 保存数据
        saved_dir = data_manager.save_dataset(
            dataset_name=dataset_name,
            train=train_mnar_scaled,
            val=val_mnar_scaled,
            test=test_mnar_scaled,
            missing_type=config['type'],
            missing_rate=config['rate'],
            missing_mask=missing_mask,
            metadata=mnar_metadata
        )
        
        stats_list.append({
            'config': f"{config['type']}_{int(config['rate']*100)}",
            'saved_dir': str(saved_dir)
        })
    
    # 6. 返回统计信息
    stats = {
        'dataset_name': dataset_name,
        'total_samples': len(df_complete),
        'n_features': df_complete.shape[1],
        'split': {
            'train': len(train_complete),
            'val': len(val_complete),
            'test': len(test_complete)
        },
        'configs_generated': len(stats_list),
        'config_list': stats_list
    }
    
    return stats


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description='批量处理PRSA空气质量数据 (新版目录结构)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 处理PRSA数据，生成多种缺失配置
  python process_all_stations_v2.py
  
  # 只生成MBOV-High 20%缺失
  python process_all_stations_v2.py --missing-configs "MBOV-High:0.2"
  
  # 生成多种配置
  python process_all_stations_v2.py --missing-configs "MBOV-High:0.2,MBOV-Low:0.2,MCAR:0.2"
        """
    )

    default_data_dir = Path(__file__).resolve().parent.parent / "Data/raw/PRSA_Data_20130301-20170228"
    
    parser.add_argument(
        '--data-dir',
        type=str,
        default=str(default_data_dir),
        help='原始数据目录'
    )
    
    parser.add_argument(
        '--output-dir',
        type=str,
        default='Data/processed',
        help='输出根目录'
    )
    
    parser.add_argument(
        '--dataset-name',
        type=str,
        default='PRSA',
        help='数据集名称'
    )
    
    parser.add_argument(
        '--missing-configs',
        type=str,
        default='MBOV-High:0.2',
        help='缺失配置列表，格式: "type:rate,type:rate,..." 例如: "MBOV-High:0.2,MBOV-Low:0.3"'
    )
    
    parser.add_argument(
        '--train-ratio',
        type=float,
        default=0.7,
        help='训练集比例'
    )
    
    parser.add_argument(
        '--val-ratio',
        type=float,
        default=0.15,
        help='验证集比例'
    )
    
    parser.add_argument(
        '--test-ratio',
        type=float,
        default=0.15,
        help='测试集比例'
    )
    
    parser.add_argument(
        '--stations',
        type=str,
        nargs='*',
        default=None,
        help='要处理的站点列表（默认处理所有站点）'
    )
    
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='随机种子'
    )
    
    parser.add_argument(
        '--no-wind',
        action='store_true',
        help='不包含风向特征'
    )
    
    parser.add_argument(
        '--no-merge',
        action='store_true',
        help='不合并所有站点'
    )
    
    args = parser.parse_args()
    
    # 解析缺失配置
    missing_configs = []
    for config_str in args.missing_configs.split(','):
        config_str = config_str.strip()
        parts = config_str.split(':')
        
        if len(parts) >= 2:
            missing_type = parts[0].strip()
            rate_str = parts[1].strip()
            params = {}
            if len(parts) > 2:
                param_str = parts[2].strip()
                try:
                    params = dict(item.split('=') for item in param_str.split(','))
                    # Convert numeric strings to float/int
                    for key, val in params.items():
                        try:
                            if '.' in val:
                                params[key] = float(val)
                            else:
                                params[key] = int(val)
                        except ValueError:
                            pass # Keep as string if conversion fails
                except ValueError:
                    print(f"警告: 无法解析参数字符串 '{param_str}'。请使用 key=value,key=value 格式。")

            missing_configs.append({
                'type': missing_type,
                'rate': float(rate_str),
                'params': params,
                'target_columns': AIR_QUALITY_VARS,
                'seed': args.seed
            })
    
    # 确定要处理的站点
    stations_to_process = args.stations if args.stations else STATIONS
    
    # 构建数据文件列表
    data_files = []
    for station in stations_to_process:
        file_path = os.path.join(
            args.data_dir,
            f'PRSA_Data_{station}_20130301-20170228.csv'
        )
        if os.path.exists(file_path):
            data_files.append(file_path)
        else:
            print(f"警告: 文件 {file_path} 不存在")
    
    if not data_files:
        print("错误: 没有找到任何数据文件")
        return
    
    # 创建管理器和预处理器
    data_manager = DataManager(base_dir=args.output_dir)
    preprocessor = DataPreprocessor(verbose=True)
    
    # 处理数据集
    stats = process_dataset(
        dataset_name=args.dataset_name,
        data_files=data_files,
        data_manager=data_manager,
        preprocessor=preprocessor,
        missing_configs=missing_configs,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        include_wind_direction=False,
        merge_all=not args.no_merge
    )
    
    # 打印报告
    print("\n" + "="*80)
    print("处理完成报告".center(80))
    print("="*80)
    print(f"\n数据集: {stats['dataset_name']}")
    print(f"总样本数: {stats['total_samples']}")
    print(f"特征数: {stats['n_features']}")
    print(f"\n数据划分:")
    print(f"  训练集: {stats['split']['train']} 样本")
    print(f"  验证集: {stats['split']['val']} 样本")
    print(f"  测试集: {stats['split']['test']} 样本")
    print(f"\n生成的配置数: {stats['configs_generated'] + 1}")  # +1 for complete
    print(f"  1. complete (完整数据)")
    for i, config in enumerate(stats['config_list'], 2):
        print(f"  {i}. {config['config']}")
    print(f"\n输出目录: {args.output_dir}/{args.dataset_name}/")
    print("\n" + "="*80)
    
    # 显示数据集摘要
    data_manager.print_summary()


if __name__ == "__main__":
    main()

