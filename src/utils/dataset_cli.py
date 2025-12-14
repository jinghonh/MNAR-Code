#!/usr/bin/env python3
"""
数据集命令行管理工具

提供便捷的命令行界面来管理和查看处理后的数据集。
"""

import sys
import argparse
from pathlib import Path

# 添加路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.data_manager import DataManager


def cmd_list(args):
    """列出所有数据集"""
    manager = DataManager(base_dir=args.base_dir)
    manager.print_summary()


def cmd_info(args):
    """显示特定配置的详细信息"""
    manager = DataManager(base_dir=args.base_dir)
    
    try:
        train, val, test, scaler, metadata = manager.load_dataset(
            dataset_name=args.dataset,
            missing_type=args.missing_type,
            missing_rate=args.missing_rate,
            load_scaler=True
        )
        
        print("\n" + "="*80)
        print(f"数据集详细信息: {args.dataset} / {args.missing_type}_{int(args.missing_rate*100)}")
        print("="*80)
        
        print(f"\n基本信息:")
        print(f"  数据集名称: {metadata.get('dataset_name', 'N/A')}")
        print(f"  缺失类型: {metadata.get('missing_type', 'N/A')}")
        print(f"  缺失率: {metadata.get('missing_rate', 0.0)*100:.1f}%")
        print(f"  创建时间: {metadata.get('created_at', 'N/A')}")
        
        print(f"\n数据形状:")
        print(f"  训练集: {train.shape}")
        print(f"  验证集: {val.shape}")
        print(f"  测试集: {test.shape}")
        
        print(f"\n特征列表 ({len(train.columns)} 个):")
        for i, col in enumerate(train.columns, 1):
            print(f"  {i:2d}. {col}")
        
        print(f"\nScaler信息:")
        if scaler:
            print(f"  类型: {type(scaler).__name__}")
            print(f"  已拟合: 是")
        else:
            print(f"  未找到scaler")
        
        if 'missing_params' in metadata:
            print(f"\n缺失参数:")
            for key, value in metadata['missing_params'].items():
                print(f"  {key}: {value}")
        
        print("\n" + "="*80)
        
    except FileNotFoundError as e:
        print(f"错误: {e}")
    except Exception as e:
        print(f"错误: 加载数据时出错 - {e}")


def cmd_delete(args):
    """删除特定配置"""
    manager = DataManager(base_dir=args.base_dir)
    config_dir = manager.get_config_dir(
        dataset_name=args.dataset,
        missing_type=args.missing_type,
        missing_rate=args.missing_rate
    )
    
    if not config_dir.exists():
        print(f"错误: 配置不存在: {config_dir}")
        return
    
    if not args.force:
        response = input(f"确定要删除 {config_dir} 吗? (yes/no): ")
        if response.lower() not in ['yes', 'y']:
            print("取消删除")
            return
    
    import shutil
    shutil.rmtree(config_dir)
    print(f"✓ 已删除: {config_dir}")


def cmd_compare(args):
    """比较不同配置"""
    manager = DataManager(base_dir=args.base_dir)
    
    print("\n" + "="*80)
    print(f"比较数据集配置: {args.dataset}")
    print("="*80)
    
    configs_to_compare = []
    for config_str in args.configs:
        if ':' in config_str:
            missing_type, rate_str = config_str.split(':')
            missing_rate = float(rate_str)
        else:
            missing_type = config_str
            missing_rate = 0.0
        
        try:
            _, _, _, _, metadata = manager.load_dataset(
                dataset_name=args.dataset,
                missing_type=missing_type,
                missing_rate=missing_rate,
                load_scaler=False
            )
            configs_to_compare.append({
                'type': missing_type,
                'rate': missing_rate,
                'metadata': metadata
            })
        except FileNotFoundError:
            print(f"警告: 配置 {missing_type}_{int(missing_rate*100)} 不存在，跳过")
    
    if not configs_to_compare:
        print("没有找到可比较的配置")
        return
    
    # 打印比较表格
    print(f"\n{'配置':<20} {'样本数':<10} {'特征数':<10} {'创建时间':<25}")
    print("-" * 70)
    
    for config in configs_to_compare:
        config_name = f"{config['type']}_{int(config['rate']*100)}"
        n_samples = config['metadata'].get('n_samples', {}).get('total', 'N/A')
        n_features = config['metadata'].get('n_features', 'N/A')
        created_at = config['metadata'].get('created_at', 'N/A')[:19]  # 只显示日期时间
        
        print(f"{config_name:<20} {str(n_samples):<10} {str(n_features):<10} {created_at:<25}")
    
    print()


def main():
    parser = argparse.ArgumentParser(
        description='数据集管理命令行工具',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument(
        '--base-dir',
        type=str,
        default='data/processed',
        help='数据根目录'
    )
    
    subparsers = parser.add_subparsers(dest='command', help='可用命令')
    
    # list 命令
    parser_list = subparsers.add_parser('list', help='列出所有数据集')
    
    # info 命令
    parser_info = subparsers.add_parser('info', help='显示特定配置的详细信息')
    parser_info.add_argument('dataset', help='数据集名称')
    parser_info.add_argument('--missing-type', default='complete', help='缺失类型')
    parser_info.add_argument('--missing-rate', type=float, default=0.0, help='缺失率')
    
    # delete 命令
    parser_delete = subparsers.add_parser('delete', help='删除特定配置')
    parser_delete.add_argument('dataset', help='数据集名称')
    parser_delete.add_argument('--missing-type', required=True, help='缺失类型')
    parser_delete.add_argument('--missing-rate', type=float, required=True, help='缺失率')
    parser_delete.add_argument('--force', action='store_true', help='不确认直接删除')
    
    # compare 命令
    parser_compare = subparsers.add_parser('compare', help='比较不同配置')
    parser_compare.add_argument('dataset', help='数据集名称')
    parser_compare.add_argument('configs', nargs='+', help='配置列表 (格式: type:rate 或 complete)')
    
    args = parser.parse_args()
    
    if args.command == 'list':
        cmd_list(args)
    elif args.command == 'info':
        cmd_info(args)
    elif args.command == 'delete':
        cmd_delete(args)
    elif args.command == 'compare':
        cmd_compare(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()

