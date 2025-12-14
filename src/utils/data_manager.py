"""
数据管理工具

提供数据保存、加载和管理的工具函数。
支持新的层级化数据组织结构。
"""

import os
import json
import pickle
from pathlib import Path
from datetime import datetime
from typing import Dict, Tuple, Optional
import pandas as pd
from sklearn.preprocessing import StandardScaler


class DataManager:
    """
    数据管理器
    
    负责按照规范的目录结构保存和加载数据。
    目录结构: data/processed/{dataset_name}/{missing_config}/
    """
    
    def __init__(self, base_dir: str = "data/processed"):
        """
        初始化数据管理器
        
        Parameters:
        -----------
        base_dir : str
            数据根目录
        """
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
    
    def get_config_dir(
        self, 
        dataset_name: str, 
        missing_type: str = "complete", 
        missing_rate: float = 0.0
    ) -> Path:
        """
        获取特定配置的目录路径
        
        Parameters:
        -----------
        dataset_name : str
            数据集名称（如'PRSA'）
        missing_type : str
            缺失类型（'complete', 'MBOV-High', 'MBOV-Low'等）
        missing_rate : float
            缺失率（0.0-1.0）
            
        Returns:
        --------
        Path
            配置目录路径
        """
        if missing_type == "complete" or missing_rate == 0.0:
            config_name = "complete"
        else:
            # 将缺失率转换为百分比整数（如0.2 -> 20）
            rate_percent = int(missing_rate * 100)
            config_name = f"{missing_type}_{rate_percent}"
        
        config_dir = self.base_dir / dataset_name / config_name
        return config_dir
    
    def save_dataset(
        self,
        dataset_name: str,
        train: pd.DataFrame,
        val: pd.DataFrame,
        test: pd.DataFrame,
        scaler: Optional[StandardScaler] = None,
        missing_type: str = "complete",
        missing_rate: float = 0.0,
        missing_mask: Optional[pd.DataFrame] = None,
        metadata: Optional[Dict] = None
    ) -> Path:
        """
        保存完整的数据集
        
        Parameters:
        -----------
        dataset_name : str
            数据集名称
        train, val, test : pd.DataFrame
            训练、验证、测试数据
        scaler : StandardScaler, optional
            标准化器（仅在complete时保存）
        missing_type : str
            缺失类型
        missing_rate : float
            缺失率
        missing_mask : pd.DataFrame, optional
            缺失掩码（记录人工缺失位置）
        metadata : dict, optional
            额外的元数据
            
        Returns:
        --------
        Path
            保存目录路径
        """
        # 获取保存目录
        config_dir = self.get_config_dir(dataset_name, missing_type, missing_rate)
        config_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"保存数据到: {config_dir}")
        
        # 保存数据集（保留6位小数以减小文件大小）
        # 如果需要更高精度，可以改为 float_format=None
        train.to_csv(config_dir / "train.csv", float_format='%.6f')
        val.to_csv(config_dir / "val.csv", float_format='%.6f')
        test.to_csv(config_dir / "test.csv", float_format='%.6f')
        print(f"  ✓ 数据文件已保存（6位小数精度）")
        
        # 保存scaler（仅在complete配置中）
        if scaler is not None and (missing_type == "complete" or missing_rate == 0.0):
            with open(config_dir / "scaler.pkl", "wb") as f:
                pickle.dump(scaler, f)
            print(f"  ✓ Scaler已保存")
        
        # 保存缺失掩码（仅在有缺失时）
        # 布尔值不需要精度控制
        if missing_mask is not None:
            missing_mask.to_csv(config_dir / "missing_mask.csv")
            print(f"  ✓ 缺失掩码已保存")
        
        # 创建并保存元数据
        full_metadata = {
            "dataset_name": dataset_name,
            "missing_type": missing_type,
            "missing_rate": missing_rate,
            "created_at": datetime.now().isoformat(),
            "n_samples": {
                "train": len(train),
                "val": len(val),
                "test": len(test),
                "total": len(train) + len(val) + len(test)
            },
            "n_features": train.shape[1],
            "features": list(train.columns),
            "config_path": str(config_dir)
        }
        
        # 合并额外的元数据
        if metadata:
            full_metadata.update(metadata)
        
        with open(config_dir / "metadata.json", "w", encoding="utf-8") as f:
            json.dump(full_metadata, f, indent=2, ensure_ascii=False)
        print(f"  ✓ 元数据已保存")
        
        return config_dir
    
    def load_dataset(
        self,
        dataset_name: str,
        missing_type: str = "complete",
        missing_rate: float = 0.0,
        load_scaler: bool = True
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Optional[StandardScaler], Dict]:
        """
        加载数据集
        
        Parameters:
        -----------
        dataset_name : str
            数据集名称
        missing_type : str
            缺失类型
        missing_rate : float
            缺失率
        load_scaler : bool
            是否加载scaler
            
        Returns:
        --------
        tuple
            (train, val, test, scaler, metadata)
        """
        config_dir = self.get_config_dir(dataset_name, missing_type, missing_rate)
        
        if not config_dir.exists():
            raise FileNotFoundError(f"配置目录不存在: {config_dir}")
        
        print(f"从 {config_dir} 加载数据...")
        
        # 加载数据
        train = self._load_dataframe_with_multilevel_index(
            config_dir / "train.csv", dataset_name
        )
        val = self._load_dataframe_with_multilevel_index(
            config_dir / "val.csv", dataset_name
        )
        test = self._load_dataframe_with_multilevel_index(
            config_dir / "test.csv", dataset_name
        )
        print(f"  ✓ 数据加载完成")
        
        # 加载scaler
        scaler = None
        if load_scaler:
            scaler_path = config_dir / "scaler.pkl"
            if scaler_path.exists():
                with open(scaler_path, "rb") as f:
                    scaler = pickle.load(f)
                print(f"  ✓ Scaler加载完成")
            else:
                # 如果当前目录没有scaler，尝试从complete目录加载
                complete_scaler_path = self.get_config_dir(dataset_name, "complete", 0.0) / "scaler.pkl"
                if complete_scaler_path.exists():
                    with open(complete_scaler_path, "rb") as f:
                        scaler = pickle.load(f)
                    print(f"  ✓ Scaler从complete目录加载完成")
        
        # 加载元数据
        metadata = {}
        metadata_path = config_dir / "metadata.json"
        if metadata_path.exists():
            with open(metadata_path, "r", encoding="utf-8") as f:
                metadata = json.load(f)
            print(f"  ✓ 元数据加载完成")
        
        return train, val, test, scaler, metadata

    def _load_dataframe_with_multilevel_index(
        self,
        csv_path: Path,
        dataset_name: str
    ) -> pd.DataFrame:
        """
        以 MultiIndex (source, datetime) 加载 CSV，如果缺失则回退到旧格式。
        """
        try:
            df = pd.read_csv(csv_path, index_col=[0, 1], parse_dates=[1])
            df.index.set_names(['source', 'datetime'], inplace=True)
        except (ValueError, IndexError):
            df = pd.read_csv(csv_path, index_col=0, parse_dates=True)
            df.index.name = 'datetime'
            df = df.reset_index()
            if 'datetime' not in df.columns:
                df.rename(columns={'index': 'datetime'}, inplace=True)
            if 'source' not in df.columns:
                df['source'] = dataset_name
            df['datetime'] = pd.to_datetime(df['datetime'])
            df.set_index(['source', 'datetime'], inplace=True)
        df.sort_index(inplace=True)
        return df
    
    def reconstruct_df(
        self, 
        train: pd.DataFrame, 
        val: pd.DataFrame, 
        test: pd.DataFrame
    ) -> pd.DataFrame:
        """从划分后的数据集中重构完整的DataFrame"""
        return pd.concat([train, val, test]).sort_index()
    
    def standardize_with_scaler(
        self,
        scaler: StandardScaler,
        train: pd.DataFrame,
        val: pd.DataFrame,
        test: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, StandardScaler]:
        """使用已有的scaler来标准化数据集"""
        
        # 找出需要标准化的列
        numeric_cols = getattr(scaler, "feature_names_in_", None)
        if numeric_cols is None:
            numeric_cols = train.columns

        # sklearn may return numpy array for feature_names_in_
        numeric_cols = list(numeric_cols)
        
        # 复制以避免SettingWithCopyWarning
        train_scaled = train.copy()
        val_scaled = val.copy()
        test_scaled = test.copy()
        
        train_scaled[numeric_cols] = scaler.transform(train[numeric_cols])
        val_scaled[numeric_cols] = scaler.transform(val[numeric_cols])
        test_scaled[numeric_cols] = scaler.transform(test[numeric_cols])
        
        return train_scaled, val_scaled, test_scaled, scaler

    def list_datasets(self) -> Dict[str, list]:
        """
        列出所有可用的数据集及其配置
        
        Returns:
        --------
        dict
            {数据集名称: [配置列表]}
        """
        datasets = {}
        
        if not self.base_dir.exists():
            return datasets
        
        for dataset_dir in self.base_dir.iterdir():
            if dataset_dir.is_dir():
                dataset_name = dataset_dir.name
                configs = []
                
                for config_dir in dataset_dir.iterdir():
                    if config_dir.is_dir():
                        # 读取元数据获取详细信息
                        metadata_path = config_dir / "metadata.json"
                        if metadata_path.exists():
                            with open(metadata_path, "r", encoding="utf-8") as f:
                                metadata = json.load(f)
                            configs.append({
                                "config_name": config_dir.name,
                                "missing_type": metadata.get("missing_type", "unknown"),
                                "missing_rate": metadata.get("missing_rate", 0.0),
                                "n_samples": metadata.get("n_samples", {}),
                                "n_features": metadata.get("n_features", 0),
                                "created_at": metadata.get("created_at", "unknown")
                            })
                        else:
                            configs.append({
                                "config_name": config_dir.name,
                                "path": str(config_dir)
                            })
                
                datasets[dataset_name] = configs
        
        return datasets
    
    def print_summary(self):
        """打印数据集摘要"""
        datasets = self.list_datasets()
        
        print("\n" + "="*80)
        print("数据集摘要".center(80))
        print("="*80)
        
        if not datasets:
            print("  未找到任何数据集")
            return
        
        for dataset_name, configs in datasets.items():
            print(f"\n📊 数据集: {dataset_name}")
            print(f"   配置数量: {len(configs)}")
            
            for i, config in enumerate(configs, 1):
                print(f"\n   {i}. {config['config_name']}")
                print(f"      缺失类型: {config.get('missing_type', 'N/A')}")
                print(f"      缺失率: {config.get('missing_rate', 0.0)*100:.0f}%")
                print(f"      样本数: {config.get('n_samples', {}).get('total', 'N/A')}")
                print(f"      特征数: {config.get('n_features', 'N/A')}")
                print(f"      创建时间: {config.get('created_at', 'N/A')}")
        
        print("\n" + "="*80)


def create_missing_mask(complete_df: pd.DataFrame, missing_df: pd.DataFrame) -> pd.DataFrame:
    """
    创建缺失掩码，记录哪些位置是人工设置的缺失
    
    Parameters:
    complete_df : pd.DataFrame
        完整数据（无人工缺失）
    missing_df : pd.DataFrame
        含缺失数据
        
    Returns:
    pd.DataFrame
        缺失掩码（True表示该位置是人工缺失）
    """
    # 找出新增的缺失位置
    was_complete = ~complete_df.isna()
    is_now_missing = missing_df.isna()
    
    # 人工缺失 = 原本有值但现在缺失
    artificial_missing = was_complete & is_now_missing
    
    return artificial_missing


if __name__ == "__main__":
    # 示例用法
    manager = DataManager()
    manager.print_summary()

