"""
数据预处理模块

该模块包含对PRSA空气质量数据进行预处理的所有功能，包括：
- 数据加载和清洗
- 时间戳处理
- 缺失值填充
- 特征编码
- 数据集划分
- 数据标准化
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from typing import Tuple, List, Optional
import warnings
warnings.filterwarnings('ignore')


class DataPreprocessor:
    """
    数据预处理器
    
    负责处理原始的PRSA空气质量数据，包括清洗、特征工程和标准化。
    """
    
    def __init__(self, verbose: bool = True):
        """
        初始化预处理器
        
        Parameters:
        -----------
        verbose : bool
            是否打印处理过程信息
        """
        self.verbose = verbose
        self.scaler = None
        
    def load_and_clean(self, file_path: str) -> pd.DataFrame:
        """
        加载并清洗单个站点的数据
        
        Parameters:
        -----------
        file_path : str
            CSV文件路径
            
        Returns:
        --------
        pd.DataFrame
            清洗后的数据
        """
        if self.verbose:
            print(f"正在加载数据: {file_path}")
        
        # 加载数据
        df = pd.read_csv(file_path)
        
        if self.verbose:
            print(f"  原始数据形状: {df.shape}")
            print(f"  原始缺失值数量: {df.isnull().sum().sum()}")
        
        # 时间戳处理
        df['datetime'] = pd.to_datetime(df[['year', 'month', 'day', 'hour']])
        df.set_index('datetime', inplace=True)
        
        # 删除冗余列
        columns_to_drop = ['No', 'year', 'month', 'day', 'hour', 'station']
        df.drop([col for col in columns_to_drop if col in df.columns], 
                axis=1, inplace=True)
        
        return df
    
    def fill_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        填充数据中已存在的缺失值（MCAR/MAR类型）
        
        Parameters:
        -----------
        df : pd.DataFrame
            输入数据
            
        Returns:
        --------
        pd.DataFrame
            填充后的数据
        """
        df = df.copy()
        
        if self.verbose:
            print("  填充已存在的缺失值...")
        
        # 对数值型特征使用线性插值
        numeric_cols = df.select_dtypes(include=np.number).columns
        df[numeric_cols] = df[numeric_cols].interpolate(method='linear')
        
        # 对分类型特征'wd'使用前向填充
        if 'wd' in df.columns:
            df['wd'] = df['wd'].fillna(method='ffill')
        
        # 后向填充处理剩余缺失（处理开头的连续缺失）
        df.fillna(method='bfill', inplace=True)
        
        if self.verbose:
            remaining_missing = df.isnull().sum().sum()
            print(f"  填充后剩余缺失值: {remaining_missing}")
        
        return df
    
    def encode_features(self, df: pd.DataFrame, include_wind_direction: bool = False) -> pd.DataFrame:
        """
        特征编码（可选是否包含风向的One-Hot编码）
        
        Parameters:
        -----------
        df : pd.DataFrame
            输入数据
        include_wind_direction : bool
            是否保留风向特征（默认False，即删除风向）
            
        Returns:
        --------
        pd.DataFrame
            编码后的数据
        """
        df = df.copy()
        
        if 'wd' in df.columns:
            if include_wind_direction:
                if self.verbose:
                    print(f"  对风向进行One-Hot编码...")
                df = pd.get_dummies(df, columns=['wd'], prefix='wd')
            else:
                if self.verbose:
                    print(f"  删除风向特征...")
                df = df.drop(columns=['wd'])
        
        return df
    
    def preprocess(self, file_path: str, include_wind_direction: bool = False) -> pd.DataFrame:
        """
        完整的预处理流程
        
        Parameters:
        -----------
        file_path : str
            数据文件路径
        include_wind_direction : bool
            是否保留风向特征（默认False，即删除风向）
            
        Returns:
        --------
        pd.DataFrame
            预处理后的完整数据
        """
        # 加载和清洗
        df = self.load_and_clean(file_path)
        
        # 填充缺失值
        df = self.fill_missing_values(df)
        
        # 特征编码
        df = self.encode_features(df, include_wind_direction=include_wind_direction)
        
        if self.verbose:
            print(f"  预处理完成! 最终形状: {df.shape}")
        
        return df


def split_data(
    df: pd.DataFrame, 
    train_ratio: float = 0.7, 
    val_ratio: float = 0.15, 
    test_ratio: float = 0.15
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    按时间顺序划分数据集
    
    Parameters:
    -----------
    df : pd.DataFrame
        输入数据
    train_ratio : float
        训练集比例
    val_ratio : float
        验证集比例
    test_ratio : float
        测试集比例
        
    Returns:
    --------
    tuple
        (train_df, val_df, test_df)
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
        "比例之和必须等于1"
    
    n_total = len(df)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)
    
    train_df = df.iloc[:n_train]
    val_df = df.iloc[n_train:n_train+n_val]
    test_df = df.iloc[n_train+n_val:]
    
    return train_df, val_df, test_df


def standardize_data(
    train_df: pd.DataFrame, 
    val_df: pd.DataFrame, 
    test_df: pd.DataFrame, 
    exclude_cols: Optional[List[str]] = None,
    scaler: Optional[StandardScaler] = None
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, StandardScaler]:
    """
    标准化数据（只在训练集上fit，然后transform所有集合）
    
    Parameters:
    -----------
    train_df : pd.DataFrame
        训练集
    val_df : pd.DataFrame
        验证集
    test_df : pd.DataFrame
        测试集
    exclude_cols : list, optional
        不需要标准化的列（如One-Hot编码的列）
    scaler : StandardScaler, optional
        已有的scaler对象，如果提供则直接使用
        
    Returns:
    --------
    tuple
        (标准化后的train, val, test, scaler对象)
    """
    if exclude_cols is None:
        exclude_cols = []
    
    # 识别需要标准化的列（数值型，且不在排除列表中）
    numeric_cols = train_df.select_dtypes(include=np.number).columns
    cols_to_scale = [col for col in numeric_cols if col not in exclude_cols]
    
    # 创建或使用提供的scaler
    if scaler is None:
        scaler = StandardScaler()
        scaler.fit(train_df[cols_to_scale])
    
    # Transform所有集合
    train_scaled = train_df.copy()
    val_scaled = val_df.copy()
    test_scaled = test_df.copy()
    
    train_scaled[cols_to_scale] = scaler.transform(train_df[cols_to_scale])
    val_scaled[cols_to_scale] = scaler.transform(val_df[cols_to_scale])
    test_scaled[cols_to_scale] = scaler.transform(test_df[cols_to_scale])
    
    return train_scaled, val_scaled, test_scaled, scaler


def get_onehot_columns(df: pd.DataFrame, prefix: str = 'wd_') -> List[str]:
    """
    获取One-Hot编码的列名
    
    Parameters:
    -----------
    df : pd.DataFrame
        数据框
    prefix : str
        One-Hot编码列的前缀
        
    Returns:
    --------
    list
        One-Hot编码的列名列表
    """
    return [col for col in df.columns if col.startswith(prefix)]


if __name__ == "__main__":
    # 测试代码
    print("=" * 60)
    print("数据预处理模块测试")
    print("=" * 60)
    
    # 创建预处理器
    preprocessor = DataPreprocessor(verbose=True)
    
    # 测试预处理
    test_file = 'PRSA_Data_20130301-20170228/PRSA_Data_Aotizhongxin_20130301-20170228.csv'
    
    print("\n1. 预处理数据:")
    df = preprocessor.preprocess(test_file)
    
    print("\n2. 划分数据集:")
    train, val, test = split_data(df, 0.7, 0.15, 0.15)
    print(f"  训练集: {len(train)} 样本")
    print(f"  验证集: {len(val)} 样本")
    print(f"  测试集: {len(test)} 样本")
    
    print("\n3. 标准化数据:")
    wd_cols = get_onehot_columns(df)
    train_s, val_s, test_s, scaler = standardize_data(train, val, test, exclude_cols=wd_cols)
    print(f"  标准化完成")
    print(f"  排除的列: {len(wd_cols)} 个风向列")
    
    print("\n测试完成!")

