"""
缺失数据生成模块

该模块包含各种MNAR（Missing Not At Random）缺失数据生成机制。
支持多种缺失类型，可灵活配置缺失率和其他参数。
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Union
import warnings
warnings.filterwarnings('ignore')


class MissingGenerator:
    """
    缺失数据生成器
    
    支持多种MNAR缺失机制：
    1. MBOV-High: 基于自身高值的缺失 (Missingness Based on Own Values - High)
    2. MBOV-Low: 基于自身低值的缺失 (Missingness Based on Own Values - Low)
    3. MBRV: 基于相关变量的缺失 (Missingness Based on Related Variables)
    4. Mixed: 混合缺失机制
    5. MCAR: 完全随机缺失 (用于对比实验)
    6. SC-MNAR: 自删失非随机缺失 (Self-Censoring MNAR)
    """
    
    SUPPORTED_TYPES = ['MBOV-High', 'MBOV-Low', 'MBRV', 'Mixed', 'MCAR', 'SC-MNAR']
    
    def __init__(
        self, 
        missing_type: str = 'MBOV-High',
        missing_rate: float = 0.2,
        target_columns: Optional[List[str]] = None,
        seed: Optional[int] = None,
        verbose: bool = True
    ):
        """
        初始化缺失数据生成器
        
        Parameters:
        -----------
        missing_type : str
            缺失类型，可选: 'MBOV-High', 'MBOV-Low', 'MBRV', 'Mixed', 'MCAR'
        missing_rate : float
            目标缺失率 (0-1之间)
        target_columns : list, optional
            需要生成缺失的列名列表。如果为None，则对所有空气质量指标生成缺失
        seed : int, optional
            随机种子，用于可复现性
        verbose : bool
            是否打印详细信息
        """
        assert missing_type in self.SUPPORTED_TYPES, \
            f"不支持的缺失类型: {missing_type}. 支持的类型: {self.SUPPORTED_TYPES}"
        assert 0 < missing_rate < 1, "缺失率必须在0-1之间"
        
        self.missing_type = missing_type
        self.missing_rate = missing_rate
        self.target_columns = target_columns
        self.seed = seed
        self.verbose = verbose
        
        # 用于存储缺失生成的元数据
        self.metadata = {}
        
        if seed is not None:
            np.random.seed(seed)
    
    def generate(
        self, 
        df: pd.DataFrame, 
        **kwargs
    ) -> Tuple[pd.DataFrame, Dict]:
        """
        生成缺失数据
        
        Parameters:
        -----------
        df : pd.DataFrame
            输入数据（应该是完整的，无缺失值）
        **kwargs : dict
            各种缺失类型的特定参数
            
        Returns:
        --------
        tuple
            (带缺失的DataFrame, 元数据字典)
        """
        # 确定目标列
        if self.target_columns is None:
            # 默认对空气质量指标生成缺失
            default_aq_vars = ['PM2.5', 'PM10', 'SO2', 'NO2', 'CO', 'O3']
            self.target_columns = [col for col in default_aq_vars if col in df.columns]
        
        if self.verbose:
            print(f"生成 {self.missing_type} 缺失数据...")
            print(f"  目标缺失率: {self.missing_rate*100}%")
            print(f"  目标列: {self.target_columns}")
        
        # 根据类型调用相应的方法
        if self.missing_type == 'MBOV-High':
            df_missing, metadata = self._generate_mbov_high(df)
        elif self.missing_type == 'MBOV-Low':
            df_missing, metadata = self._generate_mbov_low(df)
        elif self.missing_type == 'MBRV':
            df_missing, metadata = self._generate_mbrv(df, **kwargs)
        elif self.missing_type == 'Mixed':
            df_missing, metadata = self._generate_mixed(df, **kwargs)
        elif self.missing_type == 'MCAR':
            df_missing, metadata = self._generate_mcar(df)
        elif self.missing_type == 'SC-MNAR':
            df_missing, metadata = self._generate_self_censoring_mnar(df, **kwargs)
        
        # 验证生成的缺失率
        actual_rates = df_missing[self.target_columns].isnull().mean()
        if self.verbose:
            print(f"\n  实际缺失率:")
            for col in self.target_columns:
                print(f"    {col:8s}: {actual_rates[col]:.2%}")
            print(f"    平均: {actual_rates.mean():.2%}")
        
        self.metadata = metadata
        return df_missing, metadata
    
    def _generate_mbov_high(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
        """
        生成基于自身高值的MNAR缺失
        
        策略：数值越高，越容易缺失
        """
        df_missing = df.copy()
        thresholds = {}
        
        for col in self.target_columns:
            if col not in df_missing.columns:
                if self.verbose:
                    print(f"  警告: 列 '{col}' 不在数据中，跳过")
                continue
            
            n_total = len(df_missing)
            n_missing = int(n_total * self.missing_rate)
            
            # 候选池大小是目标缺失数的2倍，确保在高值区有随机性
            candidate_pool_size = min(n_total - 1, n_missing * 2)
            
            if candidate_pool_size > 0 and n_missing > 0:
                # 确定阈值
                threshold = df_missing[col].nlargest(candidate_pool_size).min()
                thresholds[col] = threshold
                
                # 获取高值候选
                high_value_indices = df_missing[df_missing[col] >= threshold].index
                
                # 随机选择
                num_to_select = min(n_missing, len(high_value_indices))
                missing_indices = np.random.choice(
                    high_value_indices, num_to_select, replace=False
                )
                
                # 设为缺失
                df_missing.loc[missing_indices, col] = np.nan
            else:
                thresholds[col] = np.inf
        
        metadata = {
            'type': 'MBOV-High',
            'thresholds': thresholds,
            'description': '基于自身高值的缺失，数值越高越容易缺失'
        }
        
        return df_missing, metadata
    
    def _generate_mbov_low(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
        """
        生成基于自身低值的MNAR缺失
        
        策略：数值越低，越容易缺失
        """
        df_missing = df.copy()
        thresholds = {}
        
        for col in self.target_columns:
            if col not in df_missing.columns:
                continue
            
            n_total = len(df_missing)
            n_missing = int(n_total * self.missing_rate)
            candidate_pool_size = min(n_total - 1, n_missing * 2)
            
            if candidate_pool_size > 0 and n_missing > 0:
                # 确定阈值（最小的值）
                threshold = df_missing[col].nsmallest(candidate_pool_size).max()
                thresholds[col] = threshold
                
                # 获取低值候选
                low_value_indices = df_missing[df_missing[col] <= threshold].index
                
                # 随机选择
                num_to_select = min(n_missing, len(low_value_indices))
                missing_indices = np.random.choice(
                    low_value_indices, num_to_select, replace=False
                )
                
                # 设为缺失
                df_missing.loc[missing_indices, col] = np.nan
            else:
                thresholds[col] = -np.inf
        
        metadata = {
            'type': 'MBOV-Low',
            'thresholds': thresholds,
            'description': '基于自身低值的缺失，数值越低越容易缺失'
        }
        
        return df_missing, metadata
    
    def _generate_mbrv(
        self, 
        df: pd.DataFrame, 
        driver_column: str = 'PM2.5',
        driver_quantile: float = 0.75,
        conditional_prob: float = 0.5
    ) -> Tuple[pd.DataFrame, Dict]:
        """
        生成基于相关变量的MNAR缺失
        
        策略：当某个"驱动"变量超过阈值时，其他变量更容易缺失
        
        Parameters:
        -----------
        driver_column : str
            驱动变量的列名
        driver_quantile : float
            驱动变量的分位数阈值 (0-1)
        conditional_prob : float
            当驱动变量超过阈值时，其他变量缺失的概率
        """
        df_missing = df.copy()
        
        if driver_column not in df_missing.columns:
            raise ValueError(f"驱动列 '{driver_column}' 不在数据中")
        
        # 计算驱动变量的阈值
        threshold = df_missing[driver_column].quantile(driver_quantile)
        
        # 找到驱动变量超过阈值的时间点
        high_driver_indices = df_missing[df_missing[driver_column] >= threshold].index
        
        # 对每个目标列，在这些时间点以一定概率设为缺失
        actual_missing_counts = {}
        for col in self.target_columns:
            if col not in df_missing.columns or col == driver_column:
                continue
            
            # 在高值时间点中随机选择
            n_candidates = len(high_driver_indices)
            n_to_miss = int(n_candidates * conditional_prob)
            
            missing_indices = np.random.choice(
                high_driver_indices, n_to_miss, replace=False
            )
            
            df_missing.loc[missing_indices, col] = np.nan
            actual_missing_counts[col] = n_to_miss
        
        metadata = {
            'type': 'MBRV',
            'driver_column': driver_column,
            'driver_threshold': threshold,
            'driver_quantile': driver_quantile,
            'conditional_prob': conditional_prob,
            'missing_counts': actual_missing_counts,
            'description': f'当{driver_column}超过{driver_quantile*100}%分位数时，其他变量有{conditional_prob*100}%概率缺失'
        }
        
        return df_missing, metadata
    
    def _generate_mixed(
        self,
        df: pd.DataFrame,
        config: Optional[Dict] = None
    ) -> Tuple[pd.DataFrame, Dict]:
        """
        生成混合缺失机制
        
        Parameters:
        -----------
        config : dict, optional
            混合配置，格式如：
            {
                'PM2.5': {'type': 'MBOV-High', 'rate': 0.2},
                'NO2': {'type': 'MBOV-Low', 'rate': 0.15},
                'TEMP': {'type': 'MCAR', 'rate': 0.1}
            }
        """
        if config is None:
            # 默认配置：一半高值缺失，一半低值缺失
            config = {}
            mid = len(self.target_columns) // 2
            for i, col in enumerate(self.target_columns):
                if i < mid:
                    config[col] = {'type': 'MBOV-High', 'rate': self.missing_rate}
                else:
                    config[col] = {'type': 'MBOV-Low', 'rate': self.missing_rate}
        
        df_missing = df.copy()
        metadata_per_col = {}
        
        for col, col_config in config.items():
            if col not in df_missing.columns:
                continue
            
            col_type = col_config.get('type', 'MBOV-High')
            col_rate = col_config.get('rate', self.missing_rate)
            
            # 创建临时生成器
            temp_gen = MissingGenerator(
                missing_type=col_type,
                missing_rate=col_rate,
                target_columns=[col],
                seed=self.seed,
                verbose=False
            )
            
            df_missing, col_metadata = temp_gen.generate(df_missing)
            metadata_per_col[col] = col_metadata
        
        metadata = {
            'type': 'Mixed',
            'config': config,
            'per_column_metadata': metadata_per_col,
            'description': '混合缺失机制，不同列使用不同的缺失策略'
        }
        
        return df_missing, metadata
    
    def _generate_mcar(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
        """
        生成完全随机缺失 (MCAR)
        
        用于对比实验
        """
        df_missing = df.copy()
        
        for col in self.target_columns:
            if col not in df_missing.columns:
                continue
            
            n_total = len(df_missing)
            n_missing = int(n_total * self.missing_rate)
            
            # 完全随机选择
            missing_indices = np.random.choice(
                df_missing.index, n_missing, replace=False
            )
            
            df_missing.loc[missing_indices, col] = np.nan
        
        metadata = {
            'type': 'MCAR',
            'description': '完全随机缺失，用于对比实验'
        }
        
        return df_missing, metadata
    
    def _generate_self_censoring_mnar(
        self, 
        df: pd.DataFrame,
        sharpness: float = 10.0,
        quantile_as_threshold: float = 0.5
    ) -> Tuple[pd.DataFrame, Dict]:
        """
        生成基于Sigmoid函数的自删失MNAR (Self-Censoring MNAR)
        
        策略: 值的缺失概率平滑地依赖于值本身
        p(missing | x) = sigmoid(a * (x - b))
        
        Parameters:
        -----------
        sharpness : float
            Sigmoid函数的陡峭程度 (参数a)
        quantile_as_threshold : float
            缺失概率为50%时的值所在的分位数 (用于确定参数b)
        """
        df_missing = df.copy()
        params = {}

        for col in self.target_columns:
            if col not in df_missing.columns:
                continue

            # 确保列中没有NaN值以进行概率计算
            valid_values = df_missing[col].dropna()
            if valid_values.empty:
                continue

            # 确定阈值b
            threshold = valid_values.quantile(quantile_as_threshold)
            params[col] = {'threshold': threshold, 'sharpness': sharpness}

            # 为了避免极值影响，对数据进行归一化(min-max)来计算概率
            # 这样sigmoid的输入范围更稳定
            min_val = valid_values.min()
            max_val = valid_values.max()
            
            if max_val == min_val: # 如果列中所有值都相同
                probs = pd.Series(0.5, index=valid_values.index)
            else:
                # 注意：这里我们直接用原始值计算，因为标准化在外部完成
                # 实际应用时，输入的数据应已标准化
                logits = sharpness * (valid_values - threshold)
                probs = 1 / (1 + np.exp(-logits))

            # 根据概率引入缺失
            # 为了达到目标缺失率，需要调整整体概率
            # 一个鲁棒的方法是：计算出每个点的概率后，进行加权随机抽样
            target_n_missing = int(len(valid_values) * self.missing_rate)
            
            if target_n_missing > 0 and probs.sum() > 0:
                # 使用概率作为权重进行抽样
                # 这比迭代调整更直接和高效
                # p=probs.values/probs.values.sum()
                missing_indices = np.random.choice(
                    probs.index,
                    size=target_n_missing,
                    replace=False,
                    p=probs / probs.sum() if probs.sum() > 0 else None
                )
                df_missing.loc[missing_indices, col] = np.nan

        metadata = {
            'type': 'SC-MNAR',
            'params': params,
            'description': '自删失MNAR，缺失概率由sigmoid(sharpness * (x_norm - threshold))决定'
        }
        return df_missing, metadata

    def save_metadata(self, filepath: str):
        """保存缺失生成的元数据"""
        import pickle
        with open(filepath, 'wb') as f:
            pickle.dump(self.metadata, f)
        if self.verbose:
            print(f"元数据已保存到: {filepath}")
    
    @staticmethod
    def load_metadata(filepath: str) -> Dict:
        """加载缺失生成的元数据"""
        import pickle
        with open(filepath, 'rb') as f:
            return pickle.load(f)


if __name__ == "__main__":
    # 测试代码
    print("=" * 60)
    print("缺失数据生成器测试")
    print("=" * 60)
    
    # 创建测试数据
    np.random.seed(42)
    test_df = pd.DataFrame({
        'PM2.5': np.random.rand(1000) * 200,
        'PM10': np.random.rand(1000) * 300,
        'SO2': np.random.rand(1000) * 50,
        'NO2': np.random.rand(1000) * 100,
        'CO': np.random.rand(1000) * 2000,
        'O3': np.random.rand(1000) * 150,
        'TEMP': np.random.rand(1000) * 30,
    })
    
    print(f"\n测试数据形状: {test_df.shape}")
    print(f"初始缺失值: {test_df.isnull().sum().sum()}")
    
    # 测试1: MBOV-High
    print("\n" + "=" * 60)
    print("测试1: MBOV-High (基于高值的缺失)")
    print("=" * 60)
    gen1 = MissingGenerator(
        missing_type='MBOV-High',
        missing_rate=0.2,
        target_columns=['PM2.5', 'PM10', 'SO2'],
        seed=42
    )
    df_mbov_high, metadata1 = gen1.generate(test_df.copy())
    
    # 测试2: MBOV-Low
    print("\n" + "=" * 60)
    print("测试2: MBOV-Low (基于低值的缺失)")
    print("=" * 60)
    gen2 = MissingGenerator(
        missing_type='MBOV-Low',
        missing_rate=0.15,
        target_columns=['NO2', 'CO'],
        seed=42
    )
    df_mbov_low, metadata2 = gen2.generate(test_df.copy())
    
    # 测试3: MBRV
    print("\n" + "=" * 60)
    print("测试3: MBRV (基于相关变量的缺失)")
    print("=" * 60)
    gen3 = MissingGenerator(
        missing_type='MBRV',
        missing_rate=0.2,
        target_columns=['SO2', 'NO2', 'CO'],
        seed=42
    )
    df_mbrv, metadata3 = gen3.generate(
        test_df.copy(),
        driver_column='PM2.5',
        driver_quantile=0.75,
        conditional_prob=0.5
    )
    
    # 测试4: MCAR
    print("\n" + "=" * 60)
    print("测试4: MCAR (完全随机缺失)")
    print("=" * 60)
    gen4 = MissingGenerator(
        missing_type='MCAR',
        missing_rate=0.1,
        seed=42
    )
    df_mcar, metadata4 = gen4.generate(test_df.copy())
    
    # 测试5: SC-MNAR
    print("\n" + "=" * 60)
    print("测试5: SC-MNAR (自删失非随机缺失)")
    print("=" * 60)
    gen5 = MissingGenerator(
        missing_type='SC-MNAR',
        missing_rate=0.2,
        target_columns=['PM2.5', 'NO2'],
        seed=42
    )
    df_sc_mnar, metadata5 = gen5.generate(
        test_df.copy(),
        sharpness=10,
        quantile_as_threshold=0.75
    )

    print("\n所有测试完成!")

