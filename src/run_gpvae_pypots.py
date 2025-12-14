import numpy as np
import pandas as pd
from pypots.imputation import GPVAE

# 导入您项目中的数据加载工具
# 我们假设此脚本将位于 src/ 目录中，因此可以直接导入
from utils.data_manager import DataManager

def create_sequences(data: pd.DataFrame, sequence_length: int):
    """
    将2D时间序列数据转换为3D序列数据，以适应PyPOTS模型输入。

    Parameters:
    -----------
    data : pd.DataFrame
        输入的2D数据，行为时间步，列为特征。
    sequence_length : int
        每个样本的序列长度（时间步数）。

    Returns:
    --------
    np.ndarray
        转换后的3D数据，形状为 (n_samples, sequence_length, n_features)。
    """
    n_features = data.shape[1]
    # 使用 NumPy 的 stride_tricks 可以高效地创建滑动窗口，但为了清晰易懂，我们这里使用循环
    sequences = []
    for i in range(len(data) - sequence_length + 1):
        sequences.append(data.iloc[i:i+sequence_length].values)
    
    return np.array(sequences)


if __name__ == "__main__":
    # --- 1. 配置您的实验参数 ---
    # 您可以在这里修改为您想要测试的数据集和缺失类型
    DATASET_NAME = "PRSA"          # 数据集名称，例如 'PRSA'
    MISSING_TYPE = "MBOV-High"     # 缺失类型，例如 'MBOV-High', 'MCAR' 等
    MISSING_RATE = 0.2             # 缺失率，例如 0.1, 0.2, 0.3

    # --- 模型和数据处理参数 ---
    SEQUENCE_LENGTH = 24  # 定义每个样本的时间序列长度（例如，24小时）
    LATENT_SIZE = 64      # GP-VAE 模型的隐变量维度
    N_EPOCHS = 10         # 训练轮数，为了快速看到结果，可以先设小一点

    # --- 2. 加载数据 ---
    print("🚀 开始加载数据...")
    data_manager = DataManager(base_dir="Data/processed") # 注意这里的路径
    
    try:
        train_df, val_df, test_df_missing, _, metadata = data_manager.load_dataset(
            dataset_name=DATASET_NAME,
            missing_type=MISSING_TYPE,
            missing_rate=MISSING_RATE
        )
        print("✅ 数据加载成功！")
        print(f"训练集大小: {train_df.shape}")
        print(f"测试集（含缺失）大小: {test_df_missing.shape}")

    except FileNotFoundError as e:
        print(f"❌ 数据加载失败: {e}")
        print("请检查上面的 DATASET_NAME, MISSING_TYPE, MISSING_RATE 是否正确配置。")
        exit()

    # --- 3. 准备模型输入数据 ---
    # PyPOTS 模型需要 (样本数, 时间步长, 特征数) 的3D输入
    # 我们使用滑动窗口的方式从2D数据中创建3D序列数据
    print("\n🔄 正在将数据转换为模型输入格式 (3D)...")
    
    # 训练数据应该是完整的，不含缺失值。我们使用 train_df 作为训练数据。
    # PyPOTS 的 GP-VAE 在训练时可以处理含有缺失值的数据，所以我们直接使用原始的 train_df
    train_data_3d = create_sequences(train_df, SEQUENCE_LENGTH)
    
    # 测试数据是我们想要进行插补的数据
    test_data_3d_missing = create_sequences(test_df_missing, SEQUENCE_LENGTH)
    
    n_steps = train_data_3d.shape[1]
    n_features = train_data_3d.shape[2]
    
    print(f"✅ 数据准备完成！")
    print(f"训练数据形状: {train_data_3d.shape}")
    print(f"测试数据形状: {test_data_3d_missing.shape}")

    # --- 4. 初始化并训练 GP-VAE 模型 ---
    print("\n🧠 初始化并训练 GP-VAE 模型...")
    
    gpvae = GPVAE(
        n_steps=n_steps,
        n_features=n_features,
        latent_size=LATENT_SIZE,
        epochs=N_EPOCHS,

        # device="cuda:0", 
    )

    # 训练模型。PyPOTS 会自动处理数据中的 NaN 值。
    # fit 方法的输入应该是字典格式
    gpvae.fit({"X": train_data_3d})
    
    print("✅ 模型训练完成！")

    # --- 5. 执行插补 ---
    print("\n✨ 正在对测试集执行插补...")
    
    # 对含有缺失值的测试集进行插补，输入同样需要是字典格式
    imputation_dict = gpvae.impute({"X": test_data_3d_missing})
    
    # impute方法返回的是一个字典，我们需要从中提取插补结果
    imputed_data_3d = imputation_dict["imputation"]
    
    print("✅ 插补完成！")
    print(f"插补后的数据形状: {imputed_data_3d.shape}")

    # --- 6. 保存结果 ---
    # 您可以将插补后的numpy数组直接保存，以备后续评估
    output_dir = "results/imputation"
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    output_filename = f"{DATASET_NAME}_{MISSING_TYPE}_{int(MISSING_RATE*100)}.npy"
    output_path = os.path.join(output_dir, output_filename)
    
    np.save(output_path, imputed_data_3d)
    
    print(f"\n🎉 插补结果已成功保存到: {output_path}")
    print("您可以编写新的脚本来加载这个 .npy 文件，并与原始完整数据进行比较，以计算 MAE/MSE 等评估指标。")
