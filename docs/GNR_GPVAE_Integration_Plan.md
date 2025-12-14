# GNR-GPVAE 模型改进实施计划

本计划旨在提供一个清晰、详尽且可执行的步骤指南，用于将GNR模型的“联合建模”思想融入现有的GPVAE代码库，最终打造一个能够处理时序数据中非随机缺失（MNAR）问题的新模型：**GNR-GPVAE**。

---

## 总体策略：继承而非修改

为了保持原始`pypots`库代码的整洁和独立性，我们的核心策略是**继承和扩展，而非直接修改**。我们将创建一个全新的模型文件，在其中定义继承自现有`GPVAE`类的新类，并重写（override）其核心逻辑。

## Step 0: 项目文件结构准备

这是所有修改工作的基础。

1.  **创建新目录**: 在 `src` 文件夹下，创建一个名为 `models` 的新目录（如果尚不存在）。
2.  **创建模型文件**: 在 `src/models/` 目录下，创建一个新的Python文件，命名为 `gnr_gpvae.py`。

这个`gnr_gpvae.py`文件将是我们后续所有编码工作的中心。

---

## Step 1: 构建模型核心 (`_GNR_GPVAE`)

原始`GPVAE`的核心数学逻辑位于 `models/pypots/imputation/gpvae/core.py` 的 `_GPVAE` 类中。我们需要创建一个包含GNR思想的新版本。

1.  **复制模板**: 将 `models/pypots/imputation/gpvae/core.py` 文件的全部内容复制并粘贴到我们新建的 `src/models/gnr_gpvae.py` 文件中。
2.  **重命名核心类**: 将 `_GPVAE` 类重命名为 `_GNR_GPVAE`。
    ```python
    # in src/models/gnr_gpvae.py
    class _GNR_GPVAE(BackboneGPVAE): # or nn.Module depending on original base
        ...
    ```
3.  **修改 `__init__` 方法**: 在初始化函数中，我们需要增加**掩码解码器**和新的超参数`alpha`。

    ```python
    # in _GNR_GPVAE.__init__
    def __init__(self, ..., alpha: float = 1.0): # 在末尾增加alpha参数
        super().__init__(...)
        self.alpha = alpha # 保存alpha值
        
        # 数据解码器保持不变 (self.decoder)
        # self.decoder = Decoder(...)

        # 新增掩码解码器
        # 它的结构可以与数据解码器类似，但输出维度必须等于输入特征维度
        # 最后一层需要加上 Sigmoid 激活函数，以输出(0,1)之间的概率
        self.mask_decoder = nn.Sequential(
            nn.Linear(self.latent_dim, self.decoder_sizes[0]),
            nn.ReLU(),
            # ... 可以添加更多与数据解码器对称的层 ...
            nn.Linear(self.decoder_sizes[-1], self.input_dim),
            nn.Sigmoid() 
        )
    ```

4.  **重写 `forward` 方法**: 这是最关键的一步，我们需要在这里实现GNR的**新版ELBO损失函数**。

    ```python
    # in _GNR_GPVAE.forward
    def forward(self, X, missing_mask):
        # 编码过程保持不变
        q_z_x = self.encoder(X, missing_mask)
        z = q_z_x.rsample(torch.Size([self.M])) # (M, batch_size, latent_dim)
        
        # 并行解码
        p_x_z = self.decoder(z)                 # 数据解码器
        reconstruction = p_x_z.mean             # (M, batch_size, n_steps, n_features)
        
        # 新增: 使用掩码解码器
        mask_recon_probability = self.mask_decoder(z) # (M, batch_size, input_dim)
        # pypots的GPVAE默认n_steps=1，所以input_dim就是n_features
        # 需要确保维度匹配，如果n_steps>1，这里可能需要reshape
        
        # 损失计算
        # 1. 数据重构损失 (保持不变)
        # PyPOTS中已实现为只在观测位置计算MSE
        reconstruction_loss = F.mse_loss(reconstruction.squeeze(2), X.squeeze(1), reduction='none')
        reconstruction_loss = (reconstruction_loss * missing_mask.squeeze(1)).sum()

        # 2. 新增: 掩码重构损失
        # 使用二元交叉熵 (Binary Cross-Entropy)
        # target mask也需要和输出对齐
        mask_loss = F.binary_cross_entropy(mask_recon_probability, missing_mask.squeeze(1), reduction='sum')

        # 3. KL散度 (保持不变)
        # GPVAE的KL散度计算很复杂，直接复用即可
        if self.beta > 0:
            kl_divergence = self.kl_divergence(q_z_x, self.gp_prior)
        else:
            kl_divergence = 0

        # 4. 组合新的ELBO
        # negative_elbo = reconstruction_loss + self.beta * kl_divergence # 这是旧的
        negative_elbo = reconstruction_loss + self.alpha * mask_loss + self.beta * kl_divergence
        
        # 返回结果
        return {
            "loss": negative_elbo,
            "reconstruction": reconstruction,
            "reconstruction_loss": reconstruction_loss,
            "mask_loss": mask_loss, # 可以返回新增的损失项用于监控
            "kl_divergence": kl_divergence,
        }
    ```

---

## Step 2: 创建高层封装 (`GNR_GPVAE`)

现在，我们需要创建一个用户友好的高层类，它将负责调用我们新创建的`_GNR_GPVAE`核心。

1.  **导入必要的模块**: 在 `src/models/gnr_gpvae.py` 文件的**顶部**，我们需要导入原始的`GPVAE`类和一些基类。
    ```python
    # in src/models/gnr_gpvae.py
    from typing import Union, Optional
    import torch
    
    # 导入pypots的GPVAE作为我们的基类
    from models.pypots.imputation.gpvae import GPVAE
    # 导入pypots的其他组件
    from models.pypots.optim.adam import Adam
    from models.pypots.optim.base import Optimizer
    from models.pypots.nn.modules.loss import Criterion
    
    # ... 之前步骤中 _GNR_GPVAE 的代码 ...
    ```

2.  **定义 `GNR_GPVAE` 类**: 这个类应该继承自原始的`GPVAE`，这样可以完美复用所有的数据加载、训练循环、评估、保存等流程。

    ```python
    # in src/models/gnr_gpvae.py (在_GNR_GPVAE类之后)
    class GNR_GPVAE(GPVAE):
        def __init__(
            self,
            n_steps: int,
            n_features: int,
            latent_size: int,
            alpha: float = 1.0, # 新增 alpha 参数
            beta: float = 0.2,
            encoder_sizes: tuple = (64, 64),
            decoder_sizes: tuple = (64, 64),
            # ... 其他所有GPVAE的参数 ...
            epochs: int = 100,
            patience: Optional[int] = None,
            device: Optional[Union[str, torch.device, list]] = None,
            # ... etc.
        ):
            # 调用父类的__init__，但暂时不让它构建模型
            # 我们可以通过一个技巧，先将n_features设为0
            # super().__init__(...)
            
            # 直接调用更底层的父类初始化方法，避免重复构建模型
            # 这是一个更稳妥的技巧
            super(GPVAE, self).__init__(
                training_loss=Criterion,
                validation_metric=Criterion,
                epochs=epochs,
                patience=patience,
                # ... 传递所有BaseNNImputer需要的参数 ...
            )
            
            # 保存所有参数
            self.n_steps = n_steps
            self.n_features = n_features
            self.latent_size = latent_size
            self.alpha = alpha # 保存新参数
            self.beta = beta
            # ... 保存其他所有参数 ...
            
            # 关键: 实例化我们自己的 _GNR_GPVAE 核心
            self.model = _GNR_GPVAE(
                input_dim=self.n_features,
                time_length=self.n_steps,
                latent_dim=self.latent_size,
                encoder_sizes=self.encoder_sizes,
                decoder_sizes=self.decoder_sizes,
                alpha=self.alpha, # 传入alpha
                beta=self.beta,
                # ... 传入_GNR_GPVAE需要的所有参数 ...
            )
            
            self._send_model_to_given_device()
            self._print_model_size()

            # 初始化优化器 (这部分代码可以从原始GPVAE.__init__中借鉴)
            self.optimizer = Adam().init_optimizer(self.model.parameters())
    ```
    *注意: `__init__`的实现可能需要一些技巧来正确地调用父类并替换核心模型，以上提供了一个可靠的思路。*

---

## Step 3: 更新训练脚本

最后一步是使用我们的新模型进行训练。

1.  **复制训练脚本**: 将 `train_gpvae.py` 复制一份，重命名为 `train_gnr_gpvae.py`。
2.  **修改导入**: 在 `train_gnr_gpvae.py` 中，将模型的导入语句从pypots库改为我们自己的文件。
    ```python
    # from models.pypots.imputation import GPVAE # 注释掉旧的
    from src.models.gnr_gpvae import GNR_GPVAE # 导入我们自己的新模型
    ```
3.  **修改模型实例化**:
    *   将 `GPVAE(...)` 修改为 `GNR_GPVAE(...)`。
    *   在参数列表中，加入我们新增的 `alpha` 参数。可以从`alpha=1.0`开始尝试。
    *   根据之前的实验，将`beta`值设置为表现最好的`0.25`。

    ```python
    # in train_gnr_gpvae.py
    # ...
    # 3. --- 模型初始化 ---
    print("开始初始化GNR-GPVAE模型...")
    gnr_gpvae = GNR_GPVAE(
        n_steps=train_set_pypots["X"].shape[1],
        n_features=n_features,
        latent_size=n_features*2,
        alpha=1.0,  # ！！！新增alpha参数！！！
        beta=0.25, # 使用调优后的beta值
        encoder_sizes=(64, 128),
        decoder_sizes=(128, 64),
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        patience=PATIENCE,
        device=DEVICE
    )
    print("模型初始化完成。")
    # ... 后续的 .fit() 和 .impute() 调用保持不变
    ```

---

## Step 4: 实验、调优与验证

至此，所有的代码修改工作已经完成。接下来的步骤就是科学研究的核心：

1.  **运行**: 执行 `python train_gnr_gpvae.py`，观察训练过程。特别关注终端输出的loss，确保它在正常下降。您也可以在`_GNR_GPVAE`的返回字典中增加`mask_loss`项，并在训练循环中打印它，以监控掩码重构任务的学习情况。
2.  **调优**:
    *   **`alpha`**: 这是新引入的最关键的超参数。可以尝试不同的值，例如 `[0.1, 0.5, 1.0, 5.0, 10.0]`，观察哪一个值能在测试集上得到最低的MAE/MSE。
    *   **`beta`**: 在引入`alpha`后，`beta`的最优值可能也会发生变化，需要与`alpha`协同调整。
3.  **比较**: 将GNR-GPVAE在最优`alpha`和`beta`下的测试结果，与我们之前得到的GPVAE基线模型的最佳结果（`beta=0.25`）进行严格比较。如果新模型的MAE/MSE显著降低，就证明了我们改进的成功。

遵循以上计划，您将能系统、严谨地完成从理论到代码的转化，并最终得到一个强大的、为解决时序MNAR问题量身定制的新模型。








