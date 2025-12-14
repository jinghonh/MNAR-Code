# 14、MNAR感知对抗网络(MAAN)实施方案

本文档旨在为 GNR-GPVAE 模型引入“MNAR感知对抗网络”（MNAR-Aware Adversarial Network, MAAN）提供一份详尽、具体、可执行的、完全独立的实施方案。

---

## 1. 判别器的设计与集成 (核心模块实现)

本方案的核心创新在于设计一个能感知MNAR机制的判别器。

### 1.1. 在 `layers.py` 中实现“MNAR感知”判别器

我们将在 `models/pypots/nn/modules/gnrgpvae/layers.py` 文件中，与编码器、解码器并列地实现判别器。

- **命名**: `GNRGPVAEDiscriminator`
- **架构**: 采用一个 1D-CNN + FCN (全连接网络) 的结构。
- **参数 (`__init__`)**:
    - `input_dim`: **拼接后**的特征维度。如果原始特征为`n_features`，那么拼接`[数据, 掩码, 掩码预测]`后，`input_dim`应为`n_features * 3`。
    - `hidden_sizes`: 一个元组，定义全连接层的网络结构，例如 `(128, 64)`。
    - `conv_kernel_size`: CNN的卷积核大小，例如 `7`。
- **输入 (`forward`)**:
    - `x`: 完整的时序数据（真实的或插补后的）。
    - `missing_mask`: 缺失掩码。
    - `mask_prediction`: 来自掩码解码器的输出，代表模型对MNAR机制的理解。
- **输出 (`forward`)**:
    - 一个代表“真实性”的概率矩阵，形状与输入`x`相同。
- **实现思路**:
    ```python
    # 在 GNRGPVAEDiscriminator 的 forward 方法中
    # 步骤1: 拼接输入，让判别器具备MNAR感知能力
    combined_input = torch.cat([x, missing_mask, mask_prediction], dim=-1)

    # 步骤2: 正常通过CNN和FCN提取特征并输出概率
    features = self.cnn(combined_input)
    logits = self.fcn(features)
    probabilities = torch.sigmoid(logits)

    # 步骤3: 保持“聚焦”机制，让损失只作用于插补位置
    focused_probabilities = probabilities * (1 - missing_mask)
    return focused_probabilities
    ```

### 1.2. 在 `backbone.py` 中集成与调用

我们将在 `models/pypots/nn/modules/gnrgpvae/backbone.py` 的 `BackboneGNRGPVAE` 类中集成和使用这个判别器。

1.  **导入与实例化**:
    - 从 `.layers` 导入 `GNRGPVAEDiscriminator`。
    - 在 `__init__` 中实例化`self.discriminator`，注意传入正确的`input_dim` (`n_features * 3`)。
    - 新增超参数 `gamma` 用于控制对抗损失的权重。

2.  **修改 `forward` 方法**:
    - `forward` 方法签名需增加输入 `X_ori` (来自数据集的完整数据)。
    - 内部流程:
        a. 执行原VAE流程，得到数据重建`reconstruction`和**掩码预测`mask_prediction`**。
        b. **调用判别器**:
           - **假样本判断**: `d_fake_probs = self.discriminator(reconstruction, missing_mask, mask_prediction)`
           - **真样本判断**: `d_real_probs = self.discriminator(X_ori, missing_mask, mask_prediction)`
        c. **计算对抗性损失**:
           - **判别器损失 (`loss_d`)**: 目标是让`d_real_probs`趋近于1，`d_fake_probs`趋近于0。
             ```python
             loss_d_real = F.binary_cross_entropy(d_real_probs, torch.ones_like(d_real_probs), reduction='none')
             loss_d_fake = F.binary_cross_entropy(d_fake_probs, torch.zeros_like(d_fake_probs), reduction='none')
             loss_d = ((loss_d_real + loss_d_fake) * (1 - missing_mask)).mean()
             ```
           - **生成器对抗损失 (`loss_g`)**: 目标是让`d_fake_probs`趋近于1。
             ```python
             loss_g_adv = F.binary_cross_entropy(d_fake_probs, torch.ones_like(d_fake_probs), reduction='none')
             loss_g_adv = (loss_g_adv * (1 - missing_mask)).mean()
             ```
        d. **返回所有损失**: `forward` 方法最终返回一个包含所有损失的字典。
           ```python
           return {
               "vae_loss": ...,
               "mask_loss": ...,
               "loss_d": loss_d,
               "loss_g": loss_g_adv
           }
           ```

---

## 2. 样本对的构建与数据流 (数据链路打通)

此部分负责将对抗训练所需的数据，从顶层一直传递到核心计算层。

- **最合适的实现位置**: `models/pypots/imputation/gnrgpvae/core.py`，它是连接数据加载器和底层神经网络的桥梁。
- **具体实施**:
    1.  **数据源**: `pypots`的数据加载机制已经将`"X_ori"`（完整数据）加载到了`train_set_pypots`字典中。
    2.  **`core.py` (`GNRGPVAE_Core`) 的 `forward` 方法修改**:
        -   此方法的输入是一个名为`inputs`的字典。我们需要从中解析出所有必需的数据。
        -   将`X`（缺失数据）、`X_ori`（完整数据）、和`missing_mask`（掩码）这**三者**全部作为参数，传递给`self.backbone`的`forward`方法。
        ```python
        # 在 GNRGPVAE_Core 的 forward 方法中
        def forward(self, inputs: dict, calc_criterion: bool = False) -> dict:
            X = inputs["X"]
            X_ori = inputs["X_ori"]
            missing_mask = inputs["missing_mask"]
            
            losses = self.backbone(X, X_ori, missing_mask)
            return losses
        ```
    3.  **`backbone.py` 的 `forward` 方法签名修改**:
        -   `BackboneGNRGPVAE`的`forward`方法签名需相应更新为 `forward(self, X, X_ori, missing_mask)`。

---

## 3. 端到端训练流程的改造 (双优化器与交替训练)

此部分是实现GAN训练的关键，需要对顶层训练逻辑进行改造。

- **最合适的实现位置**: `models/pypots/imputation/gnrgpvae/model.py`。我们需要在这里**重写（override）**`pypots`基类中的`_train_model`方法。
- **具体实施**:
    1.  **在 `_build_model` 方法中创建双优化器**:
        -   在`GNRGPVAE`类的此方法中，除了创建`self.model`，还需创建两个独立的优化器。
        ```python
        # 在 GNRGPVAE 的 _build_model 方法中
        # ... 原有的创建 self.model 的代码 ...

        # 优化器G (Generator): 负责更新除判别器外的所有GNR-GPVAE参数
        params_g = list(self.model.backbone.data_encoder.parameters()) + \
                   list(self.model.backbone.data_decoder.parameters()) + \
                   list(self.model.backbone.mask_decoder.parameters())
        self.optimizer_g = torch.optim.Adam(params_g, lr=self.lr)

        # 优化器D (Discriminator): 只负责更新判别器的参数
        self.optimizer_d = torch.optim.Adam(self.model.backbone.discriminator.parameters(), lr=self.lr)
        ```

    2.  **重写 `_train_model` 方法**:
        -   在`GNRGPVAE`类中，定义一个全新的`_train_model`方法，以覆盖基类中的同名方法。
        -   此方法将包含完整的训练循环，其核心是交替更新的逻辑。
        ```python
        # 在 GNRGPVAE 类中新增/重写此方法
        def _train_model(self, train_loader, val_loader=None):
            # ... 此处省略epoch循环, 早停变量初始化等样板代码 ...

            for epoch in range(self.epochs):
                self.model.train()
                for batch in train_loader:
                    losses = self.model(batch)
                    vae_loss = losses["vae_loss"]
                    mask_loss = losses["mask_loss"]
                    loss_d = losses["loss_d"]
                    loss_g_adv = losses["loss_g"]

                    # --- 步骤 1: 训练判别器 ---
                    self.optimizer_d.zero_grad()
                    loss_d.backward(retain_graph=True) # retain_graph=True 是必须的，因为计算图需要被后续生成器训练复用
                    self.optimizer_d.step()

                    # --- 步骤 2: 训练生成器 (GNR-GPVAE) ---
                    self.optimizer_g.zero_grad()
                    total_loss_g = vae_loss + self.alpha * mask_loss + self.gamma * loss_g_adv
                    total_loss_g.backward()
                    self.optimizer_g.step()
                
                # ... 此处省略验证、日志记录、早停判断、模型保存等样板代码 ...
        ```
