# 14、MNAR感知对抗网络(MAAN)实施方案 - 最终版

本文档旨在为 GNR-GPVAE 模型引入“MNAR感知对抗网络”（MAAN）提供一份**最终的、完全独立的、详尽具体的**实施方案。本方案已结合对`pypots`基类代码的深入分析，确保了方案的准确性和可执行性。

---

## 1. 判别器的设计与集成 (核心模块实现)

- **位置**: `models/pypots/nn/modules/gnrgpvae/layers.py`
- **内容**: 实现`GNRGPVAEDiscriminator`类。
- **关键点**:
    - `__init__`接收`n_features`，内部计算拼接后的维度`n_features * 3`。
    - `forward`方法接收`x`, `missing_mask`, `mask_prediction`，将三者拼接后送入网络，输出结果再乘以`(1 - missing_mask)`以实现“聚焦”。

## 2. 核心计算图的改造 (`backbone.py`)

- **位置**: `models/pypots/nn/modules/gnrgpvae/backbone.py`
- **内容**: 在`BackboneGNRGPVAE`中集成判别器。
- **关键点**:
    - `__init__`中新增`gamma`和判别器结构超参数，并实例化`self.discriminator`。
    - `forward`方法签名更新为`forward(self, X, X_ori, missing_mask)`。
    - `forward`方法内部实现对抗逻辑，计算`loss_d`和`loss_g_adv`。
    - `forward`方法最终返回一个包含所有损失组件的字典，例如`{"loss": loss_g_total, "loss_d": loss_d, ...}`。

## 3. 数据链路的贯通 (`core.py`)

- **位置**: `models/pypots/imputation/gnrgpvae/core.py`
- **内容**: 改造`GNRGPVAE_Core`的`forward`方法。
- **关键点**:
    - `forward` 通过 `calc_criterion` 区分训练/推理：训练/验证阶段需要 `X`, `X_ori`, `missing_mask`，用于 `self.backbone` 计算包含 `loss`、`loss_d`、`loss_g_adv` 等的字典；推理阶段只保留 `X` 与 `missing_mask`，调用 `backbone.impute` 返回 `imputation` 和 `reconstruction`。
    - 训练阶段的结果字典里只保留 `{"loss": {...}}`，以便 `_train_model` 按照 `loss_d`/`loss` 处理；推理阶段则输出 `{"imputation": ..., "reconstruction": ...}` 供 `BaseNNImputer.predict()` 采集。

---

## 4. 端到端训练流程的最终改造 (`model.py`)

此部分是整个方案的“总装”，我们将用我们自定义的对抗训练流程，替换掉`pypots`基类中的默认流程。

### 4.1. 打通全部超参数

- **位置**: `models/pypots/imputation/gnrgpvae/model.py`
- **内容**: 修改`GNRGPVAE`类的`__init__`方法。
- **关键点**:
    - 在`__init__`中新增`latent_dim`（兼容旧的`latent_size`）、`lr`、`gamma`、`discriminator_hidden_sizes`、`discriminator_conv_kernel_size`等超参数，并将其保存在实例属性（例如 `self.lr`, `self.lr_scheduler_step_size`, `self.lr_scheduler_gamma`）中，确保依赖的 `_build_model` 可以直接访问。
    - 保持 `super().__init__(...)` 原有的批量/训练配置参数，使基础类的行为（early stopping、tensorboard、设备设置）保持一致。

### 4.2. 创建双优化器与双学习率调度器

- **位置**: `models/pypots/imputation/gnrgpvae/model.py`
- **内容**: 修改`GNRGPVAE`类的`_build_model`方法。
- **关键点**:
    1.  **双优化器**: 在 `self.model` 实例化并发送到设备后，使用原生 `torch.optim.Adam` 分别构造 G 与 D 优化器，所有生成器参数（`data_encoder`/`data_decoder`/`mask_decoder`）归 `optimizer_g`，判别器参数归 `optimizer_d`，学习率直接由 `self.lr` 控制。
    2.  **双学习率调度器**: 为两个优化器分别创建 `StepLR`，其 `step_size`、`gamma` 由 `self.lr_scheduler_step_size` 与 `self.lr_scheduler_gamma` 控制，使训练过程中 G/D 能同步衰减学习率，`_train_model` 末尾会分别 `.step()`。

### 4.3. 重写`_train_model`方法以实现交替训练

- **位置**: `models/pypots/imputation/gnrgpvae/model.py`
- **内容**: 在`GNRGPVAE`类中新增`_train_model`方法。
- **实施策略**:
    1.  **完整复制**: 从`models/pypots/base.py`中，**完整地复制**`_train_model`方法的全部源代码。
    2.  **粘贴**: 将代码粘贴到`GNRGPVAE`类中。
    3.  **精准修改**:
        - **修改训练循环**: 找到`for idx, data in enumerate(train_dataloader):`循环，将其内部的核心训练逻辑进行替换。
          **原始逻辑**:
          ```python
          # self.optimizer.zero_grad()
          # results = self.model(inputs, calc_criterion=True)
          # loss = results["loss"].sum()
          # loss.backward()
          # self.optimizer.step()
          # epoch_train_loss_collector.append(loss.item())
          ```
          **替换为**:
          ```python
          # --- START OF MODIFICATION ---
          with autocast(enabled=self.amp_enabled):
              results = self.model(inputs, calc_criterion=True)
              losses = results["loss"]
              loss_d = losses["loss_d"]
              loss_g = losses["loss"]

          self.optimizer_d.zero_grad()
          loss_d.backward(retain_graph=True)
          self.optimizer_d.step()

          self.optimizer_g.zero_grad()
          loss_g.backward()
          self.optimizer_g.step()

          epoch_train_loss_collector.append(loss_g.item())
          # --- END OF MODIFICATION ---
          ```
        - **修改学习率调度**: 在`epoch`循环的末尾（`break`语句之前），新增对两个调度器的调用。
          ```python
          # ... 早停判断代码之后 ...
          if hasattr(self, "lr_scheduler_g") and self.lr_scheduler_g is not None:
              self.lr_scheduler_g.step()
          if hasattr(self, "lr_scheduler_d") and self.lr_scheduler_d is not None:
              self.lr_scheduler_d.step()
          
          if self.patience == 0:
              ...
          ```
        - **移除`self.optimizer`**: 由于我们不再使用单一的`self.optimizer`，需要确保所有对它的引用都被移除或替换。

这份最终版的文档，为我们接下来的编码工作提供了最全面、最准确的指引。

