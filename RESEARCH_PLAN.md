# 时间序列数据插补研究课题规划

## 1. 课题可行性评估

**结论：你的课题不仅可行，而且具有很高的研究价值和成功潜力。**

-   **研究问题的重要性**：MNAR（非随机缺失）是现实世界中最复杂但最常见的缺失类型之一，尤其是在环境监测、医疗健康等领域。传感器可能因为超过某个阈值而失灵（例如高污染时段），或者病人可能因为病情恶化而无法进行某些检查。有效处理MNAR数据是时序分析领域的一个前沿和难点，因此研究意义重大。
-   **数据基础**：你已经拥有处理好的PRSA空气质量数据集，并且有生成不同类型缺失数据的代码基础。这为你快速进行实验验证提供了极大的便利。空气质量数据（如PM2.5）是典型的存在MNAR模式的数据，例如在重污染天气，监测设备可能更容易出现故障或数据异常。
-   **技术路线**：你计划从GP-VAE入手，并针对MNAR进行改进，这是一个非常好的切入点。GP-VAE结合了高斯过程的强大时序建模能力和VAE的灵活表征学习能力，为概率插补提供了坚实的理论基础。针对MNAR机制对模型进行改进，是目前该领域的主流创新方向之一。
-   **前期积累**：你之前的`VSTAI-Net`研究中已经接触了变分推断和不确定性量化，这与VAE的核心思想一致，你的知识储备足以支撑这个新课题。

总而言之，这个课题的目标明确、基础扎实、方向前沿，完全可以构成一个独立、完整且具有创新性的研究生课题。

## 2. 详细工作步骤与思路梳理

你提出的“先用GP-VAE跑通，再进行改进”的想法非常可行，这是做研究最高效、最稳妥的方式：**先复现基线，再进行创新**。下面为你梳理一个更详细的工作流程。

**课题总览：基于变分推理的非随机缺失(MNAR)时序数据插补模型研究**

### 第一阶段：基线模型复现与环境准备 (预计 2-3 周)

1.  **文献精读**：深入阅读`docs/references`里的文献，特别是关于MNAR机理建模、VAE/GAN在插补中应用的文章。同时，重点精读GP-VAE的原始论文，彻底理解其原理。
2.  **环境搭建**：确认`requirements.txt`包含所有必要库（如PyTorch, Pyro/PyTorch Lightning, scikit-learn, Optuna等）。
3.  **基线实现**：寻找一个可靠的GP-VAE开源实现，或者根据论文自己动手实现一个简化版。
4.  **初步实验**：
    -   **数据**：使用项目中已有的`Data/processed/PRSA/MBOV-High_20`或`MBRV_30`数据集，它们是MNAR的良好近似。
    -   **目标**：将数据输入GP-VAE模型，完成一次完整的训练-验证-测试流程。目的不在于追求多高的精度，而在于**跑通流程，建立性能基准**。
    -   **验证**：记录下基线模型在这些数据集上的MAE, MSE等指标，作为后续改进的对比标准。

### 第二阶段：MNAR机理建模与数据生成 (预计 2-3 周)

1.  **MNAR建模**：目前项目中的缺失生成方式（如MBOV）是启发式的。为了让研究更严谨，需要引入更经典的MNAR生成范式。最常用的是**自删失（self-censoring）MNAR**，即值的缺失概率与值本身相关。
    -   **实现**：修改`src/missing_generation/missing_generator.py`，增加一个新的生成函数。例如，定义一个logistic函数，让一个变量`x`在`t`时刻的缺失概率`p_missing`依赖于`x_t`的值：`p_missing(x_t) = sigmoid(a * x_t + b)`。`a`和`b`可以控制缺失与值的相关强度和基础缺失率。
2.  **生成新数据**：利用新的生成函数，在完整的PRSA数据上生成多组不同缺失率（例如20%, 40%, 60%）和不同MNAR强度（不同`a`值）的数据集，为后续模型鲁棒性测试做准备。

### 第三阶段：模型创新与开发 (预计 4-6 周)

这是课题的核心，详见下一节的模型方案建议。

### 第四阶段：实验验证与分析 (预计 3-4 周)

1.  **对比实验**：
    -   **模型**：将你新开发的模型与以下模型进行全面对比：
        -   你的GP-VAE基线。
        -   经典的统计方法（如MICE）。
        -   其他SOTA深度学习模型（如BRITS, SAITS, CSDI）。可以利用`PyPOTS`库来快速实现这些对比。
        -   甚至可以与你之前的`VSTAI-Net`进行对比，分析不同模型在不同场景下的优劣。
    -   **数据**：在第二阶段生成的所有MNAR数据集上进行测试。
2.  **消融实验**：系统性地移除你模型中的创新模块，验证每个模块的有效性和贡献度。例如，如果你的模型包含了一个独立的“缺失模式推断模块”，就把它去掉，看看性能下降了多少。
3.  **结果可视化与分析**：
    -   绘制插补结果对比图（真实值 vs. 插补值）。
    -   绘制不同缺失率下的性能变化曲线图。
    -   如果你模型能量化不确定性，绘制置信区间图。

### 第五阶段：论文撰写 (预计 4周+)

将以上所有工作整理成一篇高质量的学术论文。

## 3. 可行的插补模型方案建议

**核心思想**：对于MNAR问题，模型不仅要学习数据的分布 `p(X)`，更要学习数据与缺失掩码的联合分布 `p(X, M)`。一个成功的MNAR插补模型必须以某种方式**将缺失的模式(Mask)信息融入到数据生成过程**中。

**基线模型**：GP-VAE。它通过高斯过程先验，很好地刻画了时序数据的动态性，其隐变量`z`捕捉了时序的潜在状态。

**创新方向：开发一个“双路编码-融合解码”的MNAR-GP-VAE模型**

这个模型的核心是解耦地学习**数据本身的动态性**和**缺失模式的内在逻辑**，然后在生成数据时将两者信息融合。

### 模型架构：

1.  **双路编码器 (Dual Encoders)**：
    -   **数据编码器 (Data Encoder)**：与标准的GP-VAE类似，这是一个RNN（如GRU），输入观测到的数据`X_obs`，输出用于推断数据潜在状态`z_x`的参数（均值和方差）。`z_x`依然遵循高斯过程先验，负责捕捉时序动态。
    -   **掩码编码器 (Mask Encoder)**：这是**第一个创新点**。新增一个独立的RNN编码器，输入是缺失掩码矩阵`M`（甚至可以是`X_obs`和`M`的拼接）。它的任务是学习缺失模式本身的时序特征，并输出另一个潜在变量`z_m`的参数。`z_m`可以服从简单的高斯分布，它编码了“为什么这里会缺失”的信息。

2.  **融合解码器 (Fused Decoder)**：
    -   这是**第二个创新点**。标准的GP-VAE解码器从`z_x`重构数据。在这里，我们将`z_x`和`z_m`进行融合（例如通过拼接或Attention机制），然后将融合后的向量输入到解码器（一个RNN或MLP）中，来重构完整的数据`X_recon`。
    -   **原理**：通过这种方式，数据的生成过程 `p(X | z_x, z_m)` 同时被“数据应该是什么样”（来自`z_x`）和“数据为什么会缺失”（来自`z_m`）两种信息所指导，从而能更好地处理MNAR。例如，如果`z_m`表明这是一个“因数值过高而缺失”的模式，解码器在重构时就会倾向于生成一个较高的数值。

3.  **辅助的掩码重构任务 (Auxiliary Mask Reconstruction)**：
    -   为了让掩码编码器更有效地学习缺失模式，我们可以增加一个辅助任务：让`z_m`去重构原始的掩码`M`。这可以看作是一种多任务学习，强迫`z_m`成为一个关于缺失模式的有效表征。

4.  **新的损失函数 (New Loss Function)**：
    -   模型的总损失函数（ELBO）将由以下几部分构成：
        -   **数据重构损失**：`X_obs`和`X_recon`在观测位置的差异。
        -   **掩码重构损失**：`M`和从`z_m`重构出的`M_recon`的差异（例如使用二元交叉熵）。
        -   **KL散度(z_x)**：`z_x`的后验分布与GP先验的KL散度，同GP-VAE。
        -   **KL散度(z_m)**：`z_m`的后验分布与标准高斯先验的KL散度。

### 为什么这个方案具有创新性和可行性？

-   **创新性**：它没有简单地把掩码作为输入特征，而是通过独立的编码器和潜在变量`z_m`，明确地对缺失机制进行建模和解耦。这种结构化的表征学习比简单的端到端模型有更好的解释性和效果。它是在强大的GP-VAE框架内对MNAR问题进行的有针对性的结构性改进，创新点清晰。
-   **可行性**：该方案的每个模块（RNN, VAE, GP）都是成熟的技术。你对VAE已有了解，实现这个模型的难度是可控的。它为你提供了多个可以进行消融实验的模块（掩码编码器、融合策略、掩码重构任务），工作量饱满。
-   **独特性**：这个方案与`docs/references`中的孪生自编码器（SAEI）等方法不同。SAEI侧重于通过度量学习来匹配数据分布，而我们的方案侧重于通过结构化的双路潜在变量模型来显式解耦和建模MNAR机制，是从另一个角度解决问题。

---
希望这份详细的规划能对你的研究工作提供有力的支持。祝你课题顺利！

## 📚 当前研究课题分析 (更新于 2025-11-04)

本节内容是针对当前研究课题（课题三：基于GP-VAE的MNAR插补模型）的详细分析，旨在指导后续的数据处理和模型复现工作。

### 1. 数据处理工作分析

#### 1.1. 已完成的数据集生成情况

根据对 `Data/processed/PRSA` 目录的检查，当前项目已经生成了以下数据集：

-   **`complete/`**: 经过预处理（清洗、标准化）但**无人为制造缺失**的完整数据集。这是所有缺失数据生成的基础。
-   **`MCAR_20/`**: 20% 缺失率的**完全随机缺失**数据集，通常用于对比实验。
-   **`MBOV-High_10/`**, **`MBOV-High_20/`**: 10%和20%缺失率的**高值缺失**数据集。这是一种MNAR机制，即变量的数值越高，其缺失的概率越大。
-   **`MBOV-Low_20/`**: 20%缺失率的**低值缺失**数据集。这也是一种MNAR机制。
-   **`MBRV_30/`**: 30%缺失率的**基于相关变量的缺失**数据集。这同样是MNAR机制，即一个变量的缺失与另一个相关变量的值有关。

**总结**: 项目在生成MNAR数据集方面已经有了很好的基础，覆盖了多种启发式的MNAR场景。

#### 1.2. 缺失生成代码分析 (`src/missing_generation/missing_generator.py`)

该脚本实现了一个 `MissingGenerator` 类，能够生成多种缺失类型：

-   `_generate_mbov_high/low`: 通过选取数据中最大/最小的 `k` 个值，并从中随机抽样来制造缺失。这是一种**硬阈值**的MNAR模拟，逻辑清晰。
-   `_generate_mbrv`: 当一个“驱动变量”（如PM2.5）超过某个分位数阈值时，以一定概率让其他目标变量缺失。
-   `_generate_mcar`: 完全随机抽样并置为缺失。

**评价**: 当前的代码实现非常规范，足以支撑初步的MNAR插补实验。

#### 1.3. 后续工作建议

尽管当前的数据生成工作很扎实，但为了使研究更具深度和严谨性，可以进行以下补充工作：

1.  **实现概率性的MNAR生成机制**:
    -   **动机**: 当前的MBOV是基于排序和阈值的，是一种确定性的“候选池”。学术研究中更常用的是**概率性**的自删失（self-censoring）MNAR，即缺失概率平滑地依赖于值本身。
    -   **建议**: 在 `missing_generator.py` 中新增一个方法，例如 `_generate_self_censoring_mnar`。该方法可以利用`sigmoid`函数来定义缺失概率 `p(missing | x) = sigmoid(a * (x - b))`，其中 `x` 是归一化后的值，`a` 控制缺失与值的相关强度（陡峭程度），`b` 控制缺失发生的阈值中心。
2.  **生成更多样化的数据集**:
    -   利用新实现的概率性MNAR生成器，创建更多样化的数据集。例如，可以系统性地改变参数`a`来模拟不同强度的MNAR机制，并测试模型的鲁棒性。
    -   生成更高缺失率的数据集（如40%, 60%），以检验模型在极端情况下的性能。

### 2. GP-VAE模型复现可行性分析

#### 2.1. 模型代码分析 (`GP-VAE-master/`)

通过分析`GP-VAE-master`目录下的源代码，特别是 `lib/models.py` 和 `train.py`，可以得出以下结论：

-   **模型核心**: `GP_VAE` 类继承自 `HI_VAE`，其核心创新在于使用高斯过程（GP）作为先验来代替标准VAE中的标准正态分布先验。这是通过构建各种核函数（RBF, Matern, Cauchy等）的协方差矩阵实现的。
-   **编码器**: 为了与GP先验匹配（GP作用于时间维度），其编码器（`JointEncoder` 或 `BandedJointEncoder`）使用了1D卷积网络来处理时间序列，并输出每个潜变量在所有时间步上的均值和（带状）协方差。
-   **解码器**: 解码器是一个标准的前馈网络，将从GP先验中采样得到的`z`重构回原始数据维度。
-   **框架**: 该项目使用**TensorFlow 1.x** (Eager Execution enabled) 实现。

**结论**: 该代码实现与GP-VAE论文中的描述高度一致，质量可靠，结构清晰。你的思路——**先用此代码复现基线，再在其上进行改进——是完全可行的**。该代码的模块化设计（例如，可以方便地替换`encoder`和`decoder`）也为后续的二次开发提供了便利。

#### 2.2. 所需数据格式分析

分析 `train.py` 的数据加载部分 (L148-L185)，可以明确GP-VAE模型所需的数据格式：

-   **文件格式**: `.npz` (Numpy compressed format)。
-   **数据结构**: 文件中需要包含多个`key-value`对的数组。对于插补任务，最关键的三个数组是：
    -   `x_train_miss`: 带有缺失值（通常用0填充）的训练数据。
    -   `m_train_miss`: 缺失掩码矩阵（mask），与`x_train_miss`形状相同。**值为1表示缺失，值为0表示观测到**。
    -   `x_train_full`: 完整的、无缺失的原始数据，用于计算评估指标。
-   **数据维度/形状**: 所有数据数组都应为3D的Numpy Array，形状为 `(num_samples, time_length, num_features)`。
    -   `num_samples`: 样本数量。
    -   `time_length`: 每个样本的时间序列长度。
    -   `num_features`: 变量（特征）的数量。

#### 2.3. 数据格式转换方案

当前项目 `Data/processed/` 下的数据格式（Pandas DataFrame, CSV文件）与GP-VAE模型所需的格式（Numpy Array, .npz文件）**不匹配**。因此，需要一个数据转换步骤。

**当前数据格式**:
-   一个大的CSV文件，包含 `datetime` 和 `source` (站点) 列。
-   缺失值用**空字符串或`NaN`**表示。
-   数据未经reshape，是一个长表格 `(总观测数, 特征数)`。

**转换步骤建议**:

我建议在`src/preprocessing/`目录下创建一个新的脚本，例如 `prepare_gp_vae_data.py`，来执行以下转换流程：

1.  **加载数据**:
    -   读取`Data/processed/PRSA/{MissingType}_{Rate}/train.csv` (以及 `val.csv`, `test.csv`)。
    -   同时读取`Data/processed/PRSA/complete/train.csv`作为`full_data`。
2.  **数据塑形 (Reshape)**:
    -   当前数据是多个站点拼接的。需要将其转换为 `(num_samples, time_length, num_features)` 的格式。
    -   这需要确定一个合适的`time_length`（例如，按天或按周分割，假设`time_length=24`小时）。
    -   你需要遍历每个站点(`source`)的数据，将其按`time_length`切分成多个样本。例如，一个站点有2400小时的数据，可以切分成100个样本，每个样本长度为24。
3.  **生成Numpy数组**:
    -   **`x_miss`**: 从加载的缺失数据DataFrame中提取数值列，填充`NaN`为0，然后reshape。
    -   **`m_miss` (Mask)**: 创建一个与`x_miss`同样形状的数组。在原始缺失数据中是`NaN`的位置，在mask中设为1，否则为0。**注意：这与GP-VAE代码的约定（1为缺失）是一致的**。
    -   **`x_full`**: 从加载的完整数据DataFrame中提取数值列，执行同样的reshape操作。
4.  **保存为.npz文件**:
    -   将生成的三个Numpy数组 (`x_miss`, `m_miss`, `x_full`) 保存到一个`.npz`文件中。
    -   例如，可以生成 `gp_vae_data_mbov20.npz`，其中包含 `'x_train_miss'`, `'m_train_miss'`, `'x_train_full'`, `'x_val_miss'` 等所有需要的数组。

这个转换脚本可以参数化，以便为不同缺失类型和缺失率的数据集生成对应的`.npz`文件，为后续的模型复现和训练做好准备。

### 3. 新增功能：概率性MNAR数据生成 (2025-11-04)

根据研究计划，为了进行更严谨的MNAR插补研究，我们实现了更符合学术定义的概率性自删失（Self-Censoring）MNAR机制，并生成了相应的数据集。

#### 3.1. 代码实现

我在 `src/missing_generation/missing_generator.py` 文件中添加了一个名为 `_generate_self_censoring_mnar` 的新方法。

**核心逻辑**:
该方法通过一个Sigmoid函数来为每个数据点计算其缺失概率，公式如下：
\[ p(\text{missing} | x) = \frac{1}{1 + e^{-a(x - b)}} \]
其中:
-   `x` 是数据点的值。
-   `a` (sharpness) 控制概率曲线的陡峭程度，决定了缺失与值大小的关联强度。
-   `b` (threshold) 是缺失概率为50%的临界值，我们通过分位数 (`quantile_as_threshold`) 来动态确定它。

与`MBOV`的硬阈值方法不同，这种方法为每个点都赋予了缺失的概率，然后通过**加权随机抽样**来选择需要置为缺失的数据点，从而更真实地模拟现实世界中的MNAR过程。

以下是添加到 `missing_generator.py` 的核心代码片段：

```python
// ... in MissingGenerator class ...

    SUPPORTED_TYPES = ['MBOV-High', 'MBOV-Low', 'MBRV', 'Mixed', 'MCAR', 'SC-MNAR']

// ... existing generate method ...
        elif self.missing_type == 'SC-MNAR':
            df_missing, metadata = self._generate_self_censoring_mnar(df, **kwargs)

// ... after _generate_mcar ...
    def _generate_self_censoring_mnar(
        self,
        df: pd.DataFrame,
        sharpness: float = 10.0,
        quantile_as_threshold: float = 0.5
    ) -> Tuple[pd.DataFrame, Dict]:
        """
        ... docstring ...
        """
        df_missing = df.copy()
        params = {}

        for col in self.target_columns:
            # ...
            valid_values = df_missing[col].dropna()
            # ...
            threshold = valid_values.quantile(quantile_as_threshold)
            params[col] = {'threshold': threshold, 'sharpness': sharpness}

            logits = sharpness * (valid_values - threshold)
            probs = 1 / (1 + np.exp(-logits))

            target_n_missing = int(len(valid_values) * self.missing_rate)
            
            if target_n_missing > 0 and probs.sum() > 0:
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
            'description': '自删失MNAR，缺失概率由sigmoid(sharpness * (x - threshold))决定'
        }
        return df_missing, metadata
```

同时，我也修改了 `src/process_all_stations.py` 的命令行参数解析逻辑，使其能够接收并传递 `sharpness` 和 `quantile_as_threshold` 等自定义参数。

#### 3.2. 数据集生成过程

我执行了以下命令来生成一个新的数据集，采用 `SC-MNAR` 机制，目标缺失率为20%：

```bash
python src/process_all_stations.py --missing-configs "SC-MNAR:0.2:sharpness=10,quantile_as_threshold=0.75"
```

**命令参数说明**:

-   `--missing-configs "SC-MNAR:0.2..."`: 指定生成缺失数据的配置。
-   `SC-MNAR`: 使用我们新增的自删失MNAR类型。
-   `0.2`: 设定目标缺失率为20%。
-   `sharpness=10`: 设置`a=10`，表示一个较强的相关性（数值变化对缺失概率影响大）。
-   `quantile_as_threshold=0.75`: 设置`b`为数据75%分位数的值。这意味着当变量的值超过其75%分位数时，其缺失的概率将急剧上升，模拟了“高值易缺失”的场景。

#### 3.3. 生成结果

该命令成功执行后，在 `Data/processed/PRSA/` 目录下创建了一个名为 `SC-MNAR_20` 的新文件夹。其中包含了与其它数据集结构相同的 `train.csv`, `val.csv`, `test.csv`, `missing_mask.csv` 和 `metadata.json` 文件。

这个新生成的数据集现在可以用于后续的GP-VAE模型复现和训练工作了。

