# ConFlux 论文深度拆解与完整复现指南

> **论文标题**：*ConFlux: Multivariate Time Series in Flux, One Unified Forecast in Confluence*
> **发表会议**：ICML 2026 (PMLR 306)
> **作者团队**：Shiyu Wang\*, Juntong Ni\*, Ziyi Zhang, Baichuan Mo, Xinyue Zhong, Chengxin Wang, Yuchen Fang†, Zhou Ye, Yang Xiang
> **核心定位**：面向通用多变量时间序列预测（Multivariate Time Series Forecasting）的**纯变量维分块基座模型（Variate-Patching Foundation Model）**，支持**任意变量维度 $C$** 与**任意预测步长 $H$** 的零样本（Zero-shot）、微调（Fine-tuning）及从头训练（From-scratch）预测。

---

## 目录

1. [核心痛点与设计动机](#1-核心痛点与设计动机)
2. [整体架构全景拆解](#2-整体架构全景拆解)
3. [四大核心模块数学原理与实现细节](#3-四大核心模块数学原理与实现细节)
   - [3.1 模块一：变量重排（Variate Sorting）](#31-模块一变量重排variate-sorting)
   - [3.2 模块二：变量嵌入（Variate Embedding）与可变窗口适配](#32-模块二变量嵌入variate-embedding与可变窗口适配)
   - [3.3 模块三：变量分块 Transformer 编码器（Variate Patching Transformer Encoder）](#33-模块三变量分块-transformer-编码器variate-patching-transformer-encoder)
   - [3.4 模块四：多分位数投影与傅里叶基解码器（Fourier Basis Decoder）](#34-模块四多分位数投影与傅里叶基解码器fourier-basis-decoder)
4. [训练目标与损失函数](#4-训练目标与损失函数)
5. [论文原文歧义点与工程复现避坑指南（关键）](#5-论文原文歧义点与工程复现避坑指南关键)
6. [完整 PyTorch 参考复现代码](#6-完整-pytorch-参考复现代码)
7. [模型规格、数据集与实验超参数配置](#7-模型规格数据集与实验超参数配置)
8. [分阶段复现路线图与验证基准（Checklist）](#8-分阶段复现路线图与验证基准checklist)

---

## 1. 核心痛点与设计动机

构建通用多变量时间序列基座模型（TSFM）长期面临三个结构性矛盾：

| 现有范式 | 代表模型 | 核心缺陷 | ConFlux 的解法 |
| :--- | :--- | :--- | :--- |
| **通道独立（Channel-Independent）** | PatchTST, Chronos, Time-MoE, Sundial | 忽略跨变量耦合关系；当变量数 $C$ 增大时，逐通道重复推理导致延迟线性飙升 | 显式跨变量联合建模，单次前向推理覆盖全部变量 |
| **时空展平（Flattened Tokenization）** | Moirai, Timer-XL | 将时间与变量展平为单序列，破坏结构化的跨通道依赖，序列长度爆炸 | 采用倒置视角（以整个变量历史为基本单元） |
| **全连接变量注意力（Full Variate Attention）** | iTransformer, Chronos-2 | 自注意力复杂度为 $O(C^2)$，$C \ge 1000$ 时显存与算力开销不可承受 | **变量重排 + 变量分块（Variate Patching）**，将复杂度降至 $O((C/P)^2)$ |
| **固定步长线性解码头（Fixed Linear Head）** | iTransformer, TSMixer, SOFTS | `Linear(d, H)` 绑定固定预测长度 $H$，无法作为基座模型零样本泛化至任意步长 | **傅里叶基解码器（Fourier Basis Decoder）**，通过连续正余弦基合成任意长度 $H$ |

**核心洞察**：图像像素和单变量时间步天然具备**局部空间/时间连续性**，因此 ViT 和 PatchTST 可以直接对相邻元素做 Patching；但多变量时间序列的变量排列顺序是任意的（无天然局部性），直接对相邻变量分块会导致**异构信号冲突（Information Interference）**。ConFlux 先通过多维关联图谱的 **Fiedler 向量**对变量进行一维谱排序，人工构造出变量维度的局部相关性，再实施 **Variate Patching**。

---

## 2. 整体架构全景拆解

给定历史观测序列 $X \in \mathbb{R}^{L \times C}$（$L$ 为历史窗口长度，$C$ 为变量/通道数），目标是输出未来 $H$ 个时间步在 $|Q|$ 个分位数上的预测 $\hat{X} \in \mathbb{R}^{|Q| \times H \times C}$。

```mermaid
flowchart LR
    subgraph Input["输入与预处理"]
        X["原始序列 X<br/>(B, L, C)"] --> RevIN["RevIN 实例归一化<br/>+ 可选傅里叶重采样至 L"]
    end

    subgraph Sort["4.1 变量重排 (Variate Sorting)"]
        RevIN --> Assoc["计算 5 类关联矩阵 A^(1)..A^(5)<br/>归一化加权融合为 A ∈ R^(C×C)"]
        Assoc --> Lap["图拉普拉斯 L = D - A<br/>提取第二小特征向量 u_2 (Fiedler Vector)"]
        Lap --> Perm["按 u_2 升序排列 π = argsort(u_2)<br/>得到有序序列 X_tilde (B, L, C)"]
    end

    subgraph Embed["4.2 变量嵌入"]
        Perm --> VEmb["共享线性投影 W_e ∈ R^(d×L)<br/>Z^(0) ∈ R^(B, C, d)"]
    end

    subgraph Encoder["4.3.1 变量分块 Transformer (× L_layers 层)"]
        VEmb --> Pad["补齐至 P 的整数倍<br/>N = ceil(C / P)"]
        Pad --> VPatch["Variate Patching<br/>每 P 个相邻变量取均值 → (B, N, d)"]
        VPatch --> MHA["Pre-LN + Multi-Head Self-Attention<br/>复杂度 O(N^2)"]
        MHA --> Unpatch["Variate Unpatching (复制展开)<br/>+ 变量级残差连接 → (B, C, d)"]
        Unpatch --> FFN["Pre-LN + FFN + 残差连接<br/>输出 Z_tilde ∈ R^(B, C, d)"]
    end

    subgraph Decoder["4.3.2 & 4.4 多分位数傅里叶基解码"]
        FFN --> QProj["分位数隐空间映射<br/>G ∈ R^(B, |Q|, C, d)"]
        QProj --> DFT["沿特征维 d 做 DFT<br/>提取 K 个频率分量的 Re(F), Im(F)"]
        DFT --> Basis["可学习角频率 ω_k 正余弦基矩阵乘法<br/>Re(F)cos(ω_k t) + Im(F)sin(ω_k t)<br/>t = 1..H → (B, |Q|, C, H)"]
        Basis --> InvPerm["逆排列还原通道顺序 π^(-1)<br/>+ RevIN 反归一化 → X_hat (B, |Q|, H, C)"]
    end
```

---

## 3. 四大核心模块数学原理与实现细节

### 3.1 模块一：变量重排（Variate Sorting）

该模块旨在求解一个排列 $\pi \in \mathcal{P}_C$，使强相关变量在一维索引上彼此相邻。

#### 第一步：构建五种互补关联矩阵（Appendix A）
对输入窗口 $X \in \mathbb{R}^{L \times C}$（记第 $i$ 个变量序列为 $x_{i, 1:L}$），分别计算 5 个 $C \times C$ 对称关联矩阵：

1. **线性相关性（Linear Correlation, $A^{(1)}$）**：Pearson 相关系数
   $$A^{(1)}_{i,j} = \frac{\sum_{t=1}^L (x_{i,t} - \bar{x}_i)(x_{j,t} - \bar{x}_j)}{\sqrt{\sum_{t=1}^L (x_{i,t} - \bar{x}_i)^2}\sqrt{\sum_{t=1}^L (x_{j,t} - \bar{x}_j)^2}}, \quad \bar{x}_i = \frac{1}{L}\sum_{t=1}^L x_{i,t}$$

2. **非线性依赖（Non-linear Dependence, $A^{(2)}$）**：离散化互信息（Mutual Information）
   将每个变量沿时间维分桶（如等宽或分位数离散化为 $B_{\text{bins}}$ 个桶），估计边缘分布 $p_i(x), p_j(y)$ 与联合分布 $p_{ij}(x,y)$：
   $$A^{(2)}_{i,j} = \sum_{x, y} p_{ij}(x,y) \log \frac{p_{ij}(x,y)}{p_i(x)p_j(y)}$$

3. **趋势相似性（Trend Similarity, $A^{(3)}$）**：移动平均滤波后的 Pearson 相关
   先通过窗口大小为 $w$（如 $w=25$）的因果/中心滑动平均提取趋势分量：
   $$\tilde{x}_{i,t} = \frac{1}{w}\sum_{k=0}^{w-1} x_{i, t-k}, \quad A^{(3)}_{i,j} = \text{Corr}(\tilde{X}_i, \tilde{X}_j)$$

4. **周期相似性（Periodic Similarity, $A^{(4)}$）**：主周期高斯核
   对去均值后的每个变量做一维实数傅里叶变换（rFFT），提取非零频最大幅值对应的主频 $f_i^*$ 与主周期 $p_i$：
   $$f_i^* = \arg\max_{f > 0} |\mathcal{F}(X_i)(f)|, \quad p_i = \frac{1}{f_i^*}$$
   计算跨变量主周期标准差 $\sigma_p = \text{std}(p_1, \dots, p_C)$，通过高斯核度量周期一致性：
   $$A^{(4)}_{i,j} = \exp\left(-\frac{(p_i - p_j)^2}{2\sigma_p^2 + \epsilon}\right)$$

5. **异常共现率（Anomaly Co-occurrence, $A^{(5)}$）**：Z-score 极值重叠比
   $$z_{i,t} = \frac{x_{i,t} - \mu_i}{\sigma_i + \epsilon}, \quad a_{i,t} = \mathbb{I}(|z_{i,t}| > \tau)$$
   （通常取阈值 $\tau \in [2.0, 3.0]$，如 $\tau = 2.5$），计算异常共现比例：
   $$A^{(5)}_{i,j} = \frac{\sum_{t=1}^L a_{i,t} a_{j,t}}{\sum_{t=1}^L a_{i,t} + \sum_{t=1}^L a_{j,t} + \epsilon}$$

#### 第二步：归一化与加权融合
将每个关联矩阵映射至 $[0, 1]$ 区间得到 $\tilde{A}^{(k)}$（注：对相关系数推荐取绝对值 $|A^{(1)}|$ 或 Min-Max 归一化到 $[0,1]$ 以保证非负性 $A_{ij} \ge 0$），再加权平均（默认等权重 $w_k = 1$）：
$$A = \frac{\sum_{k=1}^5 w_k \tilde{A}^{(k)}}{\sum_{k=1}^5 w_k} \in [0, 1]^{C \times C}$$

#### 第三步：图拉普拉斯谱排序（Fiedler Vector, Appendix B）
目标是寻找位置排列 $y \in \mathcal{P}_C$ 以最小化加权位置距离平方和：
$$\min_{y \in \mathcal{P}_C} \sum_{1 \le i < j \le C} A_{ij}(y_i - y_j)^2 = \min_{y \in \mathcal{P}_C} y^\top \mathcal{L} y$$
其中度矩阵 $D = \text{diag}(d_1, \dots, d_C)$，$d_i = \sum_{j=1}^C A_{ij}$，非归一化图拉普拉斯矩阵 $\mathcal{L} = D - A$。
根据谱松弛定理（Theorem B.1）与重排不等式（Eq. 30-31），连续松弛最优解向离散排列空间的最优欧氏投影等价于**对 $\mathcal{L}$ 的第二小特征值 $\lambda_2$ 对应的特征向量 $u_2$（Fiedler 向量）进行排序**：
$$\pi = \text{argsort}(u_2), \quad \tilde{X} = X_{:, \pi}$$
同时缓存逆排列 $\pi^{-1} = \text{argsort}(\pi)$，用于在解码器输出后还原各变量的原始顺序。

---

### 3.2 模块二：变量嵌入（Variate Embedding）与可变窗口适配

1. **实例归一化（RevIN）**：为消除跨领域量纲差异与非平稳漂移，对每个变量在历史窗口 $1:L$ 上独立做零均值单位方差标准化（并在输出端反标准化）。
2. **可变推理窗口重采样（Appendix K）**：训练时固定历史上下文长度 $L_{\text{train}} = 2048$。若推理时输入长度 $L_{\text{infer}} \neq 2048$，利用傅里叶基函数表示（即频域重采样 `torch.fft.irfft(torch.fft.rfft(x, dim=1), n=2048, dim=1)` 并按 $\sqrt{2048 / L_{\text{infer}}}$ 或 `2048 / L_infer` 缩放幅值）将任意长度输入无缝映射至统一长度 $L = 2048$。
3. **倒置线性嵌入（Eq. 3-4）**：对重排后的每个变量历史序列 $\tilde{X}_{:, c} \in \mathbb{R}^L$ 使用共享全连接层映射为 $d$ 维变量 Token：
   $$Z_{c, :} = W_e \tilde{X}_{:, c} + b_e, \quad c = 1, \dots, C$$
   其中 $W_e \in \mathbb{R}^{d \times L}, b_e \in \mathbb{R}^d$，输出初始变量矩阵 $Z^{(0)} \in \mathbb{R}^{C \times d}$。

---

### 3.3 模块三：变量分块 Transformer 编码器（Variate Patching Transformer Encoder）

编码器共堆叠 $L_{\text{layers}}$ 层。每一层输入为 $Z^{(l)} \in \mathbb{R}^{C \times d}$，输出为 $Z^{(l+1)} \in \mathbb{R}^{C \times d}$（见论文 Figure 3b）：

1. **边界对齐（Padding）**：若 $C$ 不能被分块大小 $P$（默认 $P=16$）整除，令 $N = \lceil C / P \rceil$，在尾部填充 $N \cdot P - C$ 个位置（填充时使用掩码均值池化或复制末尾相邻变量，避免零填充拉低最后一个 Patch 的均值）。
2. **变量分块（Variate Patching, Eq. 5）**：将相邻 $P$ 个有序变量聚合为 1 个 Patch Token：
   $$\bar{z}_i = \frac{1}{|S_i|} \sum_{c \in S_i} z_c^{(l)}, \quad i = 1, \dots, N$$
   得到紧凑序列 $\bar{Z} \in \mathbb{R}^{N \times d}$。
3. **跨分块多头自注意力（Pre-LN MHA, Eq. 6）**：
   $$U = \text{LayerNorm}(\bar{Z}) \in \mathbb{R}^{N \times d}$$
   $$\hat{Z}_{\text{patch}} = \text{MultiHeadAttention}(U, U, U) \in \mathbb{R}^{N \times d}$$
   此时注意力矩阵维度为 $\mathcal{A} \in \mathbb{R}^{N \times N}$（复杂度由 $O(C^2)$ 降至 $O((C/P)^2)$，当 $P=16$ 时计算量与注意力显存降低 **256 倍**）。
4. **变量解分块与残差连接（Variate Unpatching & Residual, Figure 3b & 3d）**：
   按照 Figure 3(d) 图例中的 `Copy Operation`，将每个 Patch 的上下文增量复制广播回其所属的 $P$ 个变量并截断至原始长度 $C$，再与细粒度变量输入做残差相加：
   $$Z' = Z^{(l)} + \text{RepeatInterleave}(\hat{Z}_{\text{patch}}, P)_{1:C} \in \mathbb{R}^{C \times d}$$
5. **前馈网络（Pre-LN FFN）**：论文 Figure 3 题注明确指出实际实现包含 FFN。在变量粒度上执行 Pre-LN FFN 以保留并演化每个变量独有的特征：
   $$Z^{(l+1)} = Z' + \text{FFN}(\text{LayerNorm}(Z')) \in \mathbb{R}^{C \times d}$$

经过 $L_{\text{layers}}$ 层编码后（建议末尾加一层 Final `LayerNorm`），得到编码表示 $\tilde{Z} \in \mathbb{R}^{C \times d}$。

---

### 3.4 模块四：多分位数投影与傅里叶基解码器（Fourier Basis Decoder）

为了在不绑定固定预测步长 $H$ 的前提下一次性非自回归生成任意步长的概率预测：

1. **多分位数隐表示投影（Eq. 10）**：
   将 $\tilde{Z} \in \mathbb{R}^{C \times d}$ 映射至 $|Q|$ 个分位数（默认 $|Q|=21$）的隐张量 $\mathbf{G} \in \mathbb{R}^{|Q| \times C \times d}$（详见第 5 节对 Eq. 10 参数维度的校验）：
   $$\mathbf{G}_{q, c, :} = W_{q, :} \odot \tilde{Z}_{c, :} + b_q$$
   其中 $W_q \in \mathbb{R}^{|Q| \times d}, b_q \in \mathbb{R}^{|Q| \times 1}$（也可扩展为独立的线性头 `Linear(d, |Q| * d)`）。

2. **离散傅里叶变换提取基系数（Eq. 7 & Appendix C）**：
   沿隐特征维度 $d$ 执行一维正交归一化实数快速傅里叶变换（`rfft`），截取前 $K$ 个频率分量（$K \le \lfloor d/2 \rfloor + 1$）：
   $$\mathbf{F} = \text{rFFT}(\mathbf{G}, \text{dim}=-1, \text{norm}=\text{"ortho"})_{:, :, :K} \in \mathbb{C}^{|Q| \times C \times K}$$
   可选地，通过一层频域可学习线性调制调整实部 $\text{Re}(\mathbf{F})$ 与虚部 $\text{Im}(\mathbf{F})$ 的幅值权重。

3. **连续正余弦基函数合成（Eq. 8 & Figure 3c）**：
   引入可学习离散角频率参数 $\omega = [\omega_0, \omega_1, \dots, \omega_{K-1}]^\top \in \mathbb{R}^K$（初始化为标准傅里叶频率 $\omega_k^{(0)} = \frac{2\pi k}{d}$ 或 $\frac{2\pi k}{H_{\text{max}}}$）。对于任意目标预测时间步 $t \in \{1, 2, \dots, H\}$，构造正余弦基矩阵：
   $$\Phi_{\cos} = \cos(\omega \cdot t^\top) \in \mathbb{R}^{K \times H}, \quad \Phi_{\sin} = \sin(\omega \cdot t^\top) \in \mathbb{R}^{K \times H}$$
   通过矩阵乘法（对应 Figure 3c 中的 $\otimes$ 操作）直接合成任意长度 $H$ 的未来序列：
   $$\hat{\mathbf{Z}}_{\text{sorted}} = \frac{1}{\sqrt{K}} \left( \text{Re}(\mathbf{F}) \Phi_{\cos} + \text{Im}(\mathbf{F}) \Phi_{\sin} \right) \in \mathbb{R}^{|Q| \times C \times H}$$

4. **逆重排与反归一化**：
   利用保存的 $\pi^{-1}$ 将变量维还原为原始通道顺序，转置为 $|Q| \times H \times C$ 并执行 RevIN 反归一化，输出最终预测 $\hat{X}$。

---

## 4. 训练目标与损失函数

ConFlux 遵循 Chronos-2 的概率预测设置，采用 **21 个分位数**（例如 $Q = \{0.01, 0.05, 0.10, 0.15, \dots, 0.50, \dots, 0.85, 0.90, 0.95, 0.99\}$）的 **Pinball Loss（分位数回归损失，Eq. 9）**：

$$\mathcal{L}_{\text{quantile}} = \frac{1}{B \cdot C \cdot H} \sum_{b=1}^B \sum_{c=1}^C \sum_{h=1}^H \sum_{q \in Q} \Big[ q \cdot \max(z_{b,h,c} - \hat{z}_{b,q,h,c},\, 0) + (1 - q) \cdot \max(\hat{z}_{b,q,h,c} - z_{b,h,c},\, 0) \Big]$$

- **训练阶段**：建议在归一化空间（Normalized Target $z$ vs $\hat{z}$）上直接计算 Pinball Loss（正如原文 Section 4.4 所述：*"where $z$ is the target value after normalization"*），可避免多源预训练语料中不同数据集幅值差异导致的梯度失衡。
- **推理评估阶段**：评估点预测指标（MSE / MAE）时，取中位数分位数 $q = 0.5$ 对应的输出反归一化后作为点预测值 $\hat{X}_{1:H}$。

---

## 5. 论文原文歧义点与工程复现避坑指南（关键）

在仔细核对正文公式、附录证明、架构图（Figure 3）与参数量表（Table 5）后，复现时需特别注意以下 **6 个原文未显式展开或存在笔误的工程细节**：

> [!WARNING]
> **坑点 1：原文未显式写出逆排列（Inverse Sorting / Unsorting）与特征向量符号消除**
> - **问题**：Section 4.1 对输入变量做了重排 $\tilde{X} = X_{:, \pi}$，但 Section 4.3.2 的公式没有写出输出端的逆重排。如果不还原排列 $\pi^{-1}$，输出通道将与真实标签 $Y$ 错位！此外，实对称矩阵特征分解 `eigh` 求出的 Fiedler 向量 $u_2$ 存在 $\pm u_2$ **符号翻转不确定性**（Appendix B Eq. 31 提到 *up to a global reversal*）。
> - **工程解法**：① 求得 $u_2$ 后强制固定符号方向（例如令绝对值最大元素的符号为正，或若首个非零元素 `< 0` 则取 `-u_2`）；② 若图不连通（多个连通分量导致 $\lambda_2 = 0$ 重根），给邻接矩阵加上极小均匀连通底噪 $\epsilon = 10^{-6}$；③ 解码输出后必须执行 `out.gather(..., inv_perm)` 恢复原始通道顺序。

> [!IMPORTANT]
> **坑点 2：Eq. (6) 与 Eq. (10) 中的张量维度笔误及参数量反推验证**
> - **Eq. (6) 笔误**：正文第 5 页写注意力矩阵 $\mathcal{A} \in \mathbb{R}^{C \times C}$，紧接着下一句说复杂度从 $O(C^2)$ 降到 $O(N^2)$。显然注意力是在 $N = \lceil C/P \rceil$ 个 Patch Token $\bar{Z} \in \mathbb{R}^{N \times d}$ 上计算的，故 $\mathcal{A} \in \mathbb{R}^{N \times N}$。
> - **Eq. (10) 参数量精确校验**：Eq. (10) 写 $\mathbf{G} = W_q \tilde{Z} + b_q$，其中 $W_q \in \mathbb{R}^{|Q| \times d}, b_q \in \mathbb{R}^{|Q|}$，输出 $\mathbf{G} \in \mathbb{R}^{|Q| \times C \times d}$。我们对 Table 5 的参数量进行了精确核算：
>   - `ConFlux-Base` ($T=2048, L=9, d=512, d_{ff}=2048$)：嵌入层 $2048 \times 512 = 1.05\text{M}$，9 层 Transformer 编码器 $9 \times (4 \times 512^2 + 2 \times 512 \times 2048) = 28.31\text{M}$，合计 **$29.36\text{M}$**（与原文报告的 `29M` 完全吻合！）。
>   - `ConFlux-Large` ($T=2048, L=12, d=768, d_{ff}=3072$)：嵌入层 $1.57\text{M}$ + 12 层编码器 $84.93\text{M}$ = **$86.51\text{M}$**（与原文报告的 `87M` 完全吻合！）。
>   - 这证明分位数投影层本身极轻量（远小于 $1\text{M}$），即采用**按特征维广播的仿射调制（FiLM 形式）** `G[b, q, c, m] = W_q[q, m] * Z[b, c, m] + b_q[q, 1]`（参数量仅 $21 \times d + 21 \approx 0.01\text{M}$），再配合共享或轻量的频域线性调整层。

> [!TIP]
> **坑点 3：$C \times C$ 互信息矩阵 $A^{(2)}$ 的计算瓶颈与 GPU 矩阵化加速**
> - **问题**：当 $C = 1000$ 时，共有 $5 \times 10^5$ 对变量。若用 `sklearn.metrics.mutual_info_score` 双重循环计算，单个样本就要耗时数十秒，根本无法训练！
> - **工程解法（One-Hot 矩阵乘法加速）**：将每个变量离散化为 $M$ 个分桶（如 $M=16$），转为 One-Hot 张量 $O \in \{0, 1\}^{L \times C \times M}$，展平为 $O_{\text{flat}} \in \mathbb{R}^{L \times (C \cdot M)}$。联合概率分布只需**一次 GPU 矩阵乘法** $P_{\text{joint}} = \frac{1}{L} O_{\text{flat}}^\top O_{\text{flat}} \in \mathbb{R}^{(C\cdot M) \times (C\cdot M)}$ 即可并行算出所有 $C \times C$ 变量对的联合直方图，耗时从数十秒降至 **毫秒级**！此外，对于固定数据集的 From-scratch 或推理任务，也可以在整个训练集或按较低频率缓存排序索引 $\pi$。

> [!CAUTION]
> **坑点 4：傅里叶基解码器的方差爆炸问题**
> - **问题**：若直接采用未归一化的 `torch.fft.rfft(G)`，其频域系数方差为 $O(d)$，再对 $K$ 个频率基求和（Eq. 8），初始输出方差将高达 $O(K \cdot d) \approx 10^5$，导致训练初期梯度爆炸。
> - **工程解法**：`rfft` 必须开启 `norm="ortho"`（使频域系数方差保持 $O(1)$），且在 Eq. (8) 对 $K$ 个频率求和时乘以缩放因子 $1 / \sqrt{K}$（或在频域加一层小权重初始化的可学习线性层）。同时注意时间步索引 $t$ 与角频率 $\omega_k$ 的尺度匹配：令 $t \in \{1, \dots, H\}$，$\omega_k$ 初始化为 $\frac{2\pi k}{d}$（或 $\frac{2\pi k}{H_{\text{base}}}$，其中 $H_{\text{base}}=720$）。

> [!NOTE]
> **坑点 5：多源预训练时的变量数对齐（$C=1000$，Appendix G）**
> - 不同预训练数据集的变量数 $C_i$ 差异巨大（从几十到上万）。为了在 8 卡 DDP 训练时组建规整的 Batch `(32, 2048, 1000)`：
>   - 当 $C_i > 1000$（如 `LargeST`, `ERA5`）：每次采样先按全局关联排序或随机抽取连贯的 $1000$ 个子变量构成一个训练样本；
>   - 当 $C_i < 1000$：可通过多组样本拼接并配合 Block-Diagonal Patch Attention Mask，或填充至 $1000$ 并屏蔽 Padding Patch 的注意力权重与 Loss。
> - 在下游推理、微调和单数据集从头训练时，无需强制对齐到 $1000$，直接输入该数据集真实的 $C$ 即可（模型所有权重均与 $C$ 无关）。

> [!NOTE]
> **坑点 6：常数通道与异常为 0 时的 NaN 防护**
> - 真实数据（如 `Solar` 夜间时段、`Wiki-20k` 稀疏序列）常出现整个窗口内方差为 0 的常数通道：此时 Pearson 分母为 0、Z-score 分母为 0、无异常点导致 $A^{(5)}$ 分母为 0，或所有通道主周期相同导致 $\sigma_p = 0$。所有除法与开方务必加上 `eps = 1e-6` 并对结果做 `torch.nan_to_num(..., nan=0.0)`。

---

## 6. 完整 PyTorch 参考复现代码

下面提供一份**结构清晰、全 GPU 向量化、支持任意变量数 $C$ / 任意输入长度 $L_{\text{in}}$ / 任意预测步长 $H$** 的 PyTorch 参考实现，可直接作为项目核心骨架使用：

```python
import math
from dataclasses import dataclass
from typing import Optional, Tuple, List

import torch
import torch.nn as nn
import torch.nn.functional as F


# ==========================================
# 1. 模型配置 (对应论文 Table 5)
# ==========================================
@dataclass
class ConFluxConfig:
    patch_size: int = 16          # P: 变量分块大小
    context_length: int = 2048    # L: 训练基准历史窗口长度
    pred_length_base: int = 720   # F: 基准最大预测长度 (用于初始化频率尺度)
    num_layers: int = 9           # L_layers: Mini=3, Small=6, Base=9, Large=12
    num_heads: int = 8            # MHA Heads: Mini=4, Small=6, Base=8, Large=12
    d_model: int = 512            # d: Mini=256, Small=336, Base=512, Large=768
    d_ff: int = 2048              # d_ff: Mini=512, Small=768, Base=2048, Large=3072
    dropout: float = 0.1
    num_freq_bins: Optional[int] = None  # K: 默认取 d_model // 2 + 1
    quantiles: Tuple[float, ...] = (
        0.01, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45,
        0.50,
        0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.99,
    )  # 21 个分位数 (遵循 Chronos-2 设置)
    mi_bins: int = 16             # 互信息离散化分桶数
    trend_kernel: int = 25        # 趋势提取滑动平均窗口 w
    anomaly_z_thresh: float = 2.5 # 异常检测 z-score 阈值 τ

    @classmethod
    def from_variant(cls, variant: str = "base", **kwargs) -> "ConFluxConfig":
        presets = {
            "mini":  dict(num_layers=3,  num_heads=4,  d_model=256, d_ff=512),
            "small": dict(num_layers=6,  num_heads=6,  d_model=336, d_ff=768),
            "base":  dict(num_layers=9,  num_heads=8,  d_model=512, d_ff=2048),
            "large": dict(num_layers=12, num_heads=12, d_model=768, d_ff=3072),
        }
        params = {**presets[variant.lower()], **kwargs}
        return cls(**params)


# ==========================================
# 2. RevIN 实例归一化
# ==========================================
class RevIN(nn.Module):
    def __init__(self, eps: float = 1e-5):
        super().__init__()
        self.eps = eps

    def normalize(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """x: (B, L, C) -> norm_x, mean (B, 1, C), std (B, 1, C)"""
        mean = x.mean(dim=1, keepdim=True)
        std = torch.sqrt(x.var(dim=1, keepdim=True, unbiased=False) + self.eps)
        return (x - mean) / std, mean, std

    def denormalize(self, y: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
        """y: (B, Q, H, C), mean/std: (B, 1, C)"""
        return y * std.unsqueeze(1) + mean.unsqueeze(1)


# ==========================================
# 3. 变量重排模块 (Section 4.1, Appendix A & B)
# ==========================================
class VariateSorter(nn.Module):
    """计算 5 种互补关联矩阵并提取图拉普拉斯 Fiedler 向量进行变量重排（纯无参 GPU 向量化实现）"""

    def __init__(
        self,
        mi_bins: int = 16,
        trend_kernel: int = 25,
        anomaly_z_thresh: float = 2.5,
        weights: Tuple[float, float, float, float, float] = (1.0, 1.0, 1.0, 1.0, 1.0),
        eps: float = 1e-6,
    ):
        super().__init__()
        self.mi_bins = mi_bins
        self.trend_kernel = trend_kernel
        self.anomaly_z_thresh = anomaly_z_thresh
        self.register_buffer("weights", torch.tensor(weights, dtype=torch.float32))
        self.eps = eps

    def _minmax_norm(self, mat: torch.Tensor) -> torch.Tensor:
        """将 (B, C, C) 关联矩阵安全归一化至 [0, 1]"""
        mat = torch.nan_to_num(mat, nan=0.0, posinf=1.0, neginf=0.0)
        B = mat.shape[0]
        flat = mat.view(B, -1)
        m_min = flat.min(dim=-1)[0].view(B, 1, 1)
        m_max = flat.max(dim=-1)[0].view(B, 1, 1)
        denom = (m_max - m_min).clamp_min(self.eps)
        return ((mat - m_min) / denom).clamp(0.0, 1.0)

    def _pearson_corr(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, L, C) -> |Corr| in (B, C, C)"""
        xm = x - x.mean(dim=1, keepdim=True)
        norm = torch.sqrt((xm ** 2).sum(dim=1, keepdim=True) + self.eps)  # (B, 1, C)
        xn = xm / norm
        corr = torch.bmm(xn.transpose(1, 2), xn)  # (B, C, C)
        return corr.abs().clamp(0.0, 1.0)

    def _mutual_info(self, x: torch.Tensor) -> torch.Tensor:
        """基于 One-Hot 矩阵乘法的全并行互信息估计: x (B, L, C) -> (B, C, C)"""
        B, L, C = x.shape
        M = self.mi_bins
        x_min = x.min(dim=1, keepdim=True)[0]
        x_max = x.max(dim=1, keepdim=True)[0]
        scaled = (x - x_min) / (x_max - x_min + self.eps)
        bins = (scaled * (M - 1)).long().clamp(0, M - 1)  # (B, L, C)

        # (B, L, C, M) -> (B, L, C*M)
        oh = F.one_hot(bins, num_classes=M).to(x.dtype)
        oh_flat = oh.view(B, L, C * M)

        # 一次 bmm 得到所有变量对的联合分布 P_ij(u, v): (B, C, M, C, M)
        p_joint = torch.bmm(oh_flat.transpose(1, 2), oh_flat) / float(L)
        p_joint = p_joint.view(B, C, M, C, M).permute(0, 1, 3, 2, 4)  # (B, C, C, M, M)

        p_marg = oh.mean(dim=1)  # (B, C, M)
        p_prod = p_marg.unsqueeze(2).unsqueeze(4) * p_marg.unsqueeze(1).unsqueeze(3)  # (B, C, C, M, M)

        ratio = (p_joint + self.eps) / (p_prod + self.eps)
        mi = (p_joint * torch.log(ratio.clamp_min(self.eps))).sum(dim=(-1, -2))
        return mi.clamp_min(0.0)

    def _trend_similarity(self, x: torch.Tensor) -> torch.Tensor:
        """Eq. (14)-(15): 移动平均提取趋势后计算相关系数"""
        w = min(self.trend_kernel, x.shape[1])
        # (B, C, L) 做因果左填充滑动平均
        xt = x.transpose(1, 2)
        xt_pad = F.pad(xt, (w - 1, 0), mode="replicate")
        trend = F.avg_pool1d(xt_pad, kernel_size=w, stride=1).transpose(1, 2)
        return self._pearson_corr(trend)

    def _periodic_similarity(self, x: torch.Tensor) -> torch.Tensor:
        """Eq. (16)-(17): rFFT 提取主周期 + 高斯核相似度"""
        B, L, C = x.shape
        xm = x - x.mean(dim=1, keepdim=True)
        spec = torch.fft.rfft(xm, dim=1).abs()  # (B, L//2 + 1, C)
        if spec.shape[1] <= 1:
            return torch.ones(B, C, C, device=x.device, dtype=x.dtype)
        # 排除直流分量 f=0
        dom_idx = spec[:, 1:, :].argmax(dim=1) + 1  # (B, C), 离散频率索引 >= 1
        periods = float(L) / dom_idx.to(x.dtype)    # p_i = 1 / f_i^*
        sigma_p = periods.std(dim=1, unbiased=False).view(B, 1, 1) + self.eps
        diff_sq = (periods.unsqueeze(2) - periods.unsqueeze(1)) ** 2
        return torch.exp(-diff_sq / (2.0 * sigma_p ** 2))

    def _anomaly_cooccurrence(self, x: torch.Tensor) -> torch.Tensor:
        """Eq. (18)-(19): Z-score 异常共现率"""
        mean = x.mean(dim=1, keepdim=True)
        std = x.std(dim=1, keepdim=True, unbiased=False) + self.eps
        z = (x - mean) / std
        a = (z.abs() > self.anomaly_z_thresh).to(x.dtype)  # (B, L, C)
        inter = torch.bmm(a.transpose(1, 2), a)            # (B, C, C)
        counts = a.sum(dim=1)                              # (B, C)
        denom = counts.unsqueeze(2) + counts.unsqueeze(1) + self.eps
        return inter / denom

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        输入 x: (B, L, C)
        返回:
          - x_sorted: (B, L, C)
          - perm: (B, C) 重排索引 π
          - inv_perm: (B, C) 逆重排索引 π^(-1)
        """
        B, L, C = x.shape
        if C <= 2:
            perm = torch.arange(C, device=x.device).unsqueeze(0).expand(B, C)
            return x, perm, perm

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            xf = x.float()
            a1 = self._minmax_norm(self._pearson_corr(xf))
            a2 = self._minmax_norm(self._mutual_info(xf))
            a3 = self._minmax_norm(self._trend_similarity(xf))
            a4 = self._minmax_norm(self._periodic_similarity(xf))
            a5 = self._minmax_norm(self._anomaly_cooccurrence(xf))

            w = self.weights / self.weights.sum()
            A = w[0] * a1 + w[1] * a2 + w[2] * a3 + w[3] * a4 + w[4] * a5
            # 强制对称 + 微弱连通底噪防止多连通分量导致 λ_2 = 0 退化
            A = 0.5 * (A + A.transpose(1, 2)) + 1e-6
            eye = torch.eye(C, device=x.device, dtype=torch.float32).unsqueeze(0)
            A = A * (1.0 - eye)

            # 图拉普拉斯 L = D - A
            deg = A.sum(dim=-1)  # (B, C)
            lap = torch.diag_embed(deg) - A

            # 实对称矩阵特征分解，特征值已按升序排列: λ_1=0, λ_2 对应索引 1 (Fiedler Vector)
            _, eigvecs = torch.linalg.eigh(lap)
            fiedler = eigvecs[:, :, 1]  # (B, C)

            # 消除特征向量全局正负号翻转歧义
            max_idx = fiedler.abs().argmax(dim=-1, keepdim=True)
            signs = torch.sign(fiedler.gather(1, max_idx))
            signs = torch.where(signs == 0, torch.ones_like(signs), signs)
            fiedler = fiedler * signs

            perm = torch.argsort(fiedler, dim=-1)      # (B, C)
            inv_perm = torch.argsort(perm, dim=-1)     # (B, C)

        idx = perm.unsqueeze(1).expand(B, L, C)
        x_sorted = torch.gather(x, dim=2, index=idx)
        return x_sorted, perm, inv_perm


# ==========================================
# 4. 变量分块 Transformer 编码层 (Section 4.3.1 & Figure 3b)
# ==========================================
class VariatePatchingEncoderLayer(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, patch_size: int, dropout: float = 0.1):
        super().__init__()
        self.patch_size = patch_size
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.dropout1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def _variate_patch(self, z: torch.Tensor) -> Tuple[torch.Tensor, int]:
        """z: (B, C, d) -> z_patch: (B, N, d), N = ceil(C / P)"""
        B, C, D = z.shape
        P = min(self.patch_size, C)
        N = math.ceil(C / P)
        pad_len = N * P - C

        if pad_len > 0:
            # 使用掩码精确计算尾部不足 P 个变量的均值，避免零填充稀释信号
            z_pad = F.pad(z, (0, 0, 0, pad_len), value=0.0)
            mask = torch.ones((1, C, 1), device=z.device, dtype=z.dtype)
            mask_pad = F.pad(mask, (0, 0, 0, pad_len), value=0.0)

            z_reshaped = z_pad.view(B, N, P, D)
            mask_reshaped = mask_pad.view(1, N, P, 1)
            z_patch = z_reshaped.sum(dim=2) / mask_reshaped.sum(dim=2).clamp_min(1.0)
        else:
            z_patch = z.view(B, N, P, D).mean(dim=2)

        return z_patch, P

    def _variate_unpatch(self, z_patch: torch.Tensor, P: int, C: int) -> torch.Tensor:
        """z_patch: (B, N, d) -> 复制展开并截断回 (B, C, d)"""
        return z_patch.repeat_interleave(P, dim=1)[:, :C, :]

    def forward(self, z: torch.Tensor, enable_patching: bool = True) -> torch.Tensor:
        B, C, _ = z.shape
        if enable_patching and self.patch_size > 1:
            z_patch, P = self._variate_patch(z)
            u = self.norm1(z_patch)
            attn_out, _ = self.attn(u, u, u, need_weights=False)
            delta = self._variate_unpatch(self.dropout1(attn_out), P=P, C=C)
        else:
            # 用于支持论文 Table 3 中的 w/o PiT / w/o PiI 消融实验
            u = self.norm1(z)
            attn_out, _ = self.attn(u, u, u, need_weights=False)
            delta = self.dropout1(attn_out)

        z = z + delta
        z = z + self.ffn(self.norm2(z))
        return z


# ==========================================
# 5. 多分位数傅里叶基解码器 (Section 4.3.2 & 4.4)
# ==========================================
class MultiQuantileFourierDecoder(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_quantiles: int,
        pred_length_base: int = 720,
        num_freq_bins: Optional[int] = None,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_quantiles = num_quantiles
        max_bins = d_model // 2 + 1
        self.K = min(num_freq_bins or max_bins, max_bins)

        # Eq. (10): 分位数特定参数 W_q ∈ R^(|Q| × d), b_q ∈ R^(|Q|)
        self.W_q = nn.Parameter(torch.ones(num_quantiles, d_model))
        self.b_q = nn.Parameter(torch.zeros(num_quantiles))

        # 频域系数微调权重 (使网络灵活调节正余弦基幅值)
        self.real_scale = nn.Parameter(torch.ones(1, 1, 1, self.K))
        self.imag_scale = nn.Parameter(torch.ones(1, 1, 1, self.K))

        # Eq. (8): 可学习离散角频率 ω_k (初始化覆盖预测尺度的标准角频率)
        init_omega = 2.0 * math.pi * torch.arange(self.K, dtype=torch.float32) / float(pred_length_base)
        self.omega = nn.Parameter(init_omega)

    def forward(self, z_tilde: torch.Tensor, pred_len: int) -> torch.Tensor:
        """
        z_tilde: (B, C, d)
        pred_len: 任意目标预测步长 H
        返回: (B, |Q|, C, H)
        """
        # 1. 投影至分位数隐张量 G: (B, |Q|, C, d)
        G = (
            z_tilde.unsqueeze(1) * self.W_q.view(1, self.num_quantiles, 1, self.d_model)
            + self.b_q.view(1, self.num_quantiles, 1, 1)
        )

        # 2. Eq. (7): 沿隐特征维 d 执行正交归一化 DFT
        with torch.amp.autocast(device_type=z_tilde.device.type, enabled=False):
            F_complex = torch.fft.rfft(G.float(), dim=-1, norm="ortho")[..., :self.K]
            re_F = F_complex.real * self.real_scale
            im_F = F_complex.imag * self.imag_scale

            # 3. Eq. (8): 构造未来时间步 t = 1..H 的正余弦基并合成预测
            t = torch.arange(1, pred_len + 1, device=z_tilde.device, dtype=torch.float32)  # (H,)
            phase = self.omega.unsqueeze(1) * t.unsqueeze(0)  # (K, H)
            cos_basis = torch.cos(phase)                      # (K, H)
            sin_basis = torch.sin(phase)                      # (K, H)

            scale = 1.0 / math.sqrt(self.K)
            z_hat = scale * (torch.matmul(re_F, cos_basis) + torch.matmul(im_F, sin_basis))

        return z_hat.to(z_tilde.dtype)


# ==========================================
# 6. ConFlux 完整主体模型
# ==========================================
class ConFlux(nn.Module):
    def __init__(self, config: ConFluxConfig):
        super().__init__()
        self.config = config
        self.revin = RevIN()
        self.sorter = VariateSorter(
            mi_bins=config.mi_bins,
            trend_kernel=config.trend_kernel,
            anomaly_z_thresh=config.anomaly_z_thresh,
        )

        # Section 4.2: 共享变量嵌入层 W_e ∈ R^(d × L)
        self.variate_embedding = nn.Linear(config.context_length, config.d_model)

        # Section 4.3.1: 变量分块 Transformer 编码器
        self.layers = nn.ModuleList([
            VariatePatchingEncoderLayer(
                d_model=config.d_model,
                num_heads=config.num_heads,
                d_ff=config.d_ff,
                patch_size=config.patch_size,
                dropout=config.dropout,
            )
            for _ in range(config.num_layers)
        ])
        self.final_norm = nn.LayerNorm(config.d_model)

        # Section 4.3.2: 多分位数傅里叶基解码器
        self.decoder = MultiQuantileFourierDecoder(
            d_model=config.d_model,
            num_quantiles=len(config.quantiles),
            pred_length_base=config.pred_length_base,
            num_freq_bins=config.num_freq_bins,
        )

    def _align_lookback_fourier(self, x: torch.Tensor) -> torch.Tensor:
        """Appendix K: 当推理输入长度 L_in != context_length 时，通过傅里叶基重采样对齐长度"""
        B, L_in, C = x.shape
        L_target = self.config.context_length
        if L_in == L_target:
            return x
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            spec = torch.fft.rfft(x.float(), dim=1, norm="ortho")
            x_resampled = torch.fft.irfft(spec, n=L_target, dim=1, norm="ortho")
        return x_resampled.to(x.dtype)

    def forward(
        self,
        x: torch.Tensor,
        pred_len: int,
        enable_sorting: bool = True,
        enable_patching: bool = True,
        precomputed_perm: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        return_normalized: bool = False,
    ) -> dict:
        """
        x: (B, L_in, C)
        pred_len: 目标预测长度 H (支持任意整数)
        返回字典包含:
          - quantiles_pred: 反归一化后的分位数预测 (B, |Q|, H, C)
          - point_pred: 中位数 (q=0.5) 点预测 (B, H, C)
          - quantiles_norm: 归一化空间下的分位数预测 (用于计算训练 Loss)
          - revin_stats: (mean, std)
        """
        B, _, C = x.shape

        # 1. RevIN 归一化
        x_norm, mean, std = self.revin.normalize(x)

        # 2. 适配任意历史窗口长度至 L = 2048
        x_aligned = self._align_lookback_fourier(x_norm)  # (B, L, C)

        # 3. 变量重排
        if precomputed_perm is not None:
            perm, inv_perm = precomputed_perm
            x_sorted = torch.gather(x_aligned, dim=2, index=perm.unsqueeze(1).expand(-1, x_aligned.shape[1], -1))
        elif enable_sorting:
            x_sorted, perm, inv_perm = self.sorter(x_aligned)
        else:
            perm = torch.arange(C, device=x.device).unsqueeze(0).expand(B, C)
            inv_perm = perm
            x_sorted = x_aligned

        # 4. 变量嵌入: (B, L, C) -> (B, C, L) -> (B, C, d)
        z = self.variate_embedding(x_sorted.transpose(1, 2))

        # 5. 变量分块 Transformer 编码器
        for layer in self.layers:
            z = layer(z, enable_patching=enable_patching)
        z_tilde = self.final_norm(z)  # (B, C, d)

        # 6. 多分位数傅里叶基解码: (B, |Q|, C, H)
        z_hat_sorted = self.decoder(z_tilde, pred_len=pred_len)

        # 7. 逆排列还原原始通道顺序: (B, |Q|, C, H) -> (B, |Q|, H, C)
        Q_num = z_hat_sorted.shape[1]
        inv_idx = inv_perm.view(B, 1, C, 1).expand(B, Q_num, C, pred_len)
        z_hat_unsorted = torch.gather(z_hat_sorted, dim=2, index=inv_idx).transpose(2, 3)

        # 8. RevIN 反归一化
        y_hat = self.revin.denormalize(z_hat_unsorted, mean, std)

        # 提取 q = 0.5 中位数作为默认点预测
        median_idx = self.config.quantiles.index(0.50)
        point_pred = y_hat[:, median_idx, :, :]

        out = {
            "quantiles_pred": y_hat,
            "point_pred": point_pred,
            "revin_stats": (mean, std),
        }
        if return_normalized:
            out["quantiles_norm"] = z_hat_unsorted
        return out


# ==========================================
# 7. 多分位数 Pinball Loss (Section 4.4, Eq. 9)
# ==========================================
class MultiQuantileLoss(nn.Module):
    def __init__(self, quantiles: Tuple[float, ...]):
        super().__init__()
        q_tensor = torch.tensor(quantiles, dtype=torch.float32).view(1, len(quantiles), 1, 1)
        self.register_buffer("q", q_tensor)

    def forward(self, pred_quantiles: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        pred_quantiles: (B, |Q|, H, C) (归一化空间预测)
        target: (B, H, C) (使用相同 RevIN mean/std 归一化后的真实目标)
        """
        target_exp = target.unsqueeze(1)  # (B, 1, H, C)
        err = target_exp - pred_quantiles
        loss = torch.maximum(self.q * err, (self.q - 1.0) * err)
        return loss.sum(dim=1).mean()


# ==========================================
# 8. 最小可运行自检脚本
# ==========================================
if __name__ == "__main__":
    cfg = ConFluxConfig.from_variant("base")
    model = ConFlux(cfg)
    criterion = MultiQuantileLoss(cfg.quantiles)

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"ConFlux-Base Trainable Parameters: {num_params / 1e6:.2f}M")  # ~29.38M

    # 测试任意输入长度 (L_in=512 != 2048)、非整除变量数 (C=37, P=16) 与任意预测步长 (H=96)
    B, L_in, C, H = 2, 512, 37, 96
    dummy_x = torch.randn(B, L_in, C)
    dummy_y = torch.randn(B, H, C)

    outputs = model(dummy_x, pred_len=H, return_normalized=True)
    mean, std = outputs["revin_stats"]
    norm_y = (dummy_y - mean) / std
    loss = criterion(outputs["quantiles_norm"], norm_y)
    loss.backward()

    print("Point forecast shape:", outputs["point_pred"].shape)         # (2, 96, 37)
    print("Quantile forecast shape:", outputs["quantiles_pred"].shape)  # (2, 21, 96, 37)
    print("Training Pinball Loss:", loss.item())
```

---

## 7. 模型规格、数据集与实验超参数配置

### 7.1 四档模型尺寸规格（Table 5）

| 模型变体 | Patch Size ($P$) | Context Length ($L$) | Base Pred ($F$) | Layers ($L_{\text{layers}}$) | MHA Heads | $d_{\text{model}}$ | $d_{ff}$ | 参数量 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $\text{ConFlux}_{\text{Mini}}$ | 16 | 2048 | 720 | 3 | 4 | 256 | 512 | **3M** |
| $\text{ConFlux}_{\text{Small}}$ | 16 | 2048 | 720 | 6 | 6 | 336 | 768 | **9M** |
| $\text{ConFlux}_{\text{Base}}$ *(默认)* | 16 | 2048 | 720 | 9 | 8 | 512 | 2048 | **29M** |
| $\text{ConFlux}_{\text{Large}}$ | 16 | 2048 | 720 | 12 | 12 | 768 | 3072 | **87M** |

### 7.2 预训练语料构成（Section 5.1）
预训练语料采用 **“6 大真实高维跨领域数据集 + 合成多变量数据”** 混合方案：
1. **交通领域**：`LargeST` (Liu et al., 2023)
2. **能源领域**：`Meter` (Ni et al., 2025)、`Wind` (Wu et al., 2023b)
3. **气候环境领域**：`Air Quality` (Ni et al., 2025)、`ERA5` / WeatherBench 2 (Rasp et al., 2024)
4. **互联网运维领域**：`Atec` (Ni et al., 2025)
5. **合成增强数据**：基于 Chronos 提出的 `KernelSynth` 高斯过程核合成技术扩展的多变量合成序列（注入可控的周期、趋势及跨通道协方差结构）。

### 7.3 训练超参数设置（Appendix G）
- **硬件与批次**：8 张大显存 GPU（如 8 × A100/H100 80GB），单卡 Batch Size = `32`（全局 Batch Size = `256`）。
- **预训练变量数统一**：预处理阶段将多源数据集统一采样/对齐为 $C = 1000$ 个变量，历史窗口 $L = 2048$，预测窗口 $H = 720$。
- **优化器与学习率**：学习率固定为 `1e-3`（使用 AdamW 时建议搭配梯度裁剪 `max_norm=1.0` 与短暂 Warmup 防止高维序列初期震荡），预训练共 **3 个 Epoch**。
- **分位数设置**：21 个分位数水平训练；下游评估指标为目标维度预测步上的 **MSE** 和 **MAE**（按标准 TSLib / Informer 协议在测试集标准化尺度上评估）。

### 7.4 下游评测的 25 个公开基准（Section 5.2, Appendix D & I）
1. **长序列预测（7 个，预测步长 $H \in \{96, 192, 336, 720\}$）**：`ETTh1`, `ETTh2`, `ETTm1`, `ETTm2`, `Weather` ($C=21$), `Solar` ($C=137$), `Electricity/ECL` ($C=321$)。
2. **短序列交通预测（4 个，预测步长 $H \in \{12, 24, 48, 96\}$）**：`PEMS03` ($C=358$), `PEMS04` ($C=307$), `PEMS07` ($C=883$), `PEMS08` ($C=170$)。
3. **高维可扩展性评测（14 个，来自 U-Cast 基准，主要用于 From-scratch 验证）**：`Air`, `Measles`, `SP500`, `Atec`, `Neurolib`, `Meter`, `SIRS`, `M5`, `Temp`, `Wind`, `Solar`, `Mobility`, `Traffic-CA`, `Wiki-20k`（高达两万维变量，用于验证不发生 OOM）。

---

## 8. 分阶段复现路线图与验证基准（Checklist）

由于完整构建 6 大高维预训练语料加 `KernelSynth` 需要较大存储与多卡资源，推荐按**由浅入深的三个阶段**推进复现与对标验收：

### 阶段一：单数据集 From-Scratch 架构验证（单卡即可完成）
无需预训练语料，直接在标准基准数据集上从头训练 `ConFlux-Base`（或针对小数据集调小 `patch_size`，如论文 Appendix J 在 `ETTm2` $C=7$ 上测试 $P \in \{2, 4, 8\}$），对标论文 **Table 6 & Table 7** 的四个平均步长结果：

| 数据集 | 步长集合 $H$ | 论文 From-Scratch 目标 MSE | 论文 From-Scratch 目标 MAE |
| :--- | :---: | :---: | :---: |
| **ETTh1** | $\{96, 192, 336, 720\}$ 平均 | `0.430` | `0.428` |
| **ETTh2** | $\{96, 192, 336, 720\}$ 平均 | `0.363` | `0.391` |
| **ETTm1** | $\{96, 192, 336, 720\}$ 平均 | `0.379` | `0.385` |
| **ETTm2** | $\{96, 192, 336, 720\}$ 平均 | `0.272` | `0.317` |
| **Weather** | $\{96, 192, 336, 720\}$ 平均 | `0.239` | `0.262` |
| **Solar** | $\{96, 192, 336, 720\}$ 平均 | `0.207` | `0.242` |
| **Electricity** | $\{96, 192, 336, 720\}$ 平均 | `0.159` | `0.250` |
| **PEMS04** | $\{12, 24, 48, 96\}$ 平均 | `0.079` | `0.181` |
| **PEMS07** | $\{12, 24, 48, 96\}$ 平均 | `0.070` | `0.167` |

**阶段一必做诊断**：
- [ ] **可视化排序矩阵（对标 Figure 6 & Appendix R）**：在 `Solar` ($C=137$) 或 `Weather` ($C=21$) 上绘制重排前后的关联矩阵 $A$ 热力图，确认重排后高相关性明显向主对角线聚集呈带状分布（Banded Structure）。
- [ ] **高维显存压力测试（对标 Figure 5 & Table 8）**：构造 $C \in \{32, 64, 128, 256, 512, 1024\}$ 的输入测试峰值显存，确认在 $C=1024, P=16$ 时推理峰值显存低于 `1.5 GB`。

### 阶段二：模块消融验证（对标 Table 3）
确认三个核心开关均带来正向收益（若任意一项关掉反而变好，说明对应实现有 Bug）：
- [ ] `w/o Sort`（`enable_sorting=False`）：关闭 Fiedler 排序后，MSE 应出现一致退化（例如 `ETTh1` Zero-shot MSE 从 `0.378` 退化至 `0.397`，`Weather` 从 `0.229` 退化至 `0.240`）。
- [ ] `w/o PiT`（训练时 `enable_patching=False`）：关闭训练分块不仅速度变慢，而且因丧失分组归纳偏置，性能显著下降（`ETTh1` 退化至 `0.418`）。
- [ ] `w/o PiI`（仅推理时 `enable_patching=False`）：验证训练与推理分块一致性。

### 阶段三：大规模多源预训练与 Zero-Shot / 微调评测
构建 6 大预训练数据集 + `KernelSynth` 管道，按 $C=1000, L=2048, H=720$ 预训练 3 个 Epoch 后，零样本直接推理目标数据集，对标论文 **Table 1 & Table 2**：
- [ ] **长序列 Zero-Shot 平均 MSE 对标**：`ETTh1: 0.378` | `ETTh2: 0.309` | `ETTm1: 0.314` | `ETTm2: 0.242` | `Weather: 0.229` | `Solar: 0.162` | `Electricity: 0.165`
- [ ] **短序列 Zero-Shot 平均 MSE 对标**：`PEMS03: 0.085` | `PEMS04: 0.090` | `PEMS07: 0.071` | `PEMS08: 0.132`
- [ ] **域内微调（In-domain Fine-tuning, Table 4）**：加载预训练权重在下游训练集微调，确认相比 Zero-shot 进一步下降（如 `ETTm2` MSE 从 `0.242` 降至 `0.205`，`Weather` 从 `0.229` 降至 `0.206`）。
