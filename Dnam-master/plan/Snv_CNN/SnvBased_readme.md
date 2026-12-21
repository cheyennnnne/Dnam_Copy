
---

# R5：SNV-Centric CNN（Binary-Pulse + Radial-Attention）

## 0. 目标与要点

* **核心目标**：以 **SNV 为中心**建模 20,480bp 序列对表达变化 `z` 的影响，避免 SNV 信号被稀释。
* **两大关键**

  1. **二值脉冲通道**：在 SNV 处产生强“脉冲”定位信号；
  2. **径向注意力池化**：以 SNV 为原点，根据**相对距离与方向**对全序列特征进行加权聚合（替代均值池化）。
* **结构**：近端**不降采样**（高分辨局部卷积），远端**轻量空洞卷积**捕获长程效应；是否对远端做轻下采样，可通过 `GLOBAL_STRIDE` 控制（`0`=禁用）。

---

## 1. 数据接口与输入张量构造（在 `dataset.py`）

设 `X_ref, X_alt ∈ [B, L, 4]`（one-hot），`i = snv_idx`（0-based；正链 10240，负链 10238），`tss_dist`、`strand`（{0:'+',1:'−'}）。

### 1.1 通道构造（默认 11 通道）

1. **上下文 `C_ctx`（8通道）**：`concat([X_ref, X_alt]) → [B,L,8]`
2. **二值脉冲 `d1`（1通道，*只在 SNV 处为 1*）**：

   ```python
   # 关键修正：不能 sum(diff)；用 L1 的 0.5 倍得到 {0,1}
   d1 = 0.5 * (X_alt - X_ref).abs().sum(dim=-1, keepdim=True)   # [B,L,1]
   # SNV 处为 1，其余为 0
   ```
3. **软扩散差分 `Δ_soft`（1通道，半径 R=128）**——可打开以利于收敛：
   `Δ_soft = tri_or_gauss_mask(center=i, radius=128) * d1  # [B,L,1]`
4. **中心脉冲 `center`（1通道）**：`center[:,i,0] = 1`，其余 0。

**拼接**（再转置到 `[B,C,L]` 进 CNN）：
`X_in = concat([C_ctx, d1, Δ_soft, center])  # [B, L, 11] → permute(0,2,1)`

> 注：若显存吃紧，可去掉 `X_alt`（仅保留 `X_ref`）或关闭 `Δ_soft`。

### 1.2 条件编码（在 `dataset.py` 或 `model` 内做皆可）

* `tss_dist` → **分桶**（对数/分段）→ `Emb_tss`
* `strand` → `Emb_strand`
* 组合得到全局条件 `c = Emb_tss ⊕ Emb_strand  ∈ ℝ^{d_c}`

---

## 2. 模型总体（在 `model.py`）

```
X_in[B,11,L]
 ├─► LocalBranch (±W, stride=1, HDC/ASPP) ──► RadialAttentionPool ──► h_local
 ├─► GlobalBranch (Dilated Pyramid, 可选轻下采样 S) ────────────────► Radial/Attn Pool ──► h_global
 └─► c = Emb(tss) ⊕ Emb(strand)

GatedFuse(h_local, h_global, c) ──► Head(MLP)([⋯ ⊕ c]) ──► ẑ
```

### 2.1 LocalBranch（近端高分辨，不降采样）

* **裁剪**：`X_loc = Crop(X_in, i, W_LOCAL)` → `[B, 11, 2W+1]`，默认 `W_LOCAL=1024`。
* **干路**：`ResDWS-Block`（DWConv k=3, groups=in_ch → PW 1×1，**GroupNorm + SiLU**，残差）×2~3
* **扩感受野**：**HDC**（dilation 序列互素循环 `1,2,5`）×3~4 **或** 并行 **ASPP-1D**（rates `1,2,4,8,16`）。
* **径向注意力池化**（核心）：

  * 局部坐标 `u = −W…+W`；构造 `rad(u) = Emb(|u|, sign(u))`。
  * 用轻量注意力得权重 `α_u`：
    [
    \alpha_u = \text{softmax}*u\big(q^\top,[K,\text{rad}(u)]\big),
    \quad h*{\text{local}}=\sum_u \alpha_u , F_u
    ]
    其中 `F_u` 是局部特征序列，`q,K` 为可学习投影（或把 `c` 拼进 key/query）。
  * **要点**：池化是**相对 SNV 的径向加权**，不是简单 mean/max。

### 2.2 GlobalBranch（远端空洞卷积；是否下采样可选）

* **两种模式（config 开关）**

  * **NO-DS 模式**（`GLOBAL_STRIDE=0`）：直接在 `X_in` 上堆 **HDC + ASPP-1D**（rates 可大：`2,4,8,…,1024`），显存高但“零信息损失”。
  * **轻下采样模式**（默认 `GLOBAL_STRIDE=20` → `L' = 1024`）：使用 2~3 层小 stride（如 `[2,2,5]`）的 DWSConv 得到 `P ∈ [B,Cg,L']`。
* **径向 FiLM（推荐）**：对每个位置 p（NO-DS：以碱基为单位；DS：以 patch 为单位）计算 `Δ = p − p_snv`（或 `p − floor(i/S)`）；
  `γ_p,β_p = MLP( Emb(|Δ|,signΔ) ⊕ c )`；`Feat'_p = γ_p ⊙ Feat_p + β_p`。
* **Dilated Pyramid**：在 Feat'/P' 上堆 **ASPP-1D**（DS 下 `rates` 取 `{4,8,16,32,64}`；NO-DS 下更大）或再叠 HDC×2~3。
* **远端池化**：同样用**径向注意力/带先验注意力池化**（切记不要 mean）；得到 `h_global`。

### 2.3 融合与读出

* **门控融合**：
  [
  g=\sigma\big(\text{MLP}([h_{\text{local}}\oplus h_{\text{global}}\oplus c])\big),
  \quad h=g\cdot h_{\text{local}}+(1-g)\cdot h_{\text{global}}
  ]
* **Head**：`ẑ = MLP([h ⊕ c]) → 1`（dropout=0.1）。

---

## 3. 损失、优化与日志（在 `train.py` / LightningModule）

* **Loss**：
  [
  \mathcal{L} = \text{MSE}(ẑ,z) + \lambda,(1-\text{Pearson}(ẑ,z)),\quad \lambda=0.1
  ]
  （反对称正则先关，待 Pearson 起量再加 0.02–0.05）
* **优化**：AdamW（`lr=2e-4, wd=1e-2`）+ Cosine（warmup 10%）或 OneCycle。
* **归一化/激活**：**GroupNorm/LayerNorm + SiLU/GELU**（小 batch 禁用 BN）。
* **关键日志**：

  * `pred_std / tgt_std`（>0.4 表示已脱离均值塌陷）
  * `val_all/pearson`
  * `radial_peak_local / radial_peak_global`（径向注意力是否集中在合理半径）
  * （可选）`snv_token_gain`：`F[i]`/全局均值

---

## 4. 配置建议（在 `config.py`）

```python
# 输入通道
USE_SOFT_DIFF = True
SOFT_RADIUS = 128

# 近端
W_LOCAL = 1024
LOCAL_CH = 256
LOCAL_HDC_LAYERS = 4
LOCAL_ASPP_RATES = [1,2,4,8,16]

# 远端
GLOBAL_STRIDE = 20      # 0 表示 NO-DS 全序空洞；10/20 轻下采样
GLOBAL_CH = 256
GLOBAL_ASPP_RATES = [4,8,16,32,64]  # NO-DS 可扩到 1024

# 径向/条件
RADIAL_EMB_DIM = 64
COND_DIM = 128          # Emb_tss + Emb_strand → MLP 到 COND_DIM

# 融合/读出
FUSION_HIDDEN = 256
HEAD_MLP = [256, 128, 1]
HEAD_DROPOUT = 0.1

# 训练
LR = 2e-4
WEIGHT_DECAY = 1e-2
LAMBDA_PEARSON = 0.10
MAX_EPOCHS = 20
```

---

## 5. 关键模块伪码（仅核心逻辑）

### 5.1 二值脉冲与输入拼接（`dataset.py`）

```python
# X_ref, X_alt: [B,L,4]; i=snv_idx
d1 = 0.5 * (X_alt - X_ref).abs().sum(-1, keepdim=True)   # [B,L,1], SNV=1
if USE_SOFT_DIFF:
    m = radial_triangle_mask(L, center=i, radius=SOFT_RADIUS)  # [B,L,1]
    dsoft = m * d1
else:
    dsoft = zeros_like(d1)

center = zeros_like(d1); center[:, i, 0] = 1
X_in = concat([X_ref, X_alt, d1, dsoft, center], dim=-1)  # [B,L,11]
```

### 5.2 径向注意力池化（`model.py`）

```python
def radial_attention_pool(F, i, embed_rad, cond=None):
    # F: [B, L_or_2W+1, C]; i: center index (or 0 if cropped)
    # rad_embed(|Δ|, signΔ) → [L, d_r]; cond → [B, d_c]
    delta = positions - i
    R = embed_rad(abs(delta), sign(delta))          # [L, d_r]
    K = proj_k(R)                                   # [L, d_k]   # 可把 cond 拼进来
    Q = proj_q(cond) if cond is not None else q0    # [B, d_k]
    A = softmax( (F @ Wv @ K.T) · Q / sqrt(d_k), dim=1 )  # [B, L]
    h = (A.unsqueeze(-1) * F).sum(dim=1)            # [B, C]
    return h
```

### 5.3 远端 FiLM（patch 或 base 级）

```python
def film(feat, delta, cond):  # feat: [B,L',C]; delta: [B,L']; cond: [B,d_c]
    R = embed_rad(abs(delta), sign(delta))          # [B,L',d_r]
    C = repeat(cond, L')                            # [B,L',d_c]
    H = mlp_film_input(concat([R, C], -1))          # [B,L',h]
    gamma, beta = mlp_gamma(H), mlp_beta(H)         # [B,L',C]
    return gamma * feat + beta
```

---

## 6. 训练与验证流程（`train.py / infer.py`）

* **DataModule** 不变（仅多返回拼接后的 `X_in` 与元信息）。
* **LightningModule**：

  * `forward`：`X_in → LocalBranch → h_local`；`X_in → GlobalBranch → h_global`；融合→Head→`ẑ`
  * `training_step/validation_step`：记录 MSE、Pearson 与上述诊断指标；保存 `val_all/pearson` 最优 ckpt。
* **测试**：与 R1/R2 一致，报 `test_all/mse`、`test_all/pearson` 与分染色体指标（若有）。

---

## 7. 第一轮实验清单（强烈建议一次性跑完）

1. `GLOBAL_STRIDE = 0 / 20`（NO-DS vs 轻下采样）
2. `USE_SOFT_DIFF = True / False`（看收敛速度与 Pearson）
3. 远端池化：**径向注意力** vs（错误对照）**mean pool**（应显著差）
4. 近端骨干：HDC vs ASPP vs HDC+ASPP
5. `W_LOCAL = 512 / 1024`
6. `LAMBDA_PEARSON = 0 / 0.1 / 0.2`

---

## 8. 风险与兜底

* **显存压力**（NO-DS + ASPP rates 很大时）：可切到 `GLOBAL_STRIDE=20`；或减少 ASPP 分支数；或只在 Global 用 `X_ref + d1 + center`。
* **径向注意力无收敛**：在 early epoch 里把 `rad_embed` 改为**固定三角权重** warm-up（几轮）后切回可学习注意力。
* **梯度稀疏**：打开 `Δ_soft`；在 Local 多堆几层 `dilation=1` 的 ResDWS 以增强局部耦合。

---

### 一句话总结

这版 **R5：Binary-Pulse + Radial-Attention** 把 **SNV 定位** 与 **相对距离聚合**做成硬件件：

* 二值脉冲 `d1` 在 SNV 处形成强锚点；
* 全序特征通过**径向注意力**以 SNV 为中心做加权汇聚；
* 近端用高分辨卷积，远端用空洞金字塔；
* `tss_dist/strand` 作为条件（FiLM + 融合）贯穿全网。

