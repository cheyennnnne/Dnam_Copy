## DNA 突变对基因表达影响预测：**CNN + Transformer-Encoder Hybrid** 实现方案（Lightning版）

------

# 0. 数据与总体设定

- **训练集**：`train/chr{1..19}.pt`（其余 train/* 全纳入）
- **验证/测试集（同一套）**：`test/chr20.pt`（1665） + `test/chr21.pt`（625） + `test/chr22.pt`（1419）
  - **用途**：
    - 训练中：**dev** 评估与早停（就在这套 test 上跑）
    - 训练后：**最终报告**（仍在这套 test 上，给出分染色体与合并指标）
  - 注：这会产生“验证-测试同源”的**评估偏置**；这是你明确接受的约束，方案照做。
- **每条样本字段**
  - `x_ref: float[L,4]`，`x_alt: float[L,4]`（L≈20480）
  - `tss_dist: int/float`（到 TSS 的 signed 距离）
  - `strand: {'+', '-'}`
  - `z: float`（目标）
- **SNV 位置（重要约定）**
  - **不做反向互补统一方向**（为严格遵循赛事方定义），直接按 `strand` 使用固定索引：
    - `snv_idx = 10241` 若 `strand='+'`
    - `snv_idx = 10239` 若 `strand='-'`
  - 后续一切相对位置、掩码、[SNV] token 构造**都基于该固定索引**，不再用 `argmax(x_alt−x_ref)` 去推断。

------

# 1. 特征工程与下采样（保持核心思想，但以“固定 SNV 索引”为基准）

## 1.1 SNV 掩码（多尺度）

- 以 `snv_idx` 为中心构造多尺度权重（半径举例：8、32、128 bp；三角或高斯核相加后归一化），得到 `m ∈ R^{L,1}`。
- 不做统一链方向，因此**正/负链的 snv_idx 不同**，但掩码构造一致。

## 1.2 相对位置编码（以 SNV 为原点）

- `pos_rel[i] = i - snv_idx`（整数，可负），bucket 化（例如：0、±1–2、±3–5、…、±>4096），映射到可学习 embedding（后加到 patch token）。

## 1.3 差分输入与特征级差分

- **输入级差分**：`x_diff = x_alt - x_ref`（不做推断 SNV，只用于直观差异）
- **共享 CNN 后的特征级差分**：`D = H_alt - H_ref`（见 §2.1）

## 1.4 金字塔式下采样（必要）

- 目标把 `L≈20480` 压到 `L'∈[256,512]`，典型设 `L'≈320`（总 stride≈64）。
- 结构：3 层 Depthwise-Separable Conv1D（stride `[4,4,4]`；kernel `[15,31,31]`；dilation `[1,2,4]`），层间可加 overlap pooling，后接 GELU+LayerNorm。
- 将 `m` 与 `pos_rel` 同步对齐为下采样长度：`M ∈ R^{L',1}`、`pos_rel' ∈ Z^{L'}`。

------

# 2. 模型架构（串行主干 + 轻旁路）

```
x_ref, x_alt
  └─ F_shared (三层金字塔 CNN, 权重共享) → H_ref, H_alt ∈ R^{L'×d0}

x_diff = x_alt - x_ref
  └─ Conv1x1/小卷积 → E_diff ∈ R^{L'×d1}

特征级差分：D = H_alt - H_ref
差分融合：D_fuse = Concat(D, E_diff) → Conv1x1 → R^{L'×d}
SNV 放大：D_local = (1 + α·M) ⊙ D_fuse + β·Conv1x1(D_fuse)

Patch token：P = Proj(Concat(H_ref, H_alt, D_local)) + PE_rel_to_snv  ∈ R^{L'×d}

全局 token：
  [SNV]：在“高分辨率旁路”对 D（SNV±w）做加权池化 → R^d
  [CLS]：learnable（或对 P 全局池化再投影） → R^d
  [TSS]：Emb(bucket(tss_dist)) → R^d

输入序列：SEQ = [CLS] [SNV] [TSS] P_1 ... P_{L'}
  └─ Transformer Encoder（局部滑窗注意力 + 三全局 token 全连 + TSS 偏置）

读出：concat(H_SNV, H_CLS, H_TSS) → MLP → ẑ
```

------

# 3. 各模块设计细节与默认超参

## 3.1 共享 CNN（F_shared）

- **输入**：`x ∈ R^{L×4}`
- **输出**：`H ∈ R^{L'×d0}`，`d0=128/192`
- **Block**（每层）：DepthwiseConv1D(k=15/31/31, stride=4, dilation=1/2/4) → Pointwise(1×1) → GELU → LayerNorm → 残差（通道对齐）

> 共享：`H_ref = F_shared(x_ref)`，`H_alt = F_shared(x_alt)`（同权重）。

## 3.2 差分与门控

- `E_diff = Conv1x1(x_diff↓)`（把输入差分对齐到 `L'×d1`，如 `d1=64`）
- `D = H_alt - H_ref`
- `D_fuse = Conv1x1(Concat(D, E_diff)) → R^{L'×d}`（`d=256/384`）
- `D_local = (1 + α·M) ⊙ D_fuse + β·Conv1x1(D_fuse)`（默认 `α=3.0`，`β=0.2`）

## 3.3 Patch token 与相对位置

- `P = Proj([H_ref, H_alt, D_local]) + Emb(pos_rel')`
- 相对位置编码为**主位置编码**（与 SNV 对齐）。可叠加 ALiBi/RoPE（可选）。

## 3.4 三个全局 token

- **[SNV]**：在**高分辨率旁路**（不降采样或降采样更少的一支）对 `D` 的 `±w`（例：512 bp）窗口做掩码池化（权重来自原分辨率 `m`），再线性投影到 `R^d`。
- **[CLS]**：可训练向量；或 `mean/max(P)` 再线性投影。
- **[TSS]**：`tss_bucket → Emb → R^d`；并生成**注意力偏置**：
  - 对 `(q=[SNV], k=[TSS])` 或 `(q=[TSS], k=patch)` 添加 `bias=g(tss_bucket)`（可学标量/向量，经广播到头）。

## 3.5 Transformer Encoder（稀疏注意力）

- 层数 `N=4~6`；`d=384`；`heads=6`；FFN=GEGLU（隐层≈4d）；Pre-LN；Dropout=0.1
- **注意力掩码**：
  - patch 采用**局部滑窗**（window=128/256）；
  - `[CLS]/[SNV]/[TSS]` 与所有 token 全连；
- **注意力偏置**：把 TSS 先验注入（提升 `[SNV]↔[TSS]` 及与靠近 TSS 的 patch 的交互）。

## 3.6 读出头

- 从 Encoder 输出中取前 3 个位置的隐藏态：`h_cls, h_snv, h_tss`
- 读出：`ẑ = MLP([h_snv ⊕ h_cls ⊕ h_tss]) → R^1`（2–3 层 FC，GELU，Dropout=0.1）

------

# 4. 训练与评估逻辑（“test 兼做 dev 与 test”）

> **你明确要求：没有独立验证集**。因此：
>
> - **dev（早停）**：每个 epoch 结束，在 **合并 test（chr20+chr21+chr22）** 上评估并用于早停/保存最佳；
> - **最终报告**：训练结束后，在同一合并 test 上**再次**评估，并同时给出分染色体指标。

## 4.1 损失函数

- 主损失：`L_mse = MSE(ẑ, z)`
- 相关性项：`L_corr = 1 - Pearson(ẑ, z)`（稳定实现：中心化+归一化+ε）
- 反对称正则（可选）：对 batch 的 50% 做 `(alt,ref, -z)` 交换，另算一次前向并加
  - `L_sym = mean(| f(alt,ref) + f(ref,alt) |)`
- 总损失：`L = L_mse + 0.1·L_corr + 0.05·L_sym`（`L_sym` 如不做 swap 则置 0）

> 注：既然 dev= test，同一集合多次评估会有**过拟合于 dev**的风险；若担心，可把 `L_sym` 与相对位置编码作为正则化手段。

## 4.2 优化与调度

- 优化器：AdamW（lr=1e-4，wd=0.01）
- 调度：Cosine Annealing 或 OneCycleLR
- 精度：bf16 / fp16
- 批量：受显存限制 `batch=2–8`，**梯度累积**到等效 32
- 内存优化：Transformer 层启用 **gradient checkpointing**；可选 FlashAttention-2；`torch.compile`（2.3+）

## 4.3 Lightning 钩子（要点）

- `training_step`：按 §4.1 计算总损失（如启用 swap，内部拼 batch 再合并损失）
- `on_validation_epoch_end`（或 `validation_step`）：
  - **这里直接用“合并 test loader”当 dev loader**
  - 统计并 log：`MSE_all、Pearson_all`；同时分 chr20/21/22（可通过样本元数据聚合）
  - 早停依据：`Pearson_all`（主）与 `MSE_all`（辅）
- `test_step`：与 dev 同样的汇总逻辑；报告：
  - `MSE_chr20, Pearson_chr20`
  - `MSE_chr21, Pearson_chr21`
  - `MSE_chr22, Pearson_chr22`
  - `MSE_all,  Pearson_all`（加权合并）

------

# 5. 数据加载与元信息（关键实现点）

- **DataModule**
  - `train_dataloader`：加载 `train/chr{1..19}.pt`
  - `val_dataloader`：**指向合并 test（chr20+21+22）**
  - `test_dataloader`：同样指向合并 test（或拆 3 个 loader 分别测）
- **Dataset.getitem** 返回：
  - `x_ref[L,4], x_alt[L,4], tss_dist, strand, z, chrom_id`
- **SNV index**：
  - `snv_idx = 10241 if strand=='+' else 10239`（**固定**）
  - 构造 `m` 与 `pos_rel` 基于该索引
- **下采样对齐**：`m → M`，`pos_rel → pos_rel'` 与 `L'` 对齐
- **评估聚合**：基于 `chrom_id` 在 Lightning 的 `validation_epoch_end` / `test_epoch_end` 做 per-chr 与 all 的统计

------

# 6. 目录结构（与接口示意）

```
project/
├─ conf/
│   └─ config.py                # 配置与超参（统一入口）
├─ data/
│   ├─ dataset.py               # 读取 .pt；固定 snv_idx；构造 mask/pos；返回 chrom_id
│   └─ dataloader.py            # LightningDataModule（train / dev(test合并) / test）
├─ model/
│   └─ model.py                 # 单文件实现：CNN金字塔 + 差分门控 + Global Tokens + Encoder + Head
├─ train.py                     # 训练脚本（Trainer、回调、日志、early-stop）
└─ infer.py                     # 推理/测试脚本（按chr20/21/22与合并输出 MSE/Pearson）
```

**关键函数签名（伪）**

```
build_mask(L, snv_idx, radii=[8,32,128]) -> m[L,1]
bucket_pos_rel(pos_rel[L]) -> emb[L,d]
bucket_tss(tss_dist) -> (tss_emb[d], attn_bias_scalar)

F_shared(x[L,4]) -> H[L',d0]
embed_xdiff(x_diff[L,4]) -> E_diff[L',d1]
fuse_and_gate(H_ref, H_alt, E_diff, M) -> D_local[L',d]
make_tokens(D_highres, P, m_highres, tss_bucket) -> CLS[d], SNV[d], TSS[d]
build_patch(H_ref, H_alt, D_local, PE_rel) -> P[L',d]
encoder(seq[3+L',d], attn_mask, attn_bias) -> H[3+L',d]
mlp_head(H[SNV], H[CLS], H[TSS]) -> ẑ
```

------

# 7. 默认超参（可直接用）

- 下采样：stride `[4,4,4]`（总 64）；kernel `[15,31,31]`；dilation `[1,2,4]`
- 维度：`d0=128`，`d=384`，`heads=6`，`N=6`，FFN=GEGLU×4d
- 注意力：patch 窗口 `128`；全局 token = `[CLS,SNV,TSS]`
- SNV 放大：`α=3.0`，`β=0.2`；SNV 高分辨率窗口 `w=512 bp`
- 读出：MLP 隐层 `[768, 256]` → `1`
- 优化：AdamW(lr=1e-4, wd=0.01)，Cosine，epochs=30~50，batch=2–8（累积→32）
- 损失：`L_mse + 0.1*(1-Pearson) + 0.05*L_sym`（若未做 swap，则 `L_sym=0`）

------

# 8. 最终输出与汇报格式（单一 test 集）

- **训练中 dev（=test 合并）**：
  - `MSE_all, Pearson_all`（用于早停）
  - 辅助：`MSE_chr20, Pearson_chr20, ... chr21/22`
- **训练后 final（同一集合，如需再跑一次）**：
  - 逐染色体与合并四组指标（与上同）

