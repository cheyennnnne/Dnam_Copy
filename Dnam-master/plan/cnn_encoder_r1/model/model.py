#!/usr/bin/env python
# -*- coding: utf-8-sig -*-

"""
Nov2_CNN-Enc (R1) 完整模型脚本（已将 logging 移出 forward）
改动要点：
- (R1.5) CNN: BatchNorm1d -> GroupNorm(1, C) + 残差
- (R1.2) SNV 掩码：sum 归一 -> max 归一 + gamma 锐化
- (R1.3) 差分放大：alpha=6.0, beta=0.15
- (R1.4) [SNV] token：尖核池化（避免全局平均稀释）
- (R1.6) 注意力偏置：可学习的 [SNV]<->[TSS] 偏置（batch 共享，2D 掩码）
- (R1.7) 优化器调度：Cosine + Warmup（SequentialLR）
- (R1.8) 诊断日志：snv_gain、pred_std、tgt_std（仅在 training_step 里 log）
- (Fix) Transformer 掩码使用 [N, N] 2D 浮点掩码（避免 view 形状错误）
"""

from typing import List, Dict, Any, Tuple
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
import torch._dynamo
from torchmetrics.regression import MeanSquaredError, PearsonCorrCoef
from torchmetrics.functional.regression import pearson_corrcoef as pearson_fn
from torch.optim.lr_scheduler import LambdaLR, SequentialLR, CosineAnnealingLR

# ===== 导入配置（保持与你工程一致） =====
try:
    from plan.cnn_encoder_r1.conf.config import *
except Exception as e:
    print("[model.py-R1] Import conf.config failed: ", e)
    raise


# ===== 工具函数 =====
@torch.no_grad()
def bucketize_tensor(x: torch.Tensor, boundaries: List[float]) -> torch.Tensor:
    """将张量 x 按 boundaries 分桶"""
    b = torch.tensor(boundaries, device=x.device, dtype=x.dtype)
    return torch.bucketize(x.contiguous(), b)


@torch.no_grad()
def build_snv_mask(
    snv_idx: torch.Tensor,
    L: int,
    radii: List[int],
    gamma: float,
    device: torch.device
) -> torch.Tensor:
    """
    (R1.2) 构建多尺度 SNV 掩码：max 归一 + gamma 锐化
    返回 [B, L, 1]
    """
    B = snv_idx.shape[0]
    t = torch.arange(L, device=device, dtype=torch.float32).unsqueeze(0)  # [1, L]
    abs_dist = torch.abs(t - snv_idx.float().unsqueeze(1))               # [B, L]

    total = torch.zeros(B, L, device=device, dtype=torch.float32)
    for r in radii:
        # 三角核
        total = total + (1.0 - abs_dist / float(r)).clamp_min(0.0)

    maxv = total.max(dim=1, keepdim=True).values + 1e-6
    m = (total / maxv).pow(gamma)  # 锐化
    return m.unsqueeze(-1)  # [B, L, 1]


# ===== CNN 模块 =====
class DWSConvBlock(nn.Module):
    """
    (R1.5) 深度可分离卷积块：DWConv1d + PWConv1d + GroupNorm + GELU + 残差
    """
    def __init__(self, in_c, out_c, kernel_size, stride, dilation, padding):
        super().__init__()
        self.dw = nn.Conv1d(
            in_c, in_c, kernel_size,
            stride=stride, padding=padding, dilation=dilation,
            groups=in_c
        )
        self.pw = nn.Conv1d(in_c, out_c, kernel_size=1)
        self.norm = nn.GroupNorm(1, out_c)
        self.act = nn.GELU()
        self.skip = nn.Conv1d(in_c, out_c, 1, stride=stride) if (in_c != out_c or stride > 1) else nn.Identity()

    def forward(self, x):
        # x: [B, C, L]
        y = self.dw(x)
        y = self.pw(y)
        y = self.norm(y)
        y = self.act(y)
        return y + self.skip(x)


class SharedCNNStem(nn.Module):
    """
    共享 CNN 金字塔 (F_shared)
    三层：stride 累乘 = total_stride
    """
    def __init__(self, in_c, d_out, strides, kernels, dilations):
        super().__init__()
        assert len(strides) == len(kernels) == len(dilations) == 3, "要求 3 层金字塔"
        c_mid = [d_out // 2, (d_out * 3) // 4, d_out]
        layers = []
        curr = in_c
        for i in range(3):
            k, s, d = kernels[i], strides[i], dilations[i]
            pad = ((k - 1) * d) // 2
            layers.append(DWSConvBlock(curr, c_mid[i], k, s, d, pad))
            curr = c_mid[i]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        # x: [B, L, 4] -> [B, 4, L]
        x = x.permute(0, 2, 1).contiguous()
        x = self.net(x)
        # 回到 [B, L', C]
        x = x.permute(0, 2, 1).contiguous()
        return x


class MLPHead(nn.Module):
    """简单多层感知机读出"""
    def __init__(self, in_dim, hidden_dims, out_dim=1, dropout=0.1):
        super().__init__()
        layers = []
        curr = in_dim
        for h in hidden_dims:
            layers += [nn.Linear(curr, h), nn.GELU(), nn.Dropout(dropout)]
            curr = h
        layers += [nn.Linear(curr, out_dim)]
        self.mlp = nn.Sequential(*layers)

    def forward(self, x):
        return self.mlp(x)


# ===== Lightning 模型 =====
class Nov2Model(pl.LightningModule):
    """
    (R1) CNN + Transformer Encoder Hybrid
    关键变化见文件顶部注释
    """
    def __init__(
        self,
        seq_length: int = SEQ_LENGTH,
        seq_length_downsampled: int = SEQ_LENGTH_DOWN_SAMPLED,
        cnn_d_model: int = CNN_D_MODEL,
        cnn_strides: List[int] = CNN_STRIDES,
        cnn_kernels: List[int] = CNN_KERNELS,
        cnn_dilations: List[int] = CNN_DILATIONS,
        d_diff_embed: int = D_DIFF_EMBED,
        d_model: int = D_MODEL_TRANSFORMER,
        alpha_snv: float = ALPHA_SNV_AMPLIFY,      # 建议 6.0
        beta_snv: float = BETA_SNV_AMPLIFY,        # 建议 0.15
        gamma_mask: float = GAMMA_MASK_SHARPEN,    # 建议 3.0
        pos_rel_bins: List[float] = POS_REL_BINS,
        tss_dist_bins: List[float] = TSS_DIST_BINS,
        snv_mask_radii: List[int] = SNV_MASK_RADII,
        n_layers: int = TRANSFORMER_LAYERS,
        n_heads: int = TRANSFORMER_HEADS,
        d_ffn_mult: int = TRANSFORMER_D_FFN_MULT,
        local_window: int = TRANSFORMER_LOCAL_WINDOW,
        dropout: float = TRANSFORMER_DROPOUT,
        head_mlp_dims: List[int] = HEAD_MLP_DIMS,
        head_dropout: float = HEAD_DROPOUT,
        lr: float = LEARNING_RATE,
        weight_decay: float = WEIGHT_DECAY,
        use_sym_loss: bool = USE_ANTI_SYMMETRY_LOSS,
        w_pearson: float = LOSS_PEARSON_WEIGHT,
        w_sym: float = LOSS_SYM_WEIGHT,
        warmup_epochs: int = WARMUP_EPOCHS
    ):
        super().__init__()
        self.save_hyperparameters()

        # 1) 共享 CNN 主干（ref/alt 共用架构）
        self.cnn_stem = SharedCNNStem(4, cnn_d_model, cnn_strides, cnn_kernels, cnn_dilations)

        self.total_stride = math.prod(cnn_strides)
        L_calc = self.hparams.seq_length // self.total_stride
        if L_calc != self.hparams.seq_length_downsampled:
            print(f"[R1][Warn] seq_length_downsampled({self.hparams.seq_length_downsampled}) "
                  f"!= calc({L_calc})，以 hparams 为准。")

        # 2) 差分嵌入（对 x_alt - x_ref 也走同样金字塔）
        self.embed_xdiff_stem = SharedCNNStem(4, d_diff_embed, cnn_strides, cnn_kernels, cnn_dilations)

        # 3) 融合 + 平滑（1x1 线性）
        self.fuse_linear = nn.Linear(cnn_d_model + d_diff_embed, d_model)
        self.smooth_linear = nn.Linear(d_model, d_model)

        # 4) Patch 投影（ref/alt/D_local concat -> d_model）
        self.patch_proj = nn.Linear(cnn_d_model + cnn_d_model + d_model, d_model)

        # 5) 位置与 TSS 嵌入
        self.n_pos_rel_bins = len(pos_rel_bins) + 1
        self.pos_rel_embed = nn.Embedding(self.n_pos_rel_bins, d_model)

        self.n_tss_dist_bins = len(tss_dist_bins) + 1
        self.tss_dist_embed = nn.Embedding(self.n_tss_dist_bins, d_model)

        # (R1.6) [SNV]<->[TSS] 偏置表（标量）
        self.tss_pair_bias_table = nn.Embedding(self.n_tss_dist_bins, 1)

        # 6) 全局 Tokens
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))
        self.snv_proj = nn.Linear(d_model, d_model)  # [SNV] 映射

        # 7) Transformer Encoder（容器方式，使用 2D 掩码）
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads,
            dim_feedforward=d_model * d_ffn_mult,
            dropout=dropout, activation=F.gelu,
            batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(
            enc_layer, num_layers=n_layers, enable_nested_tensor=False
        )

        # 8) 读出头（拼接 [SNV][CLS][TSS]）
        hidden_dims = head_mlp_dims[1:] if len(head_mlp_dims) > 0 else [768, 256]
        self.mlp_head = MLPHead(d_model * 3, hidden_dims, out_dim=1, dropout=head_dropout)

        # 9) 指标
        self.train_mse = MeanSquaredError(squared=True)
        self.val_mse = MeanSquaredError(squared=True)
        self.val_pearson = PearsonCorrCoef(compute_on_cpu=True)
        self.test_mse = MeanSquaredError(squared=True)
        self.test_pearson = PearsonCorrCoef(compute_on_cpu=True)

        # 存放逐步输出（分染色体统计）
        self.validation_step_outputs: List[Dict[str, Any]] = []
        self.test_step_outputs: List[Dict[str, Any]] = []

        # 目标 z 的全局统计（可保持 0/1 等价“不标准化”，也可在外部注入）
        self.register_buffer("z_mean", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("z_std", torch.tensor(1.0, dtype=torch.float32))

    # ---- 注意力掩码（2D 浮点，0=允许，-inf=禁止）----
    def _create_attention_mask(self, Lp: int, local_window: int, device: torch.device) -> torch.Tensor:
        N = 3 + Lp
        mask = torch.zeros(N, N, device=device, dtype=torch.float32)  # 默认允许

        # patch 间局部窗：距离 > local_window 的位置禁止
        idx = torch.arange(Lp, device=device)
        far = (idx.unsqueeze(1) - idx.unsqueeze(0)).abs() > local_window
        # 写入到 patch 方块（从第3个 token 起）
        mask[3:, 3:][far] = -torch.inf

        # 全局 token 行/列保留 0.0（允许）
        return mask  # [N, N]

    # ---- 对称损失用：交换 ref/alt ----
    def _swap_batch(self, b: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        s = b.copy()
        s['x_ref'], s['x_alt'] = b['x_alt'], b['x_ref']
        return s

    # ---- 核心前向（可返回辅助量）----
    def _forward_core(self, batch: Dict[str, torch.Tensor], return_aux: bool = False):
        x_ref = batch['x_ref']   # [B, L, 4]
        x_alt = batch['x_alt']   # [B, L, 4]
        tss_dist = batch['tss_dist']     # [B]
        snv_idx = batch['snv_idx']       # [B] 0-based（+链=10240，-链=10238）

        B, L, _ = x_ref.shape
        Lp = L // self.total_stride
        assert Lp == self.hparams.seq_length_downsampled, "下采样长度不匹配"
        dev = x_ref.device

        # 1) 共享 CNN
        H_ref = self.cnn_stem(x_ref)     # [B, L', C]
        H_alt = self.cnn_stem(x_alt)     # [B, L', C]

        # 2) 差分支路
        x_diff = x_alt - x_ref           # [B, L, 4]
        E_diff = self.embed_xdiff_stem(x_diff)   # [B, L', d_diff]
        D = H_alt - H_ref                        # [B, L', C]
        D_fuse = self.fuse_linear(torch.cat([D, E_diff], dim=-1))  # [B, L', d]

        # 3) 掩码/相对位置/TSS
        m_hi = build_snv_mask(snv_idx, L, self.hparams.snv_mask_radii, self.hparams.gamma_mask, dev)  # [B, L, 1]
        # 下采样掩码（max 归一，不做和=1）
        M = F.avg_pool1d(m_hi.permute(0, 2, 1), kernel_size=self.total_stride, stride=self.total_stride).permute(0, 2, 1)
        M = M / (M.max(dim=1, keepdim=True).values + 1e-6)  # [B, L', 1]

        # 相对 SNV 的桶化位置编码（在 patch 上）
        pos_rel_hi = torch.arange(L, device=dev, dtype=torch.float32).unsqueeze(0) - snv_idx.float().unsqueeze(1)
        pos_rel_dn = pos_rel_hi[:, ::self.total_stride]  # [B, L']
        pos_ids = bucketize_tensor(pos_rel_dn, self.hparams.pos_rel_bins)  # [B, L']
        PE_rel = self.pos_rel_embed(pos_ids)  # [B, L', d]

        tss_ids = bucketize_tensor(tss_dist.float(), self.hparams.tss_dist_bins)  # [B]
        TSS_emb = self.tss_dist_embed(tss_ids)  # [B, d]

        # 4) 差分放大（R1.3）
        smooth = self.smooth_linear(D_fuse)
        gain = (1.0 + self.hparams.alpha_snv * M)           # [B, L', 1]
        D_local = gain * D_fuse + self.hparams.beta_snv * smooth  # [B, L', d]
        snv_gain = gain.amax(dim=1).mean()                  # scalar tensor

        # 5) Patch tokens
        P = self.patch_proj(torch.cat([H_ref, H_alt, D_local], dim=-1)) + PE_rel  # [B, L', d]

        # 6) 全局 tokens
        CLS_tok = self.cls_token.expand(B, -1, -1)          # [B, 1, d]
        # [SNV] 尖核池化（避免全局平均）
        w = (M.squeeze(-1) > 0.7).float()                   # [B, L']
        w = w / (w.max(dim=1, keepdim=True).values + 1e-6)
        SNV_vec = (w.unsqueeze(-1) * D_fuse).sum(dim=1)     # [B, d]
        SNV_tok = self.snv_proj(SNV_vec).unsqueeze(1)       # [B, 1, d]
        TSS_tok = TSS_emb.unsqueeze(1)                      # [B, 1, d]

        # 拼接序列：[CLS][SNV][TSS] + patch
        SEQ = torch.cat([CLS_tok, SNV_tok, TSS_tok, P], dim=1)  # [B, 3+L', d]

        # 7) 注意力掩码与偏置（2D 掩码 + batch 共享偏置）
        attn_mask_2d = self._create_attention_mask(Lp, self.hparams.local_window, dev)  # [N, N]
        # 根据 tss_dist 桶给 [SNV]<->[TSS] 加同一个标量偏置（先保真跑通）
        tss_bias_scalar = self.tss_pair_bias_table(tss_ids).mean()  # 标量
        attn_mask_2d = attn_mask_2d.clone()
        attn_mask_2d[1, 2] = attn_mask_2d[1, 2] + tss_bias_scalar
        attn_mask_2d[2, 1] = attn_mask_2d[2, 1] + tss_bias_scalar

        # 8) Transformer 编码
        H_out = self.transformer(SEQ, mask=attn_mask_2d)  # [B, N, d]

        # 9) 读出
        h_cls = H_out[:, 0]
        h_snv = H_out[:, 1]
        h_tss = H_out[:, 2]
        out = self.mlp_head(torch.cat([h_snv, h_cls, h_tss], dim=-1)).squeeze(-1)  # [B]

        return (out, {"snv_gain": snv_gain}) if return_aux else out

    # ---- 纯前向（不做 logging）----
    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        return self._forward_core(batch, return_aux=False)

    # ---- 训练/验证/测试 ----
    def on_train_epoch_start(self):
        self.train_mse.reset()

    def training_step(self, batch_tuple: Tuple[Dict[str, torch.Tensor], Dict[str, Any]], batch_idx: int):
        tensor_batch, meta = batch_tuple
        z_raw = tensor_batch['z']
        # 目标标准化（全局均值方差，如未设置则退化为恒等）
        z = (z_raw - self.z_mean) / (self.z_std + 1e-6)

        z_hat_std, aux = self._forward_core(tensor_batch, return_aux=True)  # 标准化空间预测 + 辅助量
        mse = F.mse_loss(z_hat_std, z)
        loss = mse
        logs = {
            "train_step/loss_mse": mse,
            "train_step/pred_std": z_hat_std.std(),
            "train_step/tgt_std": z.std(),
            "train_step/snv_gain": aux["snv_gain"],
        }

        # 对称正则（可选）
        if self.hparams.use_sym_loss:
            swapped = self._swap_batch(tensor_batch)
            with torch.no_grad():
                z_hat_rev_std, _ = self._forward_core(swapped, return_aux=True)
            loss_sym = F.l1_loss(z_hat_std, -z_hat_rev_std)
            loss = loss + self.hparams.w_sym * loss_sym
            logs["train_step/loss_sym"] = loss_sym

        logs["train_step/loss"] = loss
        self.log_dict(logs, on_step=True, on_epoch=False, prog_bar=True, batch_size=z.shape[0])

        self.train_mse.update(z_hat_std.detach(), z.detach())
        return loss

    def on_train_epoch_end(self):
        self.log("train_epoch/mse", self.train_mse.compute(), on_step=False, on_epoch=True)

    def validation_step(self, batch_tuple: Tuple[Dict[str, torch.Tensor], Dict[str, Any]], batch_idx: int):
        tensor_batch, meta = batch_tuple
        z_raw = tensor_batch['z']
        # 前向得到标准化空间预测，再反标准化到原空间用于指标
        z_hat_std = self.forward(tensor_batch)
        z_hat_raw = z_hat_std * (self.z_std + 1e-6) + self.z_mean

        self.val_mse.update(z_hat_raw, z_raw)
        self.val_pearson.update(z_hat_raw, z_raw)

        self.validation_step_outputs.append({
            "preds": z_hat_raw.detach(),
            "targets": z_raw.detach(),
            "chrom": meta.get("chrom", None)
        })

    def on_validation_epoch_end(self):
        if not self.validation_step_outputs:
            self.val_mse.reset(); self.val_pearson.reset()
            return

        mse_all = self.val_mse.compute()
        pearson_all = self.val_pearson.compute()
        self.log_dict({"val_all/mse": mse_all, "val_all/pearson": pearson_all}, prog_bar=True)

        self.val_mse.reset(); self.val_pearson.reset()

        preds_all = torch.cat([o['preds'] for o in self.validation_step_outputs], dim=0)
        targets_all = torch.cat([o['targets'] for o in self.validation_step_outputs], dim=0)

        try:
            chroms_all = np.concatenate([o['chrom'] for o in self.validation_step_outputs])
            chrom_logs = {}
            for chrom in TEST_CHROMOSOMES:
                mask = (chroms_all == chrom)
                if mask.sum() > 1:
                    p = preds_all[mask]
                    t = targets_all[mask]
                    mse_c = F.mse_loss(p, t)
                    with torch._dynamo.disable():
                        r = pearson_fn(p.cpu(), t.cpu())
                    chrom_logs[f"val_{chrom}/mse"] = mse_c
                    chrom_logs[f"val_{chrom}/pearson"] = r
            if chrom_logs:
                self.log_dict(chrom_logs, on_epoch=True)
        except Exception:
            pass

        self.validation_step_outputs.clear()

    def test_step(self, batch_tuple: Tuple[Dict[str, torch.Tensor], Dict[str, Any]], batch_idx: int):
        tensor_batch, meta = batch_tuple
        z_raw = tensor_batch['z']
        z_hat_std = self.forward(tensor_batch)
        z_hat_raw = z_hat_std * (self.z_std + 1e-6) + self.z_mean

        self.test_mse.update(z_hat_raw, z_raw)
        self.test_pearson.update(z_hat_raw, z_raw)

        self.test_step_outputs.append({
            "preds": z_hat_raw.detach(),
            "targets": z_raw.detach(),
            "chrom": meta.get("chrom", None)
        })
        return z_hat_raw

    def on_test_epoch_end(self):
        mse_all = self.test_mse.compute()
        pearson_all = self.test_pearson.compute()
        self.log_dict({"test_final/mse_all": mse_all, "test_final/pearson_all": pearson_all}, prog_bar=True)

        print("\n--- (R1) Final Test ---")
        print(f"  All MSE:     {mse_all.item():.6f}")
        print(f"  All Pearson: {pearson_all.item():.6f}")

        preds_all = torch.cat([o['preds'] for o in self.test_step_outputs], dim=0)
        targets_all = torch.cat([o['targets'] for o in self.test_step_outputs], dim=0)

        try:
            chroms_all = np.concatenate([o['chrom'] for o in self.test_step_outputs])
            chrom_logs = {}
            for chrom in TEST_CHROMOSOMES:
                mask = (chroms_all == chrom)
                if mask.sum() > 1:
                    p = preds_all[mask]
                    t = targets_all[mask]
                    mse_c = F.mse_loss(p, t)
                    with torch._dynamo.disable():
                        r = pearson_fn(p.cpu(), t.cpu())
                    chrom_logs[f"test_final_{chrom}/mse"] = mse_c
                    chrom_logs[f"test_final_{chrom}/pearson"] = r
                    print(f"  - {chrom} MSE: {mse_c.item():.6f}, Pearson: {r.item():.6f}")
            if chrom_logs:
                self.log_dict(chrom_logs)
        except Exception:
            pass

        self.test_step_outputs.clear()
        self.test_mse.reset(); self.test_pearson.reset()

    # ---- 优化器 + 调度 ----
    def configure_optimizers(self):
        opt = torch.optim.AdamW(self.parameters(), lr=self.hparams.lr, weight_decay=self.hparams.weight_decay)

        if not hasattr(self, "trainer") or self.trainer is None:
            print("[R1][Warn] Trainer 未附加，返回 CosineAnnealingLR 默认调度。")
            sch = CosineAnnealingLR(opt, T_max=MAX_EPOCHS, eta_min=self.hparams.lr / 50.0)
            return {"optimizer": opt, "lr_scheduler": sch}

        # Warmup + Cosine（按 epoch）
        warmup_epochs = max(1, int(self.hparams.warmup_epochs))
        warmup = LambdaLR(opt, lr_lambda=lambda ep: float(ep + 1) / float(warmup_epochs))
        cosine = CosineAnnealingLR(opt, T_max=max(1, self.trainer.max_epochs - warmup_epochs),
                                   eta_min=self.hparams.lr / 50.0)
        sched = SequentialLR(opt, schedulers=[warmup, cosine], milestones=[warmup_epochs])

        return {
            "optimizer": opt,
            "lr_scheduler": {"scheduler": sched, "interval": "epoch", "monitor": "val_all/pearson"},
        }


# ===== 自检 =====
if __name__ == "__main__":
    print("[R1] Sanity check ...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Nov2Model().to(device)

    B = 2
    L = SEQ_LENGTH
    batch = {
        "x_ref": torch.rand(B, L, 4, device=device),
        "x_alt": torch.rand(B, L, 4, device=device),
        "z": torch.randn(B, device=device),
        "tss_dist": torch.tensor([-150, 10240], dtype=torch.int64, device=device),
        # 注意：snv_idx 必须为 0-based（+链=10240, -链=10238）
        "snv_idx": torch.tensor([10240, 10238], dtype=torch.int64, device=device),
    }

    model.eval()
    with torch.no_grad():
        out = model(batch)
    print("Forward OK. out shape:", out.shape)
