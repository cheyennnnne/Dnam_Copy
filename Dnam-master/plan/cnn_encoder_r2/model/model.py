# project/plan/cnn_encoder_r2.py
#!/usr/bin/env python
# -*- coding: utf-8-sig -*-

"""
CNN-Encoder (R2)
- [SNV] token 接放大通路 D_local
- SNV 掩码: max 归一 + 温度锐化 (无 sum 归一)
- BN -> GroupNorm(1,C) + 残差
- 移除 batch-mean [SNV]<->[TSS] 偏置 (后续可改为 per-sample additive bias)
- 维持 Lightning 指标/接口与现工程一致
"""

from typing import List, Dict, Any, Tuple
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from torchmetrics.regression import MeanSquaredError, PearsonCorrCoef
from torchmetrics.functional.regression import pearson_corrcoef as pearson_fn
from torchmetrics.functional.regression import pearson_corrcoef


# ------- 读取配置（与现工程保持一致） -------
try:
    # 绝对导入（推荐）
    from plan.cnn_encoder_r2.conf.config import (
        SEQ_LENGTH, SEQ_LENGTH_DOWN_SAMPLED,
        CNN_D_MODEL, CNN_STRIDES, CNN_KERNELS, CNN_DILATIONS,
        D_DIFF_EMBED, D_MODEL_TRANSFORMER,
        ALPHA_SNV_AMPLIFY, BETA_SNV_AMPLIFY,
        POS_REL_BINS, TSS_DIST_BINS, SNV_MASK_RADII,
        TRANSFORMER_LAYERS, TRANSFORMER_HEADS, TRANSFORMER_D_FFN_MULT,
        TRANSFORMER_LOCAL_WINDOW, TRANSFORMER_DROPOUT,
        HEAD_MLP_DIMS, HEAD_DROPOUT,
        LEARNING_RATE, WEIGHT_DECAY,
        USE_ANTI_SYMMETRY_LOSS, LOSS_SYM_WEIGHT,
    )
except Exception as e:
    # 兼容从脚本目录运行
    import sys, os
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if PROJECT_ROOT not in sys.path:
        sys.path.insert(0, PROJECT_ROOT)
    from plan.cnn_encoder_r2.conf.config import (
        SEQ_LENGTH, SEQ_LENGTH_DOWN_SAMPLED,
        CNN_D_MODEL, CNN_STRIDES, CNN_KERNELS, CNN_DILATIONS,
        D_DIFF_EMBED, D_MODEL_TRANSFORMER,
        ALPHA_SNV_AMPLIFY, BETA_SNV_AMPLIFY,
        POS_REL_BINS, TSS_DIST_BINS, SNV_MASK_RADII,
        TRANSFORMER_LAYERS, TRANSFORMER_HEADS, TRANSFORMER_D_FFN_MULT,
        TRANSFORMER_LOCAL_WINDOW, TRANSFORMER_DROPOUT,
        HEAD_MLP_DIMS, HEAD_DROPOUT,
        LEARNING_RATE, WEIGHT_DECAY,
        USE_ANTI_SYMMETRY_LOSS, LOSS_SYM_WEIGHT,
    )

# 可选：若配置里未新增，使用默认
try:
    from plan.cnn_encoder_r2.conf.config import GAMMA_MASK_SHARPEN
except Exception:
    GAMMA_MASK_SHARPEN = 4.0  # R2 建议值

# ----------------- 工具函数 -----------------
@torch.no_grad()
def bucketize_tensor(x: torch.Tensor, boundaries: List[float]) -> torch.Tensor:
    """将张量分桶（与现工程一致接口）"""
    b = torch.tensor(boundaries, device=x.device, dtype=x.dtype)
    return torch.bucketize(x.contiguous(), b)

def build_float_local_mask(seq_len: int, window: int, globals_idx=(0,1,2), device=None) -> torch.Tensor:
    """
    返回 [S,S] 的浮点掩码 (additive mask): 允许为 0，禁止为 -inf
    - globals 可全连
    - patch 仅局部窗
    """
    S = seq_len
    dev = device if device is not None else torch.device("cpu")
    mask = torch.zeros(S, S, device=dev, dtype=torch.float32)

    # patch indices
    p = torch.arange(S - len(globals_idx), device=dev)
    p = p + len(globals_idx)  # 偏移到 patch 块

    # 对 patch 块外窗位置置 -inf
    pi = p.unsqueeze(1).expand(-1, p.numel())
    pj = p.unsqueeze(0).expand(p.numel(), -1)
    far = (pi - pj).abs() > window
    mask.index_put_((p.unsqueeze(1).expand(-1, p.numel()),
                     p.unsqueeze(0).expand(p.numel(), -1)), torch.where(far, torch.full_like(mask[:1,:1], float("-inf")), torch.zeros_like(mask[:1,:1])))

    # globals 行列置 0（全连）
    # （已是 0，无需额外处理）
    return mask

# ----------------- CNN 模块 (GN + 残差) -----------------
class DWSConvBlock(nn.Module):
    def __init__(self, in_c, out_c, kernel_size, stride, dilation):
        super().__init__()
        pad = ((kernel_size - 1) * dilation) // 2
        self.dw = nn.Conv1d(in_c, in_c, kernel_size, stride=stride, padding=pad, dilation=dilation, groups=in_c)
        self.pw = nn.Conv1d(in_c, out_c, kernel_size=1)
        self.norm = nn.GroupNorm(1, out_c)  # 稳定小 batch
        self.act = nn.GELU()
        # 残差
        self.skip = nn.Conv1d(in_c, out_c, kernel_size=1, stride=stride) if (in_c != out_c or stride > 1) else nn.Identity()

    def forward(self, x):  # [B, C, L]
        y = self.dw(x)
        y = self.pw(y)
        y = self.norm(y)
        y = self.act(y)
        return y + self.skip(x)

class SharedCNNStem(nn.Module):
    """金字塔 CNN（3 层）"""
    def __init__(self, in_c, d_out, strides, kernels, dilations):
        super().__init__()
        assert len(strides) == len(kernels) == len(dilations) == 3
        c1, c2, c3 = d_out // 2, d_out * 3 // 4, d_out
        layers = [
            DWSConvBlock(in_c, c1, kernels[0], strides[0], dilations[0]),
            DWSConvBlock(c1,  c2, kernels[1], strides[1], dilations[1]),
            DWSConvBlock(c2,  c3, kernels[2], strides[2], dilations[2]),
        ]
        self.net = nn.Sequential(*layers)

    def forward(self, x):  # [B, L, C=4] or [B, C, L]
        if x.dim() == 3 and x.size(-1) == 4:
            x = x.permute(0, 2, 1).contiguous()  # -> [B,4,L]
        y = self.net(x)
        y = y.permute(0, 2, 1).contiguous()      # -> [B,L',C_out]
        return y

# ----------------- 读出头 -----------------
class MLPHead(nn.Module):
    def __init__(self, in_dim, hidden_dims, out_dim=1, dropout=0.1):
        super().__init__()
        layers = []
        curr = in_dim
        for h in hidden_dims:
            layers += [nn.Linear(curr, h), nn.GELU(), nn.Dropout(dropout)]
            curr = h
        layers += [nn.Linear(curr, out_dim)]
        self.mlp = nn.Sequential(*layers)

    def forward(self, x):  # [B, F]
        return self.mlp(x)

# ----------------- 主模型 -----------------
class CnnEncModelR2(pl.LightningModule):
    """
    完整 CNN + Transformer 模型（R2 改版）
    输入 batch（与现工程一致）：
      tensor_batch = {
        'x_ref': [B,L,4], 'x_alt': [B,L,4], 'z': [B],
        'tss_dist': [B], 'snv_idx': [B]   # snv_idx 必须 0-based（+10240 / -10238）
      }
    """

    def __init__(self,
                 seq_length: int = SEQ_LENGTH,
                 seq_length_downsampled: int = SEQ_LENGTH_DOWN_SAMPLED,
                 cnn_d_model: int = CNN_D_MODEL,
                 cnn_strides: List[int] = CNN_STRIDES,
                 cnn_kernels: List[int] = CNN_KERNELS,
                 cnn_dilations: List[int] = CNN_DILATIONS,
                 d_diff_embed: int = D_DIFF_EMBED,
                 d_model: int = D_MODEL_TRANSFORMER,
                 alpha_snv: float = ALPHA_SNV_AMPLIFY,
                 beta_snv: float = BETA_SNV_AMPLIFY,
                 gamma_mask: float = GAMMA_MASK_SHARPEN,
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
                 w_sym: float = LOSS_SYM_WEIGHT):
        super().__init__()
        self.save_hyperparameters()

        # 共享 CNN 主干（ref/alt 共用）
        self.cnn_ref = SharedCNNStem(4, cnn_d_model, cnn_strides, cnn_kernels, cnn_dilations)
        self.cnn_alt = self.cnn_ref  # 权重共享

        # 差分分支（diff 的嵌入）
        self.cnn_diff = SharedCNNStem(4, d_diff_embed, cnn_strides, cnn_kernels, cnn_dilations)

        # 融合&门控（位置维不变，通道投到 d_model）
        self.fuse_linear = nn.Linear(cnn_d_model + d_diff_embed, d_model)
        self.smooth_linear = nn.Linear(d_model, d_model)

        # Patch 投影（ref, alt, D_local -> d_model）
        self.patch_proj = nn.Linear(cnn_d_model + cnn_d_model + d_model, d_model)

        # 位置/距离嵌入
        self.pos_rel_embed = nn.Embedding(len(pos_rel_bins) + 1, d_model)
        self.tss_dist_embed = nn.Embedding(len(tss_dist_bins) + 1, d_model)

        # 全局 token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.snv_proj = nn.Linear(d_model, d_model)

        # Transformer 编码器
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads,
            dim_feedforward=d_model * d_ffn_mult,
            dropout=dropout, activation=F.gelu,
            batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers, enable_nested_tensor=False)

        # 读出头：拼接 [SNV, CLS, TSS]
        self.head = MLPHead(in_dim=d_model * 3, hidden_dims=head_mlp_dims[1:], out_dim=1, dropout=head_dropout)

        # 指标
        self.train_mse = MeanSquaredError(squared=True)
        self.val_mse = MeanSquaredError(squared=True)
        self.val_pearson = PearsonCorrCoef(compute_on_cpu=True)
        self.test_mse = MeanSquaredError(squared=True)
        self.test_pearson = PearsonCorrCoef(compute_on_cpu=True)

        # cache
        self._total_stride = math.prod(cnn_strides)

    # ---------- 掩码 & 位置 ----------
    @torch.no_grad()
    def _build_snv_mask(self, snv_idx: torch.Tensor, L: int, radii: List[int], gamma: float) -> torch.Tensor:
        """
        多尺度三角核叠加 -> max 归一 -> 幂锐化
        返回 [B,L,1]
        """
        B = snv_idx.shape[0]
        dev = snv_idx.device
        t = torch.arange(L, device=dev, dtype=torch.float32).unsqueeze(0)  # [1,L]
        abs_dist = torch.abs(t - snv_idx.float().unsqueeze(1))             # [B,L]
        total = torch.zeros(B, L, device=dev, dtype=torch.float32)
        for r in radii:
            # 简化三角核：max(0, 1 - |d|/r)
            total += (1.0 - abs_dist / float(r)).clamp(min=0.)
        # max 归一 + 温度
        m = total / (total.max(dim=1, keepdim=True).values + 1e-6)
        m = m.pow(gamma)
        return m.unsqueeze(-1)  # [B,L,1]

    @torch.no_grad()
    def _downsample_align(self, x: torch.Tensor, total_stride: int) -> torch.Tensor:
        """沿 L 维做 avg_pool 对齐到 L'，保持通道不变（支持 [B,L,1] 或 [B,L,C]）"""
        if x.dim() == 3:
            B, L, C = x.shape
            y = F.avg_pool1d(x.permute(0,2,1), kernel_size=total_stride, stride=total_stride).permute(0,2,1)
            return y
        raise ValueError("expect [B,L,C]")

    # ---------- 训练/推理 ----------
    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        x_ref = batch['x_ref']  # [B,L,4]
        x_alt = batch['x_alt']  # [B,L,4]
        tss_dist = batch['tss_dist']  # [B]
        snv_idx = batch['snv_idx']    # [B] (0-based; +10240 / -10238)

        B, L, _ = x_ref.shape
        Lp = L // self._total_stride
        assert Lp == self.hparams.seq_length_downsampled, "下采样长度不匹配"

        # 共享 CNN
        H_ref = self.cnn_ref(x_ref)         # [B,L',C0]
        H_alt = self.cnn_alt(x_alt)         # [B,L',C0]

        # 差分
        x_diff = x_alt - x_ref               # [B,L,4]
        E_diff = self.cnn_diff(x_diff)       # [B,L',C1]
        D = H_alt - H_ref                    # [B,L',C0]

        # 融合 -> d_model
        D_fuse = self.fuse_linear(torch.cat([D, E_diff], dim=-1))  # [B,L',d]

        # SNV 掩码（高分辨率）-> 下采样 -> max 归一
        m_hi = self._build_snv_mask(snv_idx, L, self.hparams.snv_mask_radii, self.hparams.gamma_mask)   # [B,L,1]
        M = self._downsample_align(m_hi, self._total_stride)  # [B,L',1]
        M = M / (M.max(dim=1, keepdim=True).values + 1e-6)    # max=1

        # 放大通路（关键）
        D_local = (1.0 + self.hparams.alpha_snv * M) * D_fuse + self.hparams.beta_snv * self.smooth_linear(D_fuse)  # [B,L',d]

        # 位置编码（相对 SNV 的桶，在下采样尺度）
        pos_rel_hi = torch.arange(L, device=x_ref.device, dtype=torch.float32).unsqueeze(0) - snv_idx.float().unsqueeze(1)
        pos_rel_dn = pos_rel_hi[:, ::self._total_stride]  # [B,L']
        pos_bucket = bucketize_tensor(pos_rel_dn, self.hparams.pos_rel_bins)  # [B,L']
        PE = self.pos_rel_embed(pos_bucket)  # [B,L',d]

        # Patch 表示
        P_in = torch.cat([H_ref, H_alt, D_local], dim=-1)  # [B,L', C0+C0+d]
        P = self.patch_proj(P_in) + PE                     # [B,L', d]

        # 全局 token
        CLS = self.cls_token.expand(B, 1, -1)                          # [B,1,d]
        # —— R2：用 D_local 的“尖核池化”作为 [SNV] —— #
        w = (M.squeeze(-1) > 0.5).float()                              # [B,L']
        w = w / (w.max(dim=1, keepdim=True).values + 1e-6)             # max=1
        SNV_vec = (w.unsqueeze(-1) * D_local).sum(dim=1)               # [B,d]
        SNV = self.snv_proj(SNV_vec).unsqueeze(1)                      # [B,1,d]
        # TSS token
        tss_bucket = bucketize_tensor(tss_dist.float().unsqueeze(1), self.hparams.tss_dist_bins).squeeze(1)  # [B]
        TSS = self.tss_dist_embed(tss_bucket).unsqueeze(1)             # [B,1,d]

        # 拼接序列
        SEQ = torch.cat([CLS, SNV, TSS, P], dim=1)   # [B, 3+L', d]
        S = SEQ.size(1)

        # 注意力掩码（局部窗 + 三全局全连；不加 TSS batch-mean 偏置）
        attn_mask = build_float_local_mask(S, self.hparams.local_window, (0,1,2), device=SEQ.device)  # [S,S]

        # 编码
        H = self.encoder(SEQ, mask=attn_mask)        # [B,S,d]

        # 读出
        h_cls, h_snv, h_tss = H[:,0,:], H[:,1,:], H[:,2,:]
        z_hat = self.head(torch.cat([h_snv, h_cls, h_tss], dim=-1)).squeeze(-1)  # [B]
        return z_hat

    # ---------- 训练/验证/测试 ----------
    def _swap_batch(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """反对称约束用：交换 ref/alt（snv_idx 不变，因为我们不 RC）"""
        swapped = dict(batch)
        swapped['x_ref'], swapped['x_alt'] = batch['x_alt'], batch['x_ref']
        return swapped

    def training_step(
            self,
            batch_tuple: Tuple[Dict[str, torch.Tensor], Dict[str, Any]],
            batch_idx: int
    ) -> torch.Tensor:
        """
        R3: 在 MSE 之外增加 Pearson 相关性项，避免均值塌陷。
        total_loss = MSE + λ*(1 - Pearson)
        """
        # 解包 dataloader 返回的 (tensor_batch, metadata_batch)
        tensor_batch, metadata_batch = batch_tuple

        # 前向
        z = tensor_batch['z']  # [B]
        z_hat = self.forward(tensor_batch)  # [B]

        # --- 主损失：MSE ---
        loss_mse = F.mse_loss(z_hat, z)

        # --- 新增：Pearson 相关性损失项 ---
        # 说明：
        # - 训练初期若数值不稳定，可把 pearson_corrcoef 的输入改为 detach 版本
        #   （z_hat.detach(), z.detach()），先做 teacher 信号；收敛后再放开梯度。
        pear = pearson_corrcoef(z_hat, z)  # 标量
        if torch.isnan(pear) or torch.isinf(pear):
            # 防御：极端情况下不让 NaN/Inf 传播
            pear = torch.zeros((), device=z.device, dtype=z.dtype)
        loss_pearson = (1.0 - pear)

        # λ（权重）— 你也可以改成从 config / hparams 读取
        lambda_pearson = 0.10

        total_loss = loss_mse + lambda_pearson * loss_pearson

        # --- （可选）对称正则：若你后续需要再打开 ---
        if getattr(self.hparams, "use_sym_loss", False):
            swapped_batch = self._swap_batch(tensor_batch)
            with torch.no_grad():
                z_hat_rev = self.forward(swapped_batch)
            loss_sym = F.l1_loss(z_hat, -z_hat_rev)
            total_loss = total_loss + self.hparams.w_sym * loss_sym
            self.log("train/loss_sym", loss_sym, on_step=True, prog_bar=False, batch_size=z.shape[0])

        # 日志
        self.log("train/loss_mse", loss_mse, on_step=True, prog_bar=False, batch_size=z.shape[0])
        self.log("train/loss_pearson", loss_pearson, on_step=True, prog_bar=False, batch_size=z.shape[0])
        self.log("train/loss", total_loss, on_step=True, prog_bar=True, batch_size=z.shape[0])

        # 若你有累计的训练指标，这里也可以 update
        if hasattr(self, "train_mse"):
            self.train_mse.update(z_hat.detach(), z.detach())

        return total_loss

    def validation_step(self, batch_tuple: Tuple[Dict[str, torch.Tensor], Dict[str, Any]], batch_idx: int):
        tensor_batch, meta = batch_tuple
        z = tensor_batch['z']
        z_hat = self.forward(tensor_batch)
        self.val_mse.update(z_hat, z)
        self.val_pearson.update(z_hat, z)
        return {
            'preds': z_hat.detach(),
            'targets': z.detach(),
            'chrom': meta.get('chrom', None)
        }

    def on_validation_epoch_end(self):
        mse = self.val_mse.compute()
        pr = self.val_pearson.compute()
        self.log_dict({"val_all/mse": mse, "val_all/pearson": pr}, on_step=False, on_epoch=True, prog_bar=True)
        self.val_mse.reset(); self.val_pearson.reset()

    def test_step(self, batch_tuple: Tuple[Dict[str, torch.Tensor], Dict[str, Any]], batch_idx: int):
        tensor_batch, meta = batch_tuple
        z = tensor_batch['z']
        z_hat = self.forward(tensor_batch)
        self.test_mse.update(z_hat, z)
        self.test_pearson.update(z_hat, z)
        return {
            'preds': z_hat.detach(),
            'targets': z.detach(),
            'chrom': meta.get('chrom', None)
        }

    def on_test_epoch_end(self):
        mse = self.test_mse.compute()
        pr = self.test_pearson.compute()
        self.log_dict({"test_all/mse": mse, "test_all/pearson": pr}, prog_bar=True)
        self.test_mse.reset(); self.test_pearson.reset()

    def configure_optimizers(self):
        opt = torch.optim.AdamW(self.parameters(), lr=self.hparams.lr, weight_decay=self.hparams.weight_decay)
        # 与现工程保持一致；你可在 train.py 覆盖调度策略（OneCycleLR/Cosine+Warmup）
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=getattr(self.trainer, "max_epochs", 20))
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sch, "interval": "epoch", "monitor": "val_all/pearson"}}


# ----------------- quick self-check -----------------
if __name__ == "__main__":
    print("[cnn_encoder_r2] quick check")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    B, L = 2, SEQ_LENGTH
    model = CnnEncModelR2().to(dev).eval()
    batch = {
        "x_ref": torch.rand(B, L, 4, device=dev),
        "x_alt": torch.rand(B, L, 4, device=dev),
        "z": torch.randn(B, device=dev),
        "tss_dist": torch.tensor([256, -1024], dtype=torch.int64, device=dev),
        # 注意：snv_idx 必须 0-based（+链=10240, -链=10238）
        "snv_idx": torch.tensor([10240, 10238], dtype=torch.int64, device=dev),
    }
    with torch.no_grad():
        out = model(batch)
    print("Forward OK. out shape:", out.shape)
