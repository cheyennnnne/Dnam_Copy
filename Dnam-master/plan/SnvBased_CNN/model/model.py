# /data/cy/2510/Dnam/plan/SnvBased_CNN/model/model.py
# -*- coding: utf-8 -*-

from __future__ import annotations
from typing import List, Dict, Any, Tuple
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from torchmetrics.regression import MeanSquaredError, PearsonCorrCoef
from collections import defaultdict

from plan.SnvBased_CNN.conf.config import CFG


# -----------------------------
# 基础模块
# -----------------------------
class ResDWSBlock(nn.Module):
    """深度可分离卷积 + GN + SiLU 的残差块"""

    def __init__(self, in_ch: int, out_ch: int, k: int = 3, dilation: int = 1):
        super().__init__()
        pad = (k // 2) * dilation
        self.dw = nn.Conv1d(in_ch, in_ch, kernel_size=k, padding=pad, dilation=dilation, groups=in_ch, bias=False)
        self.pw = nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False)
        self.gn = nn.GroupNorm(num_groups=min(32, out_ch), num_channels=out_ch)
        self.act = nn.SiLU()
        self.res_proj = nn.Identity() if in_ch == out_ch else nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = self.res_proj(x)
        x = self.dw(x)
        x = self.pw(x)
        x = self.gn(x)
        x = self.act(x)
        return x + res


class HDCStack(nn.Module):
    """循环 dilation: 1,2,5"""

    def __init__(self, ch: int, layers: int = 4):
        super().__init__()
        dil_seq = [1, 2, 5]
        mods = []
        for i in range(layers):
            d = dil_seq[i % len(dil_seq)]
            mods.append(ResDWSBlock(ch, ch, k=3, dilation=d))
        self.net = nn.Sequential(*mods)

    def forward(self, x):
        return self.net(x)


class ASPP1D(nn.Module):
    """1D ASPP: 多分支空洞卷积 + 1x1"""

    def __init__(self, ch: int, rates: List[int]):
        super().__init__()
        branches = []
        for r in rates:
            pad = r
            branches.append(
                nn.Sequential(
                    nn.Conv1d(ch, ch, kernel_size=3, padding=pad, dilation=r, groups=ch, bias=False),
                    nn.Conv1d(ch, ch, kernel_size=1, bias=False),
                    nn.GroupNorm(num_groups=min(32, ch), num_channels=ch),
                    nn.SiLU(),
                )
            )
        self.branches = nn.ModuleList(branches)
        self.merge = nn.Sequential(
            nn.Conv1d(ch * len(rates), ch, kernel_size=1, bias=False),
            nn.GroupNorm(num_groups=min(32, ch), num_channels=ch),
            nn.SiLU(),
        )

    def forward(self, x):
        outs = [b(x) for b in self.branches]
        x = torch.cat(outs, dim=1)
        return self.merge(x)


class RadialEmbedding(nn.Module):
    """
    相对距离|Δ|与方向sign(Δ)嵌入，供径向注意力/FiLM使用
    修复：不使用 linspace(0, max_log)（缺 steps），改为注册标量 max_log 缓冲区。
    """

    def __init__(self, seq_len: int, d_out: int):
        super().__init__()
        self.seq_len = int(seq_len)
        self.register_buffer("max_log", torch.tensor(float(math.log2(max(2, self.seq_len))), dtype=torch.float32))
        self.emb_pos = nn.Embedding(256, d_out // 2)  # |Δ|桶（0..255）
        self.emb_sign = nn.Embedding(3, d_out - d_out // 2)  # {-1,0,+1}→{0,1,2}

    def _bucketize(self, abs_delta: torch.Tensor) -> torch.Tensor:
        x = torch.clamp(abs_delta.float(), 0, self.seq_len)
        denom = torch.clamp(self.max_log, min=1e-6)
        x = torch.log2(1.0 + x) / denom  # [0,1]
        idx = torch.clamp((x * 255.0).long(), 0, 255)  # 0..255
        return idx

    def forward(self, delta: torch.Tensor) -> torch.Tensor:
        abs_d = torch.abs(delta)
        bidx = self._bucketize(abs_d)
        pos = self.emb_pos(bidx)
        sign_map = torch.zeros_like(delta, dtype=torch.long)
        sign_map = torch.where(delta < 0, torch.tensor(0, device=delta.device), sign_map)  # -1 -> 0
        sign_map = torch.where(delta == 0, torch.tensor(1, device=delta.device), sign_map)  # 0 -> 1
        sign_map = torch.where(delta > 0, torch.tensor(2, device=delta.device), sign_map)  # +1 -> 2
        s = self.emb_sign(sign_map)
        return torch.cat([pos, s], dim=-1)  # [..., d_out]


class CondEncoder(nn.Module):
    """tss_dist 分桶 + strand 编码 -> 条件向量"""

    def __init__(self, tss_bins: List[int], d_out: int):
        super().__init__()
        self.tss_bins = torch.tensor(tss_bins)  # forward 中 .to(device)
        self.emb_tss = nn.Embedding(len(tss_bins) + 1, d_out // 2)
        self.emb_strand = nn.Embedding(2, d_out - d_out // 2)
        self.proj = nn.Linear(d_out, d_out)

    def _bucketize_tss(self, tss_dist: torch.Tensor) -> torch.Tensor:
        b = self.tss_bins.to(tss_dist.device)
        idx = torch.bucketize(tss_dist.long(), b, right=True)  # 右闭
        return idx

    def forward(self, tss_dist: torch.Tensor, strand: torch.Tensor) -> torch.Tensor:
        i = self._bucketize_tss(tss_dist)
        e1 = self.emb_tss(i)
        e2 = self.emb_strand(strand.long().clamp(0, 1))
        h = torch.cat([e1, e2], dim=-1)
        return self.proj(h)  # [B, d_out]


class RadialAttentionPool(nn.Module):
    """
    以 SNV 为原点做径向注意力池化：
      输入 F: [B, C, L]，snv_idx: [B]，cond: [B, d_c] or None
      输出 h: [B, C]
    """

    def __init__(self, d_cond: int | None = None, d_rad: int = 64, c: int = 256):
        super().__init__()
        dk = max(32, d_rad // 2)
        dq = dk
        self.k_proj = nn.Linear(d_rad + (d_cond or 0), dk)
        self.q_proj = nn.Linear(d_cond or d_rad, dq)  # 若无 cond，则用径向均值代替
        self.v_proj = nn.Conv1d(c, c, kernel_size=1, bias=False)

    def forward(self, F_in: torch.Tensor, snv_idx: torch.Tensor, rad_emb: RadialEmbedding,
                cond: torch.Tensor | None) -> torch.Tensor:
        B, C, L = F_in.shape
        device = F_in.device
        V = self.v_proj(F_in)  # [B,C,L]

        outs = []
        pos = torch.arange(L, device=device)

        for b in range(B):
            i = snv_idx[b].clamp(0, L - 1)
            delta = pos - i  # [L]
            R = rad_emb(delta)  # [L, d_rad]
            if cond is not None:
                K_inp = torch.cat([R, cond[b].unsqueeze(0).expand(L, -1)], dim=-1)  # [L, d_rad+d_cond]
                Q_inp = cond[b]  # [d_cond]
            else:
                K_inp = R
                Q_inp = R.mean(dim=0)

            K = self.k_proj(K_inp)  # [L, dk]
            Q = self.q_proj(Q_inp).unsqueeze(0)  # [1, dq]
            v_b = V[b].transpose(0, 1)  # [L,C]

            logits = (K @ Q.transpose(0, 1)).squeeze(-1) / math.sqrt(K.shape[-1])  # [L]
            alpha = torch.softmax(logits, dim=0).unsqueeze(-1)  # [L,1]
            h = (alpha * v_b).sum(dim=0)  # [C]
            outs.append(h)

        return torch.stack(outs, dim=0)  # [B,C]


class LocalBranch(nn.Module):
    """近端高分辨（不降采样），HDC/ASPP 扩感受野"""

    def __init__(self, in_ch: int, ch: int, hdc_layers: int, aspp_rates: List[int]):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_ch, ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=min(32, ch), num_channels=ch),
            nn.SiLU(),
        )
        self.hdc = HDCStack(ch, layers=hdc_layers)
        self.aspp = ASPP1D(ch, rates=aspp_rates)

    def forward(self, X_loc: torch.Tensor) -> torch.Tensor:
        x = self.stem(X_loc)
        x = self.hdc(x)
        x = self.aspp(x)
        return x  # [B,C,2W+1]


class FiLM(nn.Module):
    """远端特征的径向 FiLM 调制"""

    def __init__(self, d_rad: int, d_cond: int, ch: int):
        super().__init__()
        h = max(64, (d_rad + d_cond))
        self.mlp = nn.Sequential(
            nn.Linear(d_rad + d_cond, h),
            nn.SiLU(),
            nn.Linear(h, 2 * ch),  # gamma, beta
        )

    def forward(self, feat: torch.Tensor, delta: torch.Tensor, rad_emb: RadialEmbedding,
                cond: torch.Tensor) -> torch.Tensor:
        # feat: [B,C,L'], delta: [B,L']
        B, C, Lp = feat.shape
        R = rad_emb(delta.reshape(-1))  # [B*L', d_rad]
        Cc = cond.unsqueeze(1).expand(B, Lp, cond.shape[-1]).reshape(-1, cond.shape[-1])  # [B*L', d_cond]
        H = self.mlp(torch.cat([R, Cc], dim=-1))  # [B*L', 2C]
        H = H.view(B, Lp, 2 * C)
        gamma, beta = H[..., :C], H[..., C:]
        FTL = feat.transpose(1, 2)  # [B,L',C]
        FTL = gamma * FTL + beta
        return FTL.transpose(1, 2)  # [B,C,L']


class GlobalBranch(nn.Module):
    """远端空洞卷积金字塔；可选轻下采样"""

    def __init__(self, in_ch: int, ch: int, stride: int, aspp_rates: List[int], seq_len: int):
        super().__init__()
        self.stride = stride
        if stride and stride > 0:
            strides = self._split_stride(stride)
            mods = []
            c_in = in_ch
            for s in strides:
                mods += [
                    nn.Conv1d(c_in, ch, kernel_size=3, stride=s, padding=1, bias=False, groups=1),
                    nn.GroupNorm(num_groups=min(32, ch), num_channels=ch),
                    nn.SiLU(),
                ]
                c_in = ch
            self.down = nn.Sequential(*mods)
            self.delta_scale = stride
        else:
            self.down = nn.Sequential(
                nn.Conv1d(in_ch, ch, kernel_size=1, bias=False),
                nn.GroupNorm(num_groups=min(32, ch), num_channels=ch),
                nn.SiLU(),
            )
            self.delta_scale = 1

        self.hdc = HDCStack(ch, layers=2)
        self.aspp = ASPP1D(ch, rates=aspp_rates)

    @staticmethod
    def _split_stride(total: int) -> List[int]:
        if total is None or total <= 1:
            return []
        factors, t = [], total
        for f in (2, 2, 5, 2, 2, 5):
            if t == 1:
                break
            if t % f == 0:
                factors.append(f)
                t //= f
        if t != 1:
            factors.append(t)
        return factors


# -----------------------------
# Lightning Module
# -----------------------------
class SNV_CNN_Lit(pl.LightningModule):
    """
    输入 batch（DataModule.collate）:
      tensors = {"X_in":[B,C,L], "z":[B], "tss_dist":[B], "strand":[B], "snv_idx":[B]}
      meta = {"chrom": List[str] 长度 B}
    """

    def __init__(self, cfg=CFG):
        super().__init__()
        self.cfg = cfg
        in_ch = cfg.MODEL.INPUT_CHANNELS

        # 子模块
        self.radial_emb = RadialEmbedding(seq_len=cfg.DATA.SEQ_LEN, d_out=cfg.MODEL.RADIAL_EMB_DIM)
        self.cond_enc = CondEncoder(cfg.MODEL.TSS_BINS, cfg.MODEL.COND_DIM)

        self.local_branch = LocalBranch(
            in_ch=in_ch,
            ch=cfg.MODEL.LOCAL_CH,
            hdc_layers=cfg.MODEL.LOCAL_HDC_LAYERS,
            aspp_rates=cfg.MODEL.LOCAL_ASPP_RATES,
        )
        self.global_branch = GlobalBranch(
            in_ch=in_ch,
            ch=cfg.MODEL.GLOBAL_CH,
            stride=cfg.MODEL.GLOBAL_STRIDE,
            aspp_rates=cfg.MODEL.GLOBAL_ASPP_RATES,
            seq_len=cfg.DATA.SEQ_LEN,
        )
        self.film = FiLM(cfg.MODEL.RADIAL_EMB_DIM, cfg.MODEL.COND_DIM, cfg.MODEL.GLOBAL_CH)

        self.radial_pool_local = RadialAttentionPool(d_cond=cfg.MODEL.COND_DIM, d_rad=cfg.MODEL.RADIAL_EMB_DIM,
                                                     c=cfg.MODEL.LOCAL_CH)
        self.radial_pool_global = RadialAttentionPool(d_cond=cfg.MODEL.COND_DIM, d_rad=cfg.MODEL.RADIAL_EMB_DIM,
                                                      c=cfg.MODEL.GLOBAL_CH)

        self.fuse = nn.Sequential(
            nn.Linear(cfg.MODEL.LOCAL_CH + cfg.MODEL.GLOBAL_CH + cfg.MODEL.COND_DIM, cfg.MODEL.FUSION_HIDDEN),
            nn.SiLU(),
            nn.Linear(cfg.MODEL.FUSION_HIDDEN, cfg.MODEL.FUSION_HIDDEN),
            nn.SiLU(),
        )
        head_layers = []
        in_dim = cfg.MODEL.FUSION_HIDDEN + cfg.MODEL.COND_DIM
        last = in_dim
        for h in cfg.MODEL.HEAD_MLP[:-1]:
            head_layers += [nn.Linear(last, h), nn.SiLU(), nn.Dropout(cfg.MODEL.HEAD_DROPOUT)]
            last = h
        head_layers += [nn.Linear(last, cfg.MODEL.HEAD_MLP[-1])]
        self.head = nn.Sequential(*head_layers)

        # 统计指标
        self.train_mse = MeanSquaredError()
        self.val_mse = MeanSquaredError()
        self.val_pearson = PearsonCorrCoef()
        self.test_mse = MeanSquaredError()
        self.test_pearson = PearsonCorrCoef()

        self._val_stats = defaultdict(
            lambda: {"n": 0.0, "sx": 0.0, "sy": 0.0, "sxx": 0.0, "syy": 0.0, "sxy": 0.0, "sse": 0.0})
        self._test_stats = defaultdict(
            lambda: {"n": 0.0, "sx": 0.0, "sy": 0.0, "sxx": 0.0, "syy": 0.0, "sxy": 0.0, "sse": 0.0})

        self.save_hyperparameters(ignore=["cfg"])

    # ---- 前向
    def forward(self, tensors: Dict[str, torch.Tensor]) -> torch.Tensor:
        X_in: torch.Tensor = tensors["X_in"]  # [B,C,L]
        z: torch.Tensor = tensors["z"]
        tss_dist: torch.Tensor = tensors["tss_dist"]
        strand: torch.Tensor = tensors["strand"]
        snv_idx: torch.Tensor = tensors["snv_idx"]

        B, C, L = X_in.shape
        dev = X_in.device

        # 条件向量
        cond = self.cond_enc(tss_dist, strand)  # [B,d_c]

        # 近端裁剪（2W+1）
        W = self.cfg.MODEL.W_LOCAL
        idxs = torch.arange(-W, W + 1, device=dev)  # [2W+1]
        centers = snv_idx.clamp(0, L - 1)  # [B]
        pos = centers.unsqueeze(1) + idxs.unsqueeze(0)  # [B, 2W+1]
        pos = pos.clamp(0, L - 1)
        X_loc = torch.gather(X_in, dim=2, index=pos.unsqueeze(1).expand(B, X_in.size(1), -1))  # [B,C,2W+1]

        # 分支特征
        F_loc = self.local_branch(X_loc)  # [B,Cl,2W+1]
        h_loc = self.radial_pool_local(F_loc, snv_idx=torch.full_like(snv_idx, W), rad_emb=self.radial_emb, cond=cond)

        F_g = self.global_branch.down(X_in)  # [B,Cg,L']
        Lp = F_g.shape[-1]
        pos_g = torch.arange(Lp, device=dev)
        i_patch = torch.div(snv_idx, self.global_branch.delta_scale, rounding_mode='floor').clamp(0, Lp - 1)
        delta = pos_g.unsqueeze(0) - i_patch.unsqueeze(1)  # [B,L']
        F_g = self.global_branch.hdc(F_g)
        F_g = self.global_branch.aspp(F_g)
        F_g = self.film(F_g, delta, self.radial_emb, cond)
        h_g = self.radial_pool_global(F_g, snv_idx=i_patch, rad_emb=self.radial_emb, cond=cond)

        # 融合与读出
        g = torch.sigmoid(self.fuse(torch.cat([h_loc, h_g, cond], dim=-1)))  # [B,H]
        h = g * h_loc + (1 - g) * h_g
        out = self.head(torch.cat([h, cond], dim=-1)).squeeze(-1)  # [B]
        return out

    # ---- Pearson/MSE 聚合辅助
    @staticmethod
    def _update_stats(stats, chroms: List[str], x: torch.Tensor, y: torch.Tensor):
        assert len(chroms) == x.numel() == y.numel()
        for c, xi, yi in zip(chroms, x.tolist(), y.tolist()):
            s = stats[c]
            s['n'] += 1
            s['sx'] += xi
            s['sy'] += yi
            s['sxx'] += xi * xi
            s['syy'] += yi * yi
            s['sxy'] += xi * yi
            diff = xi - yi
            s['sse'] += diff * diff

    @staticmethod
    def _pearson_from(s: Dict[str, float]) -> float:
        n = s['n']
        if n <= 1:
            return float('nan')
        num = s['sxy'] - (s['sx'] * s['sy']) / n
        den_x = s['sxx'] - (s['sx'] * s['sx']) / n
        den_y = s['syy'] - (s['sy'] * s['sy']) / n
        den = den_x * den_y
        if den <= 0:
            return float('nan')
        return float(num / math.sqrt(den))

    @staticmethod
    def _mse_from(s: Dict[str, float]) -> float:
        if s['n'] <= 0:
            return float('nan')
        return float(s['sse'] / s['n'])

    # ---- Lightning steps
    def training_step(self, batch, *args, **kwargs):
        """宽松签名，避免包装器传参与方法绑定不一致"""
        tensors, _meta = batch if isinstance(batch, (tuple, list)) and len(batch) == 2 else (batch, {})
        z = tensors["z"]
        z_hat = self(tensors)

        loss_mse = F.mse_loss(z_hat, z)
        lambda_p = getattr(self.cfg.TRAIN, "LAMBDA_PEARSON", 0.1)
        zc = (z_hat - z_hat.mean()) / (z_hat.std(unbiased=False) + 1e-6)
        pc = (z - z.mean()) / (z.std(unbiased=False) + 1e-6)
        corr = (zc * pc).mean()
        loss = loss_mse + lambda_p * (1.0 - corr.clamp(-1, 1))

        self.log_dict({
            "train/loss": loss,
            "train/loss_mse": loss_mse,
            "train/pearson_proxy": corr.detach(),
        }, on_step=True, on_epoch=False, prog_bar=True, batch_size=z.shape[0])

        self.train_mse.update(z_hat.detach(), z.detach())
        return loss

    def on_train_epoch_end(self):
        self.log("train_epoch/mse", self.train_mse.compute(), on_step=False, on_epoch=True)
        self.train_mse.reset()

    def on_validation_epoch_start(self):
        self._val_stats.clear()

    def validation_step(self, batch, *args, **kwargs):
        """宽松签名 + 兼容 (tensors, meta) 或仅 tensors"""
        tensors, meta = batch if isinstance(batch, (tuple, list)) and len(batch) == 2 else (batch, {})
        z_hat = self(tensors)
        z = tensors["z"]

        # --- FIX ---
        # 1. 保持 GPU 张量用于 torchmetrics update (适配 torch.compile)
        zh_gpu = z_hat.detach()
        zy_gpu = z.detach()
        self.val_mse.update(zh_gpu, zy_gpu)
        self.val_pearson.update(zh_gpu, zy_gpu)

        # 2. 仅为 _update_stats (使用 .tolist()) 准备 CPU 张量
        zh_cpu = zh_gpu.cpu().float()
        zy_cpu = zy_gpu.cpu().float()

        chroms = meta.get("chrom", ["?"] * z.shape[0]) if isinstance(meta, dict) else ["?"] * z.shape[0]
        self._update_stats(self._val_stats, chroms, zh_cpu, zy_cpu)
        # --- END FIX ---

    def on_validation_epoch_end(self):
        self.log_dict({
            "val_all/mse": self.val_mse.compute(),
            "val_all/pearson": self.val_pearson.compute()
        }, on_step=False, on_epoch=True, prog_bar=True)
        self.val_mse.reset()
        self.val_pearson.reset()

        if len(self._val_stats) > 0:
            r_mean_vals, mse_mean_vals = [], []
            for ch, s in sorted(self._val_stats.items()):
                r = self._pearson_from(s)
                mse = self._mse_from(s)
                if r == r:
                    r_mean_vals.append(r)
                if mse == mse:
                    mse_mean_vals.append(mse)
                self.log_dict({
                    f"val_{ch}/pearson": torch.tensor(r, device=self.device),
                    f"val_{ch}/mse": torch.tensor(mse, device=self.device),
                }, on_step=False, on_epoch=True)

            if r_mean_vals:
                self.log("val_perchrom/pearson_mean", sum(r_mean_vals) / max(1, len(r_mean_vals)),
                         on_step=False, on_epoch=True)
            if mse_mean_vals:
                self.log("val_perchrom/mse_mean", sum(mse_mean_vals) / max(1, len(mse_mean_vals)),
                         on_step=False, on_epoch=True)

    def on_test_epoch_start(self):
        self._test_stats.clear()

    def test_step(self, batch, *args, **kwargs):
        tensors, meta = batch if isinstance(batch, (tuple, list)) and len(batch) == 2 else (batch, {})
        z_hat = self(tensors)
        z = tensors["z"]

        # --- FIX ---
        # 1. 保持 GPU 张量用于 torchmetrics update
        zh_gpu = z_hat.detach()
        zy_gpu = z.detach()
        self.test_mse.update(zh_gpu, zy_gpu)
        self.test_pearson.update(zh_gpu, zy_gpu)

        # 2. 仅为 _update_stats (使用 .tolist()) 准备 CPU 张量
        zh_cpu = zh_gpu.cpu().float()
        zy_cpu = zy_gpu.cpu().float()

        chroms = meta.get("chrom", ["?"] * z.shape[0]) if isinstance(meta, dict) else ["?"] * z.shape[0]
        self._update_stats(self._test_stats, chroms, zh_cpu, zy_cpu)
        # --- END FIX ---

    def on_test_epoch_end(self):
        self.log_dict({
            "test_all/mse": self.test_mse.compute(),
            "test_all/pearson": self.test_pearson.compute()
        }, prog_bar=True, on_step=False, on_epoch=True)
        self.test_mse.reset()
        self.test_pearson.reset()

        if len(self._test_stats) > 0:
            r_mean_vals, mse_mean_vals = [], []
            for ch, s in sorted(self._test_stats.items()):
                r = self._pearson_from(s)
                mse = self._mse_from(s)
                if r == r:
                    r_mean_vals.append(r)
                if mse == mse:
                    mse_mean_vals.append(mse)
                self.log_dict({
                    f"test_{ch}/pearson": torch.tensor(r, device=self.device),
                    f"test_{ch}/mse": torch.tensor(mse, device=self.device),
                }, on_step=False, on_epoch=True)

            if r_mean_vals:
                self.log("test_perchrom/pearson_mean", sum(r_mean_vals) / max(1, len(r_mean_vals)),
                         on_step=False, on_epoch=True)
            if mse_mean_vals:
                self.log("test_perchrom/mse_mean", sum(mse_mean_vals) / max(1, len(mse_mean_vals)),
                         on_step=False, on_epoch=True)

    # ---- 优化与调度
    def configure_optimizers(self):
        tr = self.cfg.TRAIN
        lr = getattr(tr, "LR", None) or getattr(tr, "LEARNING_RATE", 2e-4)
        wd = getattr(tr, "WD", None) or getattr(tr, "WEIGHT_DECAY", 1e-2)
        betas = getattr(tr, "BETAS", (0.9, 0.999))
        opt = torch.optim.AdamW(self.parameters(), lr=lr, betas=betas, weight_decay=wd)

        sch_type = getattr(tr, "SCHEDULER", "cosine")
        warmup = int(getattr(tr, "WARMUP_EPOCHS", 0))
        if sch_type.lower() != "cosine":
            return {"optimizer": opt}

        max_epochs = self.trainer.max_epochs if self.trainer is not None else getattr(tr, "MAX_EPOCHS", 20)

        def lr_lambda(epoch):
            if epoch < warmup:
                return float(epoch + 1) / float(max(1, warmup))
            t = (epoch - warmup) / max(1, (max_epochs - warmup))
            return 0.5 * (1 + math.cos(math.pi * t))

        sch = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_lambda)
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sch, "interval": "epoch"}}


# -----------------------------
# 自检（可选）
# -----------------------------
if __name__ == "__main__":
    B = 2
    L = CFG.DATA.SEQ_LEN
    C = CFG.MODEL.INPUT_CHANNELS
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = SNV_CNN_Lit(CFG).to(dev)
    tensors = {
        "X_in": torch.randn(B, C, L, device=dev),
        "z": torch.randn(B, device=dev),
        "tss_dist": torch.tensor([128, -4096], dtype=torch.long, device=dev),
        "strand": torch.tensor([0, 1], dtype=torch.long, device=dev),
        "snv_idx": torch.tensor([CFG.DATA.SNV_IDX_POS, CFG.DATA.SNV_IDX_NEG], dtype=torch.long, device=dev),
    }
    with torch.no_grad():
        out = model(tensors)
    print("OK, z_hat shape:", out.shape)