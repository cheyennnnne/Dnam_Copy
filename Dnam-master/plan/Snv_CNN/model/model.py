# -*- coding: utf-8 -*-
from __future__ import annotations
from typing import List, Dict, Any, Tuple
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from plan.Snv_CNN.conf.config import CFG

class ResDWSBlock(nn.Module):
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
        x = self.dw(x); x = self.pw(x); x = self.gn(x); x = self.act(x)
        return x + res

class HDCStack(nn.Module):
    def __init__(self, ch: int, layers: int = 4):
        super().__init__()
        dil_seq = [1,2,5]
        self.net = nn.Sequential(*[ResDWSBlock(ch, ch, k=3, dilation=dil_seq[i%3]) for i in range(layers)])
    def forward(self, x): return self.net(x)

class ASPP1D(nn.Module):
    def __init__(self, ch: int, rates: List[int]):
        super().__init__()
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(ch, ch, kernel_size=3, padding=r, dilation=r, groups=ch, bias=False),
                nn.Conv1d(ch, ch, kernel_size=1, bias=False),
                nn.GroupNorm(num_groups=min(32, ch), num_channels=ch),
                nn.SiLU(),
            ) for r in rates
        ])
        self.merge = nn.Sequential(
            nn.Conv1d(ch*len(rates), ch, kernel_size=1, bias=False),
            nn.GroupNorm(num_groups=min(32, ch), num_channels=ch),
            nn.SiLU(),
        )
    def forward(self, x):
        outs = [b(x) for b in self.branches]
        x = torch.cat(outs, dim=1)
        return self.merge(x)

class RadialEmbedding(nn.Module):
    def __init__(self, seq_len: int, d_out: int):
        super().__init__()
        self.seq_len = int(seq_len)
        self.register_buffer("max_log", torch.tensor(float(math.log2(max(2, self.seq_len))), dtype=torch.float32))
        self.emb_pos = nn.Embedding(256, d_out // 2)
        self.emb_sign = nn.Embedding(3, d_out - d_out // 2)
    def _bucketize(self, abs_delta: torch.Tensor) -> torch.Tensor:
        x = torch.clamp(abs_delta.float(), 0, self.seq_len)
        denom = torch.clamp(self.max_log, min=1e-6)
        x = torch.log2(1.0 + x) / denom
        idx = torch.clamp((x * 255.0).long(), 0, 255)
        return idx
    def forward(self, delta: torch.Tensor) -> torch.Tensor:
        abs_d = torch.abs(delta)
        bidx = self._bucketize(abs_d)
        pos = self.emb_pos(bidx)
        sign_map = torch.zeros_like(delta, dtype=torch.long)
        sign_map = torch.where(delta < 0, torch.tensor(0, device=delta.device), sign_map)
        sign_map = torch.where(delta == 0, torch.tensor(1, device=delta.device), sign_map)
        sign_map = torch.where(delta > 0, torch.tensor(2, device=delta.device), sign_map)
        s = self.emb_sign(sign_map)
        return torch.cat([pos, s], dim=-1)

class CondEncoder(nn.Module):
    def __init__(self, tss_bins: List[int], d_out: int):
        super().__init__()
        self.register_buffer("tss_bins_buf", torch.tensor(tss_bins, dtype=torch.long))
        self.emb_tss = nn.Embedding(len(tss_bins)+1, d_out // 2)
        self.emb_strand = nn.Embedding(2, d_out - d_out // 2)
        self.proj = nn.Linear(d_out, d_out)
    def _bucketize_tss(self, tss_dist: torch.Tensor) -> torch.Tensor:
        b = self.tss_bins_buf.to(tss_dist.device)
        idx = torch.bucketize(tss_dist.long(), b, right=True)
        return idx
    def forward(self, tss_dist: torch.Tensor, strand: torch.Tensor) -> torch.Tensor:
        i = self._bucketize_tss(tss_dist)
        e1 = self.emb_tss(i)
        e2 = self.emb_strand(strand.long().clamp(0,1))
        h = torch.cat([e1, e2], dim=-1)
        return self.proj(h)

class RadialAttentionPool(nn.Module):
    def __init__(self, d_cond: int|None = None, d_rad: int = 64, c: int = 256):
        super().__init__()
        dk = max(32, d_rad // 2); dq = dk
        self.k_proj = nn.Linear(d_rad + (d_cond or 0), dk)
        self.q_proj = nn.Linear(d_cond or d_rad, dq)
        self.v_proj = nn.Conv1d(c, c, kernel_size=1, bias=False)
    def forward(self, F_in: torch.Tensor, snv_idx: torch.Tensor, rad_emb: RadialEmbedding,
                cond: torch.Tensor|None) -> torch.Tensor:
        B, C, L = F_in.shape
        device = F_in.device
        V = self.v_proj(F_in)
        outs = []
        pos = torch.arange(L, device=device)
        for b in range(B):
            i = snv_idx[b].clamp(0, L-1)
            delta = pos - i
            R = rad_emb(delta)
            if cond is not None:
                K_inp = torch.cat([R, cond[b].unsqueeze(0).expand(L, -1)], dim=-1)
                Q_inp = cond[b]
            else:
                K_inp = R
                Q_inp = R.mean(dim=0)
            K = self.k_proj(K_inp)
            Q = self.q_proj(Q_inp).unsqueeze(0)
            v_b = V[b].transpose(0,1)
            logits = (K @ Q.transpose(0,1)).squeeze(-1) / math.sqrt(K.shape[-1])
            alpha = torch.softmax(logits, dim=0).unsqueeze(-1)
            h = (alpha * v_b).sum(dim=0)
            outs.append(h)
        return torch.stack(outs, dim=0)

class LocalBranch(nn.Module):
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
        return x

class FiLM(nn.Module):
    def __init__(self, d_rad: int, d_cond: int, ch: int):
        super().__init__()
        h = max(64, d_rad + d_cond)
        self.mlp = nn.Sequential(
            nn.Linear(d_rad + d_cond, h),
            nn.SiLU(),
            nn.Linear(h, 2 * ch),
        )
    def forward(self, feat: torch.Tensor, delta: torch.Tensor, rad_emb: RadialEmbedding,
                cond: torch.Tensor) -> torch.Tensor:
        B, C, Lp = feat.shape
        R = rad_emb(delta.reshape(-1))
        Cc = cond.unsqueeze(1).expand(B, Lp, cond.shape[-1]).reshape(-1, cond.shape[-1])
        H = self.mlp(torch.cat([R, Cc], dim=-1)).view(B, Lp, 2*C)
        gamma, beta = H[..., :C], H[..., C:]
        FTL = feat.transpose(1,2)
        FTL = gamma * FTL + beta
        return FTL.transpose(1,2)

class GlobalBranch(nn.Module):
    def __init__(self, in_ch: int, ch: int, stride: int, aspp_rates: List[int], seq_len: int):
        super().__init__()
        self.stride = stride
        if stride and stride > 0:
            strides = self._split_stride(stride)
            mods = []; c_in = in_ch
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
        if total is None or total <= 1: return []
        factors, t = [], total
        for f in (2,2,5,2,2,5):
            if t == 1: break
            if t % f == 0:
                factors.append(f); t //= f
        if t != 1: factors.append(t)
        return factors

class SNV_CNN(nn.Module):
    def __init__(self, cfg=CFG):
        super().__init__()
        self.cfg = cfg
        in_ch = cfg.MODEL.INPUT_CHANNELS
        self.radial_emb = RadialEmbedding(seq_len=cfg.DATA.SEQ_LEN, d_out=cfg.MODEL.RADIAL_EMB_DIM)
        self.cond_enc = CondEncoder(cfg.MODEL.TSS_BINS, cfg.MODEL.COND_DIM)
        self.local_branch = LocalBranch(in_ch=in_ch, ch=cfg.MODEL.LOCAL_CH,
                                        hdc_layers=cfg.MODEL.LOCAL_HDC_LAYERS,
                                        aspp_rates=cfg.MODEL.LOCAL_ASPP_RATES)
        self.global_branch = GlobalBranch(in_ch=in_ch, ch=cfg.MODEL.GLOBAL_CH,
                                          stride=cfg.MODEL.GLOBAL_STRIDE,
                                          aspp_rates=cfg.MODEL.GLOBAL_ASPP_RATES,
                                          seq_len=cfg.DATA.SEQ_LEN)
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

    def forward(self, tensors: Dict[str, torch.Tensor]) -> torch.Tensor:
        X_in: torch.Tensor = tensors["X_in"]
        tss_dist: torch.Tensor = tensors["tss_dist"]
        strand: torch.Tensor = tensors["strand"]
        snv_idx: torch.Tensor = tensors["snv_idx"]
        B, C, L = X_in.shape
        dev = X_in.device
        cond = self.cond_enc(tss_dist, strand)
        W = self.cfg.MODEL.W_LOCAL
        idxs = torch.arange(-W, W+1, device=dev)
        centers = snv_idx.clamp(0, L-1)
        pos = centers.unsqueeze(1) + idxs.unsqueeze(0)
        pos = pos.clamp(0, L-1)
        X_loc = torch.gather(X_in, dim=2, index=pos.unsqueeze(1).expand(B, X_in.size(1), -1))
        F_loc = self.local_branch(X_loc)
        h_loc = self.radial_pool_local(F_loc, snv_idx=torch.full_like(snv_idx, W), rad_emb=self.radial_emb, cond=cond)
        F_g = self.global_branch.down(X_in)
        Lp = F_g.shape[-1]
        pos_g = torch.arange(Lp, device=dev)
        i_patch = torch.div(snv_idx, self.global_branch.delta_scale, rounding_mode='floor').clamp(0, Lp-1)
        delta = pos_g.unsqueeze(0) - i_patch.unsqueeze(1)
        F_g = self.global_branch.hdc(F_g)
        F_g = self.global_branch.aspp(F_g)
        F_g = self.film(F_g, delta, self.radial_emb, cond)
        h_g = self.radial_pool_global(F_g, snv_idx=i_patch, rad_emb=self.radial_emb, cond=cond)
        g = torch.sigmoid(self.fuse(torch.cat([h_loc, h_g, cond], dim=-1)))
        h = g * h_loc + (1 - g) * h_g
        out = self.head(torch.cat([h, cond], dim=-1)).squeeze(-1)
        return out
