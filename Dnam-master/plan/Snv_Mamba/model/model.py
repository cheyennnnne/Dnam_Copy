# -*- coding: utf-8 -*-
from __future__ import annotations
from typing import Dict, List, Optional
import os, math
import torch
import torch.nn as nn
import torch.nn.functional as F

from plan.Snv_Mamba.conf.config import CFG

# -----------------------------
# 参数（脚本开头硬编码）
# -----------------------------
D_MODEL = CFG.MODEL.D_MODEL
N_LAYERS_LOCAL = CFG.MODEL.N_LAYERS_LOCAL
N_LAYERS_GLOBAL = CFG.MODEL.N_LAYERS_GLOBAL
GLOBAL_STRIDE = CFG.MODEL.GLOBAL_STRIDE
COND_DIM = CFG.MODEL.COND_DIM
RAD_DIM = CFG.MODEL.RADIAL_EMB_DIM
FUSION_HIDDEN = CFG.MODEL.FUSION_HIDDEN
HEAD_MLP = CFG.MODEL.HEAD_MLP
HEAD_DROPOUT = CFG.MODEL.HEAD_DROPOUT
INPUT_CHANNELS = CFG.MODEL.INPUT_CHANNELS
SEQ_LEN = CFG.DATA.SEQ_LEN
W_LOCAL = CFG.MODEL.W_LOCAL
TSS_BINS = CFG.MODEL.TSS_BINS
DROPOUT = CFG.MODEL.DROPOUT

os.makedirs(CFG.PATHS.LOG_DIR, exist_ok=True)
os.makedirs(CFG.PATHS.CKPT_DIR, exist_ok=True)

# -----------------------------
# 基础组件：条件与径向
# -----------------------------
class RadialEmbedding(nn.Module):
    def __init__(self, seq_len: int, d_out: int):
        super().__init__()
        self.seq_len = int(seq_len)
        self.register_buffer("max_log", torch.tensor(float(math.log2(max(2, self.seq_len))), dtype=torch.float32))
        self.emb_pos = nn.Embedding(256, d_out // 2)
        self.emb_sign = nn.Embedding(3, d_out - d_out // 2)

    def _bucket(self, abs_delta: torch.Tensor) -> torch.Tensor:
        x = torch.clamp(abs_delta.float(), 0, self.seq_len)
        denom = torch.clamp(self.max_log, min=1e-6)
        x = torch.log2(1.0 + x) / denom
        return torch.clamp((x * 255.0).long(), 0, 255)

    def forward(self, delta: torch.Tensor) -> torch.Tensor:
        bidx = self._bucket(delta.abs())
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
        self.tss_bins = torch.tensor(tss_bins)
        self.emb_tss = nn.Embedding(len(tss_bins)+1, d_out//2)
        self.emb_strand = nn.Embedding(2, d_out - d_out//2)
        self.proj = nn.Linear(d_out, d_out)

    def _bucket_tss(self, tss: torch.Tensor) -> torch.Tensor:
        b = self.tss_bins.to(tss.device)
        return torch.bucketize(tss.long(), b, right=True)

    def forward(self, tss_dist: torch.Tensor, strand: torch.Tensor) -> torch.Tensor:
        i = self._bucket_tss(tss_dist)
        e1 = self.emb_tss(i)
        e2 = self.emb_strand(strand.long().clamp(0,1))
        return self.proj(torch.cat([e1, e2], dim=-1))

class RadialAttentionPool(nn.Module):
    def __init__(self, d_cond: Optional[int], d_rad: int, c: int):
        super().__init__()
        dk = max(32, d_rad // 2)
        dq = dk
        self.k_proj = nn.Linear(d_rad + (d_cond or 0), dk)
        self.q_proj = nn.Linear(d_cond or d_rad, dq)
        self.v_proj = nn.Conv1d(c, c, kernel_size=1, bias=False)

    def forward(self, F_in: torch.Tensor, snv_idx: torch.Tensor, rad_emb: RadialEmbedding,
                cond: Optional[torch.Tensor]) -> torch.Tensor:
        B, C, L = F_in.shape
        V = self.v_proj(F_in)  # [B,C,L]
        pos = torch.arange(L, device=F_in.device)
        outs = []
        for b in range(B):
            i = snv_idx[b].clamp(0, L-1)
            delta = pos - i
            R = rad_emb(delta)  # [L, d_rad]
            if cond is not None:
                K_inp = torch.cat([R, cond[b].unsqueeze(0).expand(L, -1)], dim=-1)
                Q_inp = cond[b]
            else:
                K_inp = R
                Q_inp = R.mean(dim=0)
            K = self.k_proj(K_inp)                   # [L, dk]
            Q = self.q_proj(Q_inp).unsqueeze(0)      # [1, dq]
            v_b = V[b].transpose(0,1)                # [L, C]
            logits = (K @ Q.transpose(0,1)).squeeze(-1) / math.sqrt(K.shape[-1])
            alpha = torch.softmax(logits, dim=0).unsqueeze(-1)
            outs.append((alpha * v_b).sum(dim=0))
        return torch.stack(outs, dim=0)              # [B,C]

# -----------------------------
# Mamba 主干（mamba_ssm 可用则用，否则回退）
# -----------------------------
class _FallbackConvSSM(nn.Module):
    def __init__(self, d_model: int, n_layers: int, dropout: float):
        super().__init__()
        mods = []
        for _ in range(n_layers):
            mods += [
                nn.Conv1d(d_model, d_model, 3, padding=1, groups=d_model, bias=False),
                nn.Conv1d(d_model, d_model, 1, bias=False),
                nn.GroupNorm(num_groups=min(32, d_model), num_channels=d_model),
                nn.SiLU(),
                nn.Dropout(dropout),
            ]
        self.net = nn.Sequential(*mods)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1,2)      # [B,D,L]
        x = self.net(x)           # [B,D,L]
        return x.transpose(1,2)   # [B,L,D]

class MambaStack1D(nn.Module):
    def __init__(self, in_ch: int, d_model: int, n_layers: int, dropout: float):
        super().__init__()
        self.proj_in = nn.Conv1d(in_ch, d_model, kernel_size=1, bias=False)
        try:
            from mamba_ssm import Mamba
            self.blocks = nn.ModuleList([Mamba(d_model=d_model, dropout=dropout) for _ in range(n_layers)])
            self.use_mamba = True
        except Exception:
            self.blocks = _FallbackConvSSM(d_model=d_model, n_layers=n_layers, dropout=dropout)
            self.use_mamba = False
        self.proj_out = nn.Conv1d(d_model, in_ch, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj_in(x).transpose(1,2)  # [B,L,D]
        if self.use_mamba:
            for blk in self.blocks:
                h = blk(h)
        else:
            h = self.blocks(h)
        h = h.transpose(1,2)                # [B,D,L] -> [B,C',L]
        return self.proj_out(h)             # [B,in_ch,L]

# -----------------------------
# 主模型
# -----------------------------
class SNV_Mamba(nn.Module):
    def __init__(self):
        super().__init__()
        c_in = INPUT_CHANNELS

        self.radial_emb = RadialEmbedding(seq_len=SEQ_LEN, d_out=RAD_DIM)
        self.cond_enc   = CondEncoder(TSS_BINS, d_out=COND_DIM)

        # 局部
        self.local_mamba = MambaStack1D(in_ch=c_in, d_model=D_MODEL, n_layers=N_LAYERS_LOCAL, dropout=DROPOUT)

        # 全局（降采样后再堆 Mamba）
        self.down = nn.Sequential(
            nn.Conv1d(c_in, c_in, kernel_size=3, stride=max(1, GLOBAL_STRIDE), padding=1, bias=False),
            nn.GroupNorm(num_groups=min(32, c_in), num_channels=c_in),
            nn.SiLU(),
        )
        self.global_mamba = MambaStack1D(in_ch=c_in, d_model=D_MODEL, n_layers=N_LAYERS_GLOBAL, dropout=DROPOUT)

        # 径向池化
        self.pool_local  = RadialAttentionPool(d_cond=COND_DIM, d_rad=RAD_DIM, c=c_in)
        self.pool_global = RadialAttentionPool(d_cond=COND_DIM, d_rad=RAD_DIM, c=c_in)

        # 通道级门控：输出维度 = c_in（与 h_loc/h_g 匹配）
        gate_in_dim = c_in * 2 + COND_DIM
        self.gate = nn.Sequential(
            nn.Linear(gate_in_dim, FUSION_HIDDEN),
            nn.SiLU(),
            nn.Linear(FUSION_HIDDEN, c_in)
        )

        # 读出头
        head_layers = []
        last = c_in + COND_DIM
        for h in HEAD_MLP[:-1]:
            head_layers += [nn.Linear(last, h), nn.SiLU(), nn.Dropout(HEAD_DROPOUT)]
            last = h
        head_layers += [nn.Linear(last, HEAD_MLP[-1])]
        self.head = nn.Sequential(*head_layers)

    def forward(self, tensors: Dict[str, torch.Tensor]) -> torch.Tensor:
        X_in = tensors["X_in"]            # [B,C,L]
        tss = tensors["tss_dist"]
        strand = tensors["strand"]
        snv_idx = tensors["snv_idx"]

        B, C, L = X_in.shape
        dev = X_in.device
        cond = self.cond_enc(tss, strand)                 # [B, d_c]

        # 局部窗口
        W = W_LOCAL
        idxs = torch.arange(-W, W+1, device=dev)
        centers = snv_idx.clamp(0, L-1)
        pos = centers.unsqueeze(1) + idxs.unsqueeze(0)
        pos = pos.clamp(0, L-1)
        X_loc = torch.gather(X_in, 2, pos.unsqueeze(1).expand(B, C, -1))  # [B,C,2W+1]
        F_loc = self.local_mamba(X_loc)
        h_loc = self.pool_local(F_loc, snv_idx=torch.full_like(snv_idx, W), rad_emb=self.radial_emb, cond=cond)  # [B,C]

        # 全局
        X_g = self.down(X_in)                              # [B,C,L']
        Lp = X_g.shape[-1]
        F_g = self.global_mamba(X_g)
        i_patch = torch.div(snv_idx, max(1, GLOBAL_STRIDE), rounding_mode='floor').clamp(0, Lp-1)
        h_g   = self.pool_global(F_g, snv_idx=i_patch, rad_emb=self.radial_emb, cond=cond)                       # [B,C]

        # 通道级门控融合
        g = torch.sigmoid(self.gate(torch.cat([h_loc, h_g, cond], dim=-1)))  # [B,C]
        h = g * h_loc + (1.0 - g) * h_g                                       # [B,C]

        # 读出
        out = self.head(torch.cat([h, cond], dim=-1)).squeeze(-1)             # [B]
        return out
