# -*- coding: utf-8 -*-
from __future__ import annotations
import os
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional

import torch
from torch.utils.data import Dataset
import numpy as np

from plan.Snv_CNN.conf.config import CFG

def _to_tensor(x, dtype=torch.float32) -> torch.Tensor:
    if isinstance(x, torch.Tensor): return x.to(dtype=dtype)
    return torch.tensor(x, dtype=dtype)

def _safe_get(d: Dict[str, Any], keys: List[str], default=None):
    for k in keys:
        if k in d: return d[k]
        for kk in d.keys():
            if kk.lower() == k.lower(): return d[kk]
    return default

def _strand_to_id(x) -> int:
    if isinstance(x, (bytes, bytearray)): x = x.decode("utf-8")
    if isinstance(x, str):
        x = x.strip()
        if x in ["+", "plus", "pos", "positive", "forward"]: return 0
        if x in ["-", "minus", "neg", "negative", "reverse"]: return 1
    if isinstance(x, (int, np.integer)): return int(x) if x in (0,1) else 0
    return 0

def triangular_mask(L: int, center: int, radius: int, device=None) -> torch.Tensor:
    if radius <= 0:
        m = torch.zeros(L, 1, device=device)
        if 0 <= center < L: m[center,0] = 1.0
        return m
    idx = torch.arange(L, device=device).unsqueeze(-1)
    dist = (idx - int(center)).abs().float()
    m = (1.0 - dist / float(radius)).clamp(min=0.0)
    return m

def _ensure_lc_shape(x: torch.Tensor) -> torch.Tensor:
    if x.ndim == 1: return x.unsqueeze(-1)
    if x.ndim != 2: raise ValueError(f"Expect [L,C], got {tuple(x.shape)}")
    L, C = x.shape
    if L < C: return x.transpose(0,1).contiguous()
    return x

def _concat_channels(*xs: torch.Tensor) -> torch.Tensor:
    xs_std = [_ensure_lc_shape(x) for x in xs]
    return torch.cat(xs_std, dim=-1)

class PTDataset(Dataset):
    def __init__(
        self,
        dir_path: Path,
        chrom_filter: Optional[List[str]] = None,
        include_alt_in_context: Optional[bool] = None,
        use_soft_diff: Optional[bool] = None,
        soft_radius: Optional[int] = None,
    ):
        super().__init__()
        self.dir_path = Path(dir_path)
        assert self.dir_path.is_dir(), f"Not a directory: {self.dir_path}"

        self.include_alt = CFG.MODEL.INCLUDE_ALT_IN_CONTEXT if include_alt_in_context is None else include_alt_in_context
        self.use_soft_diff = CFG.MODEL.USE_SOFT_DIFF if use_soft_diff is None else use_soft_diff
        self.soft_radius = CFG.MODEL.SOFT_RADIUS if soft_radius is None else soft_radius

        files = sorted([p for p in self.dir_path.glob('*.pt')])
        if not files: raise FileNotFoundError(f"No .pt files under {self.dir_path}")
        if chrom_filter:
            keep = []
            for p in files:
                name = p.stem
                if any(name.endswith(c) or name == c for c in chrom_filter):
                    keep.append(p)
            files = keep or files
        self.files: List[Path] = files

        self.samples: List[Dict[str, Any]] = []
        for pt in self.files:
            payload = torch.load(pt, map_location="cpu")
            X_ref = _safe_get(payload, ["x_ref","X_ref"])
            X_alt = _safe_get(payload, ["x_alt","X_alt"])
            Z     = _safe_get(payload, ["z","y","target"])
            TSS   = _safe_get(payload, ["tss_dist","tss","tss_distance"])
            STR   = _safe_get(payload, ["strand","strand_id"])
            SNV   = _safe_get(payload, ["snv_idx","snv_index"])
            if X_ref is None or X_alt is None or Z is None:
                raise KeyError(f"File {pt} missing x_ref/x_alt/z")

            X_ref = torch.as_tensor(X_ref, dtype=torch.float32)
            X_alt = torch.as_tensor(X_alt, dtype=torch.float32)
            if X_ref.ndim == 2: X_ref = X_ref.unsqueeze(0)
            if X_alt.ndim == 2: X_alt = X_alt.unsqueeze(0)
            N, L, C = X_ref.shape
            z = torch.as_tensor(Z, dtype=torch.float32).view(-1)
            assert z.shape[0] == N

            if TSS is None:
                tss = torch.zeros(N, dtype=torch.long)
            else:
                tss = torch.as_tensor(TSS).view(-1).long()
                if tss.shape[0] != N:
                    tss = tss.repeat(N) if tss.numel() == 1 else (_ for _ in ()).throw(ValueError(f"tss_dist length {tss.shape[0]} != N {N}"))

            if STR is None:
                strand = torch.zeros(N, dtype=torch.long)
            else:
                if isinstance(STR, (list, tuple, np.ndarray, torch.Tensor)):
                    strand = torch.as_tensor([_strand_to_id(s) for s in STR]).view(-1).long()
                else:
                    strand = torch.as_tensor([_strand_to_id(STR)] * N).long()
                if strand.shape[0] != N:
                    raise ValueError(f"strand length {strand.shape[0]} != N {N}")

            if SNV is None:
                snv_idx = torch.where(
                    strand == 0,
                    torch.as_tensor(CFG.DATA.SNV_IDX_POS).repeat(N),
                    torch.as_tensor(CFG.DATA.SNV_IDX_NEG).repeat(N)
                ).long()
            else:
                snv_idx = torch.as_tensor(SNV).view(-1).long()
                if snv_idx.shape[0] != N:
                    snv_idx = snv_idx.repeat(N) if snv_idx.numel() == 1 else (_ for _ in ()).throw(ValueError(f"snv_idx length {snv_idx.shape[0]} != N {N}"))

            chrom_name = pt.stem
            for i in range(N):
                self.samples.append({
                    "x_ref": X_ref[i],
                    "x_alt": X_alt[i],
                    "z": z[i],
                    "tss_dist": tss[i],
                    "strand": strand[i],
                    "snv_idx": snv_idx[i],
                    "chrom": chrom_name,
                })

        self.seq_len = CFG.DATA.SEQ_LEN
        if len(self.samples) == 0: raise RuntimeError("No samples loaded.")
        any_L = self.samples[0]["x_ref"].shape[0]
        if any_L != self.seq_len:
            print(f"[PTDataset] Warning: sample length {any_L} != CFG.DATA.SEQ_LEN {self.seq_len}")

        print(f"[PTDataset] Loaded {len(self.samples)} samples from {self.dir_path} (files={len(self.files)}). include_alt={self.include_alt}, soft_diff={self.use_soft_diff}")

    def __len__(self) -> int: return len(self.samples)

    def _build_input_channels(self, x_ref: torch.Tensor, x_alt: torch.Tensor, snv_idx: int) -> torch.Tensor:
        L = x_ref.shape[0]
        device = x_ref.device
        if self.include_alt: ctx = _concat_channels(x_ref, x_alt)
        else: ctx = _ensure_lc_shape(x_ref)

        diff = (x_alt - x_ref).abs()
        d1 = 0.5 * diff.sum(dim=-1, keepdim=True)
        d1_zero = torch.zeros_like(d1)
        if 0 <= int(snv_idx) < L: d1_zero[int(snv_idx),0] = 1.0
        d1 = d1_zero

        if self.use_soft_diff:
            m = triangular_mask(L, int(snv_idx), self.soft_radius, device=device)
            dsoft = m * d1
        else:
            dsoft = torch.zeros_like(d1)

        center = torch.zeros(L, 1, device=device)
        if 0 <= int(snv_idx) < L: center[int(snv_idx),0] = 1.0

        X_lc = _concat_channels(ctx, d1, dsoft, center)
        X_cl = X_lc.transpose(0,1).contiguous()
        return X_cl

    def __getitem__(self, idx: int) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
        s = self.samples[idx]
        x_ref = _ensure_lc_shape(s["x_ref"])
        x_alt = _ensure_lc_shape(s["x_alt"])
        z     = _to_tensor(s["z"]).view(1)
        tss_dist = torch.as_tensor(int(s["tss_dist"])).view(1).long()
        strand   = torch.as_tensor(int(_strand_to_id(s["strand"]))).view(1).long()
        snv_idx  = torch.as_tensor(int(s["snv_idx"])).view(1).long()

        X_in = self._build_input_channels(x_ref, x_alt, int(snv_idx.item()))
        tensors = {
            "X_in": X_in,
            "z": z.squeeze(0),
            "tss_dist": tss_dist.squeeze(0),
            "strand": strand.squeeze(0),
            "snv_idx": snv_idx.squeeze(0),
        }
        meta = {"chrom": s["chrom"]}
        return tensors, meta
