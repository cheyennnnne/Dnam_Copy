# -*- coding: utf-8 -*-
from __future__ import annotations
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional
import os
import numpy as np
import torch
from torch.utils.data import Dataset

from plan.Snv_Mamba.conf.config import CFG

# -----------------------------
# 参数（脚本开头硬编码）
# -----------------------------
SEQ_LEN = CFG.DATA.SEQ_LEN
INCLUDE_ALT = CFG.MODEL.INCLUDE_ALT_IN_CONTEXT
USE_SOFT_DIFF = CFG.MODEL.USE_SOFT_DIFF
SOFT_RADIUS = CFG.MODEL.SOFT_RADIUS

# 目录存在性保证（按需）
os.makedirs(CFG.PATHS.LOG_DIR, exist_ok=True)
os.makedirs(CFG.PATHS.CKPT_DIR, exist_ok=True)

# -----------------------------
# 工具函数
# -----------------------------
def _to_tensor(x, dtype=torch.float32) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.to(dtype=dtype)
    return torch.tensor(x, dtype=dtype)

def _strand_to_id(x) -> int:
    if isinstance(x, (bytes, bytearray)):
        x = x.decode("utf-8")
    if isinstance(x, str):
        s = x.strip()
        if s in ["+", "plus", "pos", "positive", "forward"]: return 0
        if s in ["-", "minus", "neg", "negative", "reverse"]: return 1
    if isinstance(x, (int, np.integer)):
        return int(x) if int(x) in (0,1) else 0
    return 0

def triangular_mask(L: int, center: int, radius: int, device=None) -> torch.Tensor:
    if radius <= 0:
        m = torch.zeros(L, 1, device=device)
        if 0 <= center < L: m[center, 0] = 1.0
        return m
    idx = torch.arange(L, device=device).unsqueeze(-1)
    dist = (idx - int(center)).abs().float()
    m = (1.0 - dist / float(radius)).clamp(min=0.0)
    return m

def _ensure_lc(x: torch.Tensor) -> torch.Tensor:
    if x.ndim == 1: return x.unsqueeze(-1)
    if x.ndim != 2: raise ValueError(f"expect [L,C], got {tuple(x.shape)}")
    L, C = x.shape
    return x if L >= C else x.transpose(0,1).contiguous()

def _concat_last(*xs: torch.Tensor) -> torch.Tensor:
    return torch.cat([_ensure_lc(x) for x in xs], dim=-1)

def _safe_get(d: Dict[str, Any], keys: List[str], default=None):
    for k in keys:
        if k in d: return d[k]
        for kk in d.keys():
            if kk.lower() == k.lower(): return d[kk]
    return default

# -----------------------------
# 主数据集
# -----------------------------
class PTDataset(Dataset):
    """
    读取 *.pt，构造 11 通道输入：
      ctx: x_ref(4) + x_alt(4) 或仅 x_ref(4)
      d1:  SNV 处二值脉冲
      dsoft: 三角扩散（可关）
      center: 中心脉冲
    返回：
      tensors: {"X_in":[C,L], "z":[], "tss_dist":[], "strand":[], "snv_idx":[]}
      meta:    {"chrom": str}
    """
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

        self.include_alt = INCLUDE_ALT if include_alt_in_context is None else include_alt_in_context
        self.use_soft_diff = USE_SOFT_DIFF if use_soft_diff is None else use_soft_diff
        self.soft_radius = SOFT_RADIUS if soft_radius is None else soft_radius

        files = sorted([p for p in self.dir_path.glob("*.pt")])
        if chrom_filter:
            keep = []
            for p in files:
                name = p.stem
                if any(name.endswith(c) or name == c for c in chrom_filter):
                    keep.append(p)
            files = keep or files
        if len(files) == 0:
            raise FileNotFoundError(f"No .pt under {self.dir_path}")

        self.samples: List[Dict[str, Any]] = []
        for pt in files:
            payload = torch.load(pt, map_location="cpu")
            X_ref = _safe_get(payload, ["x_ref","X_ref"])
            X_alt = _safe_get(payload, ["x_alt","X_alt"])
            Z     = _safe_get(payload, ["z","y","target"])
            TSS   = _safe_get(payload, ["tss_dist","tss","tss_distance"])
            STR   = _safe_get(payload, ["strand","strand_id"])
            SNV   = _safe_get(payload, ["snv_idx","snv_index"])

            if X_ref is None or X_alt is None or Z is None:
                raise KeyError(f"{pt} missing keys")

            X_ref = torch.as_tensor(X_ref, dtype=torch.float32)
            X_alt = torch.as_tensor(X_alt, dtype=torch.float32)
            if X_ref.ndim == 2: X_ref = X_ref.unsqueeze(0)
            if X_alt.ndim == 2: X_alt = X_alt.unsqueeze(0)
            N, L, C = X_ref.shape
            if L != SEQ_LEN:
                print(f"[warn] sample length {L} != CFG.DATA.SEQ_LEN {SEQ_LEN}")

            z = torch.as_tensor(Z, dtype=torch.float32).view(-1)
            if z.shape[0] != N: raise ValueError("z length mismatch")

            if TSS is None: tss = torch.zeros(N, dtype=torch.long)
            else:
                tss = torch.as_tensor(TSS).view(-1).long()
                if tss.numel() == 1: tss = tss.repeat(N)
                if tss.shape[0] != N: raise ValueError("tss length mismatch")

            if STR is None: strand = torch.zeros(N, dtype=torch.long)
            else:
                if isinstance(STR, (list, tuple, np.ndarray, torch.Tensor)):
                    strand = torch.as_tensor([_strand_to_id(s) for s in STR]).view(-1).long()
                else:
                    strand = torch.as_tensor([_strand_to_id(STR)]*N).long()
                if strand.shape[0] != N: raise ValueError("strand length mismatch")

            if SNV is None:
                snv_idx = torch.where(
                    strand == 0,
                    torch.as_tensor(CFG.DATA.SNV_IDX_POS).repeat(N),
                    torch.as_tensor(CFG.DATA.SNV_IDX_NEG).repeat(N)
                ).long()
            else:
                snv_idx = torch.as_tensor(SNV).view(-1).long()
                if snv_idx.numel() == 1: snv_idx = snv_idx.repeat(N)
                if snv_idx.shape[0] != N: raise ValueError("snv_idx length mismatch")

            chrom = pt.stem
            for i in range(N):
                self.samples.append({
                    "x_ref": X_ref[i], "x_alt": X_alt[i],
                    "z": z[i], "tss_dist": tss[i],
                    "strand": strand[i], "snv_idx": snv_idx[i],
                    "chrom": chrom,
                })

        print(f"[PTDataset] {len(self.samples)} samples from {self.dir_path} (files={len(files)})")

    def __len__(self) -> int:
        return len(self.samples)

    def _build_input(self, x_ref: torch.Tensor, x_alt: torch.Tensor, snv_idx: int) -> torch.Tensor:
        L = x_ref.shape[0]; dev = x_ref.device
        ctx = _concat_last(x_ref, x_alt) if self.include_alt else _ensure_lc(x_ref)  # [L,8] or [L,4]

        # d1 只在 snv 处为 1
        d1 = torch.zeros(L, 1, device=dev)
        if 0 <= int(snv_idx) < L: d1[int(snv_idx), 0] = 1.0

        # dsoft
        if self.use_soft_diff:
            m = triangular_mask(L, int(snv_idx), SOFT_RADIUS, device=dev)  # [L,1]
            dsoft = m * 1.0
        else:
            dsoft = torch.zeros_like(d1)

        # center
        center = torch.zeros(L, 1, device=dev)
        if 0 <= int(snv_idx) < L: center[int(snv_idx), 0] = 1.0

        X = _concat_last(ctx, d1, dsoft, center)  # [L,11]
        return X.transpose(0,1).contiguous()      # [C,L]

    def __getitem__(self, idx: int) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
        s = self.samples[idx]
        x_ref = _ensure_lc(s["x_ref"]); x_alt = _ensure_lc(s["x_alt"])
        z = _to_tensor(s["z"]).view(1)
        tss = torch.as_tensor(int(s["tss_dist"])).view(1).long()
        strand = torch.as_tensor(int(_strand_to_id(s["strand"]))).view(1).long()
        snv = torch.as_tensor(int(s["snv_idx"])).view(1).long()

        X_in = self._build_input(x_ref, x_alt, int(snv.item()))
        tensors = {
            "X_in": X_in, "z": z.squeeze(0),
            "tss_dist": tss.squeeze(0),
            "strand": strand.squeeze(0),
            "snv_idx": snv.squeeze(0),
        }
        meta = {"chrom": s["chrom"]}
        return tensors, meta
