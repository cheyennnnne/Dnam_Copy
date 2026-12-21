# /data/cy/2510/Dnam/plan/SnvBased_CNN/dataset.py
# -*- coding: utf-8 -*-

from __future__ import annotations
import os
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np

try:
    import pytorch_lightning as pl
except Exception:
    pl = None  # 允许纯 torch 环境下只用 Dataset

from plan.SnvBased_CNN.conf.config import CFG


# -----------------------------
# 工具函数
# -----------------------------

def _to_tensor(x, dtype=torch.float32) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.to(dtype=dtype)
    return torch.tensor(x, dtype=dtype)

def _safe_get(d: Dict[str, Any], keys: List[str], default=None):
    for k in keys:
        if k in d:
            return d[k]
        # 容忍大小写/下划线差异
        for kk in d.keys():
            if kk.lower() == k.lower():
                return d[kk]
    return default

def _strand_to_id(x) -> int:
    """将链方向映射到 {0:'+', 1:'-'}。"""
    if isinstance(x, (bytes, bytearray)):
        x = x.decode("utf-8")
    if isinstance(x, str):
        x = x.strip()
        if x in ["+", "plus", "pos", "positive", "forward"]:
            return 0
        if x in ["-", "minus", "neg", "negative", "reverse"]:
            return 1
    if isinstance(x, (int, np.integer)):
        return int(x) if x in (0, 1) else 0
    return 0

def triangular_mask(L: int, center: int, radius: int, device=None) -> torch.Tensor:
    """以 center 为峰值、半径 radius 的 1D 三角核，形状 [L,1]。"""
    if radius <= 0:
        m = torch.zeros(L, 1, device=device)
        if 0 <= center < L:
            m[center, 0] = 1.0
        return m
    idx = torch.arange(L, device=device).unsqueeze(-1)  # [L,1]
    dist = (idx - int(center)).abs().float()
    m = (1.0 - dist / float(radius)).clamp(min=0.0)
    return m

def _ensure_lc_shape(x: torch.Tensor) -> torch.Tensor:
    """确保 x 的形状为 [L, C]。若是 [C, L] 或 [L]，则调换/补维。"""
    if x.ndim == 1:
        return x.unsqueeze(-1)  # [L] -> [L,1]
    if x.ndim != 2:
        raise ValueError(f"Expect rank 2 tensor [L,C], got shape={tuple(x.shape)}")
    L, C = x.shape
    if L < C:  # 可能是 [C,L] 排列
        return x.transpose(0, 1).contiguous()
    return x

def _concat_channels(*xs: torch.Tensor) -> torch.Tensor:
    """沿最后维度拼接通道：输入均为 [L,C]，输出 [L, sumC]。"""
    xs_std = [ _ensure_lc_shape(x) for x in xs ]
    return torch.cat(xs_std, dim=-1)


# -----------------------------
# 主数据集
# -----------------------------

class PTDataset(Dataset):
    """
    读取多个 .pt 文件（train/ 或 test/），将其中的样本拼接为一个数据集。
    每个样本构造 11 通道输入：
      - 上下文 8 通道: [x_ref(4), x_alt(4)]
      - 二值脉冲 d1 1 通道: 在 SNV 处为 1、其余为 0
      - 软扩散 Δ_soft 1 通道: d1 * triangle(radius=SOFT_RADIUS)
      - 中心脉冲 center 1 通道: SNV 位置为 1、其余为 0
    最终返回:
      - tensors: dict，仅含张量，用于前向 (Lightning compile 友好)
      - meta: dict，含字符串/辅助信息（如染色体名），仅用于日志/分桶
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

        self.include_alt = CFG.MODEL.INCLUDE_ALT_IN_CONTEXT if include_alt_in_context is None else include_alt_in_context
        self.use_soft_diff = CFG.MODEL.USE_SOFT_DIFF if use_soft_diff is None else use_soft_diff
        self.soft_radius = CFG.MODEL.SOFT_RADIUS if soft_radius is None else soft_radius

        # 收集 .pt 文件
        files = sorted([p for p in self.dir_path.glob("*.pt")])
        if not files:
            raise FileNotFoundError(f"No .pt files under {self.dir_path}")

        # 可选：按染色体过滤
        if chrom_filter:
            keep = []
            for p in files:
                name = p.stem  # e.g., 'chr20'
                if any(name.endswith(c) or name == c for c in chrom_filter):
                    keep.append(p)
            files = keep or files
        self.files: List[Path] = files

        # 读入全部数据到内存（便于快速迭代）
        self.samples: List[Dict[str, Any]] = []
        for pt in self.files:
            payload = torch.load(pt, map_location="cpu")
            # 兼容不同键名
            X_ref = _safe_get(payload, ["x_ref", "X_ref"])
            X_alt = _safe_get(payload, ["x_alt", "X_alt"])
            Z     = _safe_get(payload, ["z", "y", "target"])
            TSS   = _safe_get(payload, ["tss_dist", "tss", "tss_distance"])
            STR   = _safe_get(payload, ["strand", "strand_id"])
            SNV   = _safe_get(payload, ["snv_idx", "snv_index"])

            if X_ref is None or X_alt is None or Z is None:
                raise KeyError(f"File {pt} missing required keys (x_ref/x_alt/z)")

            # 保证形状为 [N,L,4]
            X_ref = torch.as_tensor(X_ref, dtype=torch.float32)
            X_alt = torch.as_tensor(X_alt, dtype=torch.float32)
            if X_ref.ndim == 2: X_ref = X_ref.unsqueeze(0)  # [L,4] -> [1,L,4]
            if X_alt.ndim == 2: X_alt = X_alt.unsqueeze(0)
            assert X_ref.shape == X_alt.shape and X_ref.shape[-1] == 4, \
                f"x_ref/x_alt shape mismatch or last dim !=4: {X_ref.shape} vs {X_alt.shape}"

            N, L, C = X_ref.shape
            z = torch.as_tensor(Z, dtype=torch.float32).view(-1)       # [N]
            assert z.shape[0] == N, f"z length {z.shape[0]} != N {N}"

            if TSS is None:
                tss = torch.zeros(N, dtype=torch.long)
            else:
                tss = torch.as_tensor(TSS).view(-1).long()
                if tss.shape[0] != N:
                    # 允许常数 tss
                    if tss.numel() == 1:
                        tss = tss.repeat(N)
                    else:
                        raise ValueError(f"tss_dist length {tss.shape[0]} != N {N}")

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
                # 若未提供 snv_idx，按赛事约定固定：'+'=10240, '-'=10238（0-based）
                snv_idx = torch.where(
                    strand == 0,
                    torch.as_tensor(CFG.DATA.SNV_IDX_POS).repeat(N),
                    torch.as_tensor(CFG.DATA.SNV_IDX_NEG).repeat(N)
                ).long()
            else:
                snv_idx = torch.as_tensor(SNV).view(-1).long()
                if snv_idx.shape[0] != N:
                    if snv_idx.numel() == 1:
                        snv_idx = snv_idx.repeat(N)
                    else:
                        raise ValueError(f"snv_idx length {snv_idx.shape[0]} != N {N}")

            # 逐样本展开并记录来源染色体名
            chrom_name = pt.stem  # e.g., "chr20"
            for i in range(N):
                self.samples.append({
                    "x_ref": X_ref[i],          # [L,4]
                    "x_alt": X_alt[i],          # [L,4]
                    "z": z[i],                  # []
                    "tss_dist": tss[i],         # []
                    "strand": strand[i],        # []
                    "snv_idx": snv_idx[i],      # []
                    "chrom": chrom_name,
                })

        self.seq_len = CFG.DATA.SEQ_LEN
        if len(self.samples) == 0:
            raise RuntimeError("No samples loaded.")
        # 轻微校验
        any_L = self.samples[0]["x_ref"].shape[0]
        if any_L != self.seq_len:
            print(f"[PTDataset] Warning: sample length {any_L} != CFG.DATA.SEQ_LEN {self.seq_len}")

        print(f"[PTDataset] Loaded {len(self.samples)} samples from {self.dir_path} "
              f"(files={len(self.files)}). include_alt={self.include_alt}, soft_diff={self.use_soft_diff}")

    def __len__(self) -> int:
        return len(self.samples)

    def _build_input_channels(self, x_ref: torch.Tensor, x_alt: torch.Tensor, snv_idx: int) -> torch.Tensor:
        """
        构造 11 通道输入:
          - 上下文: ref(4) + alt(4) 或仅 ref(4)
          - d1: 二值脉冲（SNV 处为 1）
          - dsoft: 软扩散（可关）
          - center: 中心脉冲（SNV 处为 1）
        返回: X_in [C, L]
        """
        # x_ref/x_alt: [L,4]
        L = x_ref.shape[0]
        device = x_ref.device

        # 上下文
        if self.include_alt:
            ctx = _concat_channels(x_ref, x_alt)   # [L,8]
        else:
            ctx = _ensure_lc_shape(x_ref)          # [L,4]

        # 二值脉冲 d1
        diff = (x_alt - x_ref).abs()               # [L,4]
        d1 = 0.5 * diff.sum(dim=-1, keepdim=True)  # [L,1]  仅 SNV 处为 1
        # 强制只在 snv 处非零（避免数据里 alt/ref 其它位置有噪声差分）
        d1_zero = torch.zeros_like(d1)
        if 0 <= int(snv_idx) < L:
            d1_zero[int(snv_idx), 0] = 1.0
        d1 = d1_zero

        # 软扩散 dsoft
        if self.use_soft_diff:
            m = triangular_mask(L, int(snv_idx), self.soft_radius, device=device)  # [L,1]
            dsoft = m * d1
        else:
            dsoft = torch.zeros_like(d1)

        # 中心脉冲 center
        center = torch.zeros(L, 1, device=device)
        if 0 <= int(snv_idx) < L:
            center[int(snv_idx), 0] = 1.0

        X_lc = _concat_channels(ctx, d1, dsoft, center)  # [L, C]
        X_cl = X_lc.transpose(0, 1).contiguous()         # [C, L]  供 Conv1d 使用
        return X_cl

    def __getitem__(self, idx: int) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
        s = self.samples[idx]
        x_ref: torch.Tensor = _ensure_lc_shape(s["x_ref"])       # [L,4]
        x_alt: torch.Tensor = _ensure_lc_shape(s["x_alt"])       # [L,4]
        z: torch.Tensor      = _to_tensor(s["z"]).view(1)        # [1]
        tss_dist: torch.Tensor = torch.as_tensor(int(s["tss_dist"])).view(1).long()
        strand: torch.Tensor   = torch.as_tensor(int(_strand_to_id(s["strand"]))).view(1).long()
        snv_idx: torch.Tensor  = torch.as_tensor(int(s["snv_idx"])).view(1).long()

        X_in = self._build_input_channels(x_ref, x_alt, int(snv_idx.item()))  # [C,L]

        tensors = {
            "X_in": X_in,                 # [C, L]
            "z": z.squeeze(0),            # []
            "tss_dist": tss_dist.squeeze(0),  # []
            "strand": strand.squeeze(0),      # []
            "snv_idx": snv_idx.squeeze(0),    # []
        }
        meta = {
            "chrom": s["chrom"],
            # 如有需要可附带调试用的标量
        }
        return tensors, meta


# -----------------------------
# Lightning DataModule（可选）
# -----------------------------

class SNVCNNDataModule(pl.LightningDataModule if pl is not None else object):
    """
    标准化 train / val / test 三路数据加载。
    - 训练: 使用 train 目录全部 .pt
    - 验证: test 目录中的 VAL_CHROMS（默认 chr21）
    - 测试: test 目录中的 TEST_CHROMS（默认 chr20+chr22）
    """
    def __init__(self, cfg=CFG):
        if pl is None:
            raise ImportError("pytorch_lightning is required for SNVCNNDataModule")
        super().__init__()
        self.cfg = cfg
        self.train_ds: Optional[PTDataset] = None
        self.val_ds: Optional[PTDataset] = None
        self.test_ds: Optional[PTDataset] = None

    def setup(self, stage: Optional[str] = None):
        if stage in (None, "fit"):
            self.train_ds = PTDataset(
                dir_path=self.cfg.PATHS.TRAIN_DIR,
                chrom_filter=None,  # 训练集不筛选染色体
                include_alt_in_context=self.cfg.MODEL.INCLUDE_ALT_IN_CONTEXT,
                use_soft_diff=self.cfg.MODEL.USE_SOFT_DIFF,
                soft_radius=self.cfg.MODEL.SOFT_RADIUS,
            )
            self.val_ds = PTDataset(
                dir_path=self.cfg.PATHS.TEST_DIR,
                chrom_filter=self.cfg.DATA.VAL_CHROMS,  # e.g., ['chr21']
                include_alt_in_context=self.cfg.MODEL.INCLUDE_ALT_IN_CONTEXT,
                use_soft_diff=self.cfg.MODEL.USE_SOFT_DIFF,
                soft_radius=self.cfg.MODEL.SOFT_RADIUS,
            )
            print(f"[DataModule] setup(fit): train={len(self.train_ds)}, val={len(self.val_ds)}")

        if stage in (None, "test", "validate"):
            self.test_ds = PTDataset(
                dir_path=self.cfg.PATHS.TEST_DIR,
                chrom_filter=self.cfg.DATA.TEST_CHROMS,  # e.g., ['chr20','chr22']
                include_alt_in_context=self.cfg.MODEL.INCLUDE_ALT_IN_CONTEXT,
                use_soft_diff=self.cfg.MODEL.USE_SOFT_DIFF,
                soft_radius=self.cfg.MODEL.SOFT_RADIUS,
            )
            print(f"[DataModule] setup({stage or 'test'}): test={len(self.test_ds)}")

    @staticmethod
    def _collate_fn(batch: List[Tuple[Dict[str, torch.Tensor], Dict[str, Any]]]
                    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
        # tensors: stack；meta: 聚合
        X_in = torch.stack([b[0]["X_in"] for b in batch], dim=0)             # [B,C,L]
        z = torch.stack([b[0]["z"] for b in batch], dim=0)                   # [B]
        tss_dist = torch.stack([b[0]["tss_dist"] for b in batch], dim=0)     # [B]
        strand = torch.stack([b[0]["strand"] for b in batch], dim=0)         # [B]
        snv_idx = torch.stack([b[0]["snv_idx"] for b in batch], dim=0)       # [B]

        tensors = {
            "X_in": X_in,
            "z": z,
            "tss_dist": tss_dist,
            "strand": strand,
            "snv_idx": snv_idx,
        }
        meta = {
            "chrom": np.array([b[1]["chrom"] for b in batch], dtype=object)
        }
        return tensors, meta

    def train_dataloader(self) -> DataLoader:
        assert self.train_ds is not None
        return DataLoader(
            self.train_ds,
            batch_size=self.cfg.DATA.BATCH_SIZE_TRAIN,
            shuffle=self.cfg.DATA.SHUFFLE_TRAIN,
            num_workers=self.cfg.DATA.NUM_WORKERS,
            pin_memory=self.cfg.DATA.PIN_MEMORY,
            persistent_workers=self.cfg.DATA.PERSISTENT_WORKERS,
            drop_last=self.cfg.DATA.DROP_LAST_TRAIN,
            collate_fn=self._collate_fn,
        )

    def val_dataloader(self) -> DataLoader:
        assert self.val_ds is not None
        return DataLoader(
            self.val_ds,
            batch_size=self.cfg.DATA.BATCH_SIZE_VAL,
            shuffle=False,
            num_workers=self.cfg.DATA.NUM_WORKERS,
            pin_memory=self.cfg.DATA.PIN_MEMORY,
            persistent_workers=self.cfg.DATA.PERSISTENT_WORKERS,
            drop_last=False,
            collate_fn=self._collate_fn,
        )

    def test_dataloader(self) -> DataLoader:
        assert self.test_ds is not None
        return DataLoader(
            self.test_ds,
            batch_size=self.cfg.DATA.BATCH_SIZE_TEST,
            shuffle=False,
            num_workers=self.cfg.DATA.NUM_WORKERS,
            pin_memory=self.cfg.DATA.PIN_MEMORY,
            persistent_workers=self.cfg.DATA.PERSISTENT_WORKERS,
            drop_last=False,
            collate_fn=self._collate_fn,
        )


# -----------------------------
# 直接运行小自检（可选）
# -----------------------------

if __name__ == "__main__":
    # 简单连通性检查（需存在数据目录）
    ds = PTDataset(CFG.PATHS.TRAIN_DIR)
    print(f"One sample keys: {list(ds[0][0].keys())}, meta={ds[0][1].keys()}")
    tensors, meta = ds[0]
    print("X_in shape:", tensors["X_in"].shape, "z:", tensors["z"].shape)
