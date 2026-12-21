# -*- coding: utf-8 -*-
from __future__ import annotations
from typing import List, Tuple, Dict, Any, Optional
import os
import numpy as np
import torch
from torch.utils.data import DataLoader

from plan.Snv_CNN.conf.config import CFG
from plan.Snv_CNN.data.dataset import PTDataset

def custom_collate_fn(
    batch_list: List[Tuple[Dict[str, torch.Tensor], Dict[str, Any]]]
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    if not batch_list: return {}, {}
    t_list = [t for (t,_) in batch_list]
    m_list = [m for (_,m) in batch_list]
    tkeys = ["X_in","z","tss_dist","strand","snv_idx"]
    tensors: Dict[str, torch.Tensor] = {}
    for k in tkeys:
        tensors[k] = torch.stack([ti[k] for ti in t_list], dim=0)
    meta: Dict[str, Any] = {"chrom": np.array([mi.get("chrom") for mi in m_list], dtype=object)}
    return tensors, meta

def _num_workers_default() -> int:
    try:
        n = os.cpu_count() or 4
        return max(1, int(n * 0.8))
    except Exception:
        return 4

def build_dataloaders(cfg=CFG):
    train_ds = PTDataset(
        dir_path=cfg.PATHS.TRAIN_DIR,
        chrom_filter=None,
        include_alt_in_context=cfg.MODEL.INCLUDE_ALT_IN_CONTEXT,
        use_soft_diff=cfg.MODEL.USE_SOFT_DIFF,
        soft_radius=cfg.MODEL.SOFT_RADIUS,
    )
    val_ds = PTDataset(
        dir_path=cfg.PATHS.TEST_DIR,
        chrom_filter=cfg.DATA.VAL_CHROMS,
        include_alt_in_context=cfg.MODEL.INCLUDE_ALT_IN_CONTEXT,
        use_soft_diff=cfg.MODEL.USE_SOFT_DIFF,
        soft_radius=cfg.MODEL.SOFT_RADIUS,
    )
    test_ds = PTDataset(
        dir_path=cfg.PATHS.TEST_DIR,
        chrom_filter=cfg.DATA.TEST_CHROMS,
        include_alt_in_context=cfg.MODEL.INCLUDE_ALT_IN_CONTEXT,
        use_soft_diff=cfg.MODEL.USE_SOFT_DIFF,
        soft_radius=cfg.MODEL.SOFT_RADIUS,
    )

    nworkers = cfg.DATA.NUM_WORKERS if cfg.DATA.NUM_WORKERS is not None else _num_workers_default()
    pin = bool(cfg.DATA.PIN_MEMORY)
    pers = bool(cfg.DATA.PERSISTENT_WORKERS) and (nworkers > 0)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.DATA.BATCH_SIZE_TRAIN,
        shuffle=cfg.DATA.SHUFFLE_TRAIN,
        num_workers=nworkers,
        pin_memory=pin,
        persistent_workers=pers,
        drop_last=cfg.DATA.DROP_LAST_TRAIN,
        collate_fn=custom_collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.DATA.BATCH_SIZE_VAL,
        shuffle=False,
        num_workers=nworkers,
        pin_memory=pin,
        persistent_workers=pers,
        drop_last=False,
        collate_fn=custom_collate_fn,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg.DATA.BATCH_SIZE_TEST,
        shuffle=False,
        num_workers=nworkers,
        pin_memory=pin,
        persistent_workers=pers,
        drop_last=False,
        collate_fn=custom_collate_fn,
    )
    return train_loader, val_loader, test_loader
