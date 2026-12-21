#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
SNV-CNN (R5) DataModule
- 兼容新的 PTDataset：(tensors, meta) 二元组输出
- 验证集: test/chr21；测试集: test/chr20 + test/chr22
- 自动 pin_memory 回退；保持 persistent_workers 逻辑
"""

from __future__ import annotations
from typing import List, Tuple, Dict, Any, Optional
import numpy as np
import torch
from torch.utils.data import DataLoader
import pytorch_lightning as pl

# 配置与数据集
from plan.SnvBased_CNN.conf.config import CFG
from plan.SnvBased_CNN.data.dataset import PTDataset


# ---------------- Collate ----------------
def custom_collate_fn(
    batch_list: List[Tuple[Dict[str, torch.Tensor], Dict[str, Any]]]
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """
    适配 PTDataset: 每个元素是 (tensors, meta)
      tensors: {"X_in":[C,L], "z":[], "tss_dist":[], "strand":[], "snv_idx":[]}
      meta:    {"chrom": str}
    目标：将张量按 batch 维堆叠；meta 保留为 numpy/object 数组或列表
    """
    if not batch_list:
        return {}, {}

    # 解包
    t_list = [t for (t, _) in batch_list]
    m_list = [m for (_, m) in batch_list]

    # 统一张量键
    tkeys = ["X_in", "z", "tss_dist", "strand", "snv_idx"]

    tensors: Dict[str, torch.Tensor] = {}
    for k in tkeys:
        try:
            stacked = torch.stack([ti[k] for ti in t_list], dim=0)
        except Exception as e:
            shapes = [tuple(ti[k].shape) for ti in t_list]
            raise RuntimeError(f"[collate] 堆叠键 '{k}' 失败，shape={shapes}") from e
        tensors[k] = stacked

    # 元数据（当前仅 chrom）
    meta: Dict[str, Any] = {
        "chrom": np.array([mi.get("chrom") for mi in m_list], dtype=object)
    }
    return tensors, meta


# ---------------- DataModule ----------------
class PTDataModule(pl.LightningDataModule):
    """
    - 训练: 使用 train/ 目录全部 .pt
    - 验证: test/ 中的 CFG.DATA.VAL_CHROMS （默认 ["chr21"]）
    - 测试: test/ 中的 CFG.DATA.TEST_CHROMS（默认 ["chr20","chr22"]）
    """
    def __init__(self, cfg=CFG):
        super().__init__()
        self.cfg = cfg

        # DataLoader 基本参数
        self.batch_size_train = cfg.DATA.BATCH_SIZE_TRAIN
        self.batch_size_val   = cfg.DATA.BATCH_SIZE_VAL
        self.batch_size_test  = cfg.DATA.BATCH_SIZE_TEST
        self.num_workers      = int(cfg.DATA.NUM_WORKERS)
        self.pin_memory       = bool(getattr(cfg.DATA, "PIN_MEMORY", torch.cuda.is_available()))

        # datasets
        self.train_ds: Optional[PTDataset] = None
        self.val_ds: Optional[PTDataset]   = None
        self.test_ds: Optional[PTDataset]  = None

    def setup(self, stage: Optional[str] = None):
        # 训练/验证
        if stage in (None, "fit"):
            print(f"[DataModule] setup(fit): 加载训练集 —— {self.cfg.PATHS.TRAIN_DIR}")
            self.train_ds = PTDataset(
                dir_path=self.cfg.PATHS.TRAIN_DIR,
                chrom_filter=None,  # train/ 全部文件
                include_alt_in_context=self.cfg.MODEL.INCLUDE_ALT_IN_CONTEXT,
                use_soft_diff=self.cfg.MODEL.USE_SOFT_DIFF,
                soft_radius=self.cfg.MODEL.SOFT_RADIUS,
            )
            print(f"[DataModule] setup(fit): 加载验证集 —— {self.cfg.PATHS.TEST_DIR} | {self.cfg.DATA.VAL_CHROMS}")
            self.val_ds = PTDataset(
                dir_path=self.cfg.PATHS.TEST_DIR,
                chrom_filter=self.cfg.DATA.VAL_CHROMS,  # e.g. ["chr21"]
                include_alt_in_context=self.cfg.MODEL.INCLUDE_ALT_IN_CONTEXT,
                use_soft_diff=self.cfg.MODEL.USE_SOFT_DIFF,
                soft_radius=self.cfg.MODEL.SOFT_RADIUS,
            )
            print(f"[DataModule] 样本数: train={len(self.train_ds)}, val={len(self.val_ds)}")

        # 测试
        if stage in (None, "test", "validate"):
            print(f"[DataModule] setup(test): 加载测试集 —— {self.cfg.PATHS.TEST_DIR} | {self.cfg.DATA.TEST_CHROMS}")
            self.test_ds = PTDataset(
                dir_path=self.cfg.PATHS.TEST_DIR,
                chrom_filter=self.cfg.DATA.TEST_CHROMS,  # e.g. ["chr20","chr22"]
                include_alt_in_context=self.cfg.MODEL.INCLUDE_ALT_IN_CONTEXT,
                use_soft_diff=self.cfg.MODEL.USE_SOFT_DIFF,
                soft_radius=self.cfg.MODEL.SOFT_RADIUS,
            )
            print(f"[DataModule] 样本数: test={len(self.test_ds)}")

    # ---- loaders
    def train_dataloader(self) -> DataLoader:
        assert self.train_ds is not None
        return DataLoader(
            self.train_ds,
            batch_size=self.batch_size_train,
            shuffle=self.cfg.DATA.SHUFFLE_TRAIN,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=True if self.num_workers > 0 else False,
            drop_last=self.cfg.DATA.DROP_LAST_TRAIN,
            collate_fn=custom_collate_fn,
        )

    def val_dataloader(self) -> DataLoader:
        assert self.val_ds is not None
        return DataLoader(
            self.val_ds,
            batch_size=self.batch_size_val,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=True if self.num_workers > 0 else False,
            drop_last=False,
            collate_fn=custom_collate_fn,
        )

    def test_dataloader(self) -> DataLoader:
        assert self.test_ds is not None
        return DataLoader(
            self.test_ds,
            batch_size=self.batch_size_test,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=True if self.num_workers > 0 else False,
            drop_last=False,
            collate_fn=custom_collate_fn,
        )


# ---------------- 独立运行自检 ----------------
if __name__ == "__main__":
    print("--- Sanity check: PTDataModule (SNV-CNN R5) ---")
    dm = PTDataModule(CFG)
    dm.setup("fit")
    print(f"train={len(dm.train_ds)}, val={len(dm.val_ds)}")
    batch = next(iter(dm.train_dataloader()))
    tensors, meta = batch
    print("X_in:", tensors["X_in"].shape, tensors["X_in"].dtype)
    print("z:", tensors["z"].shape, tensors["z"].dtype)
    print("tss_dist:", tensors["tss_dist"].shape, tensors["tss_dist"].dtype)
    print("strand:", tensors["strand"].shape, tensors["strand"].dtype)
    print("snv_idx:", tensors["snv_idx"].shape, tensors["snv_idx"].dtype)
    print("chrom[0..3]:", meta["chrom"][:4])
    print("OK.")
