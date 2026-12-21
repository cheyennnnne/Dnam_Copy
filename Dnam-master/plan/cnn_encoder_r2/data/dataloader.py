#!/usr/bin/env python
# -*- coding: utf-8-sig -*-

"""
Nov2_CNN-Enc 数据加载模块 (DataModule, R2 修正版)
修复：
- PIN_MEMORY: 若 config 未提供，则根据是否可用 GPU 自动设置
- 常量名对齐：使用 TRAIN_CHROMS 与 TEST_CHROMOSOMES（与 conf/config.py 一致）
- 自定义 collate_fn：将张量键堆叠、元数据键保留为列表
"""

from typing import List, Dict, Any, Tuple
import os

import torch
from torch.utils.data import DataLoader
import pytorch_lightning as pl

# ---- 导入配置与 Dataset ----
from plan.cnn_encoder_r2.conf.config import (
    BATCH_SIZE, NUM_WORKERS,
    TRAIN_DIR, TEST_DIR,
    TRAIN_CHROMS,             # 注意：config 中是 TRAIN_CHROMS
    TEST_CHROMOSOMES,         # 注意：config 中是 TEST_CHROMOSOMES
)
from plan.cnn_encoder_r2.data.dataset import PTDataset

# ---- PIN_MEMORY：若 config 未提供，则回退到自动判断 ----
try:
    from plan.cnn_encoder_r2.conf.config import PIN_MEMORY  # 可选
except Exception:
    PIN_MEMORY = torch.cuda.is_available()

# ---------------- Collate ----------------
def custom_collate_fn(batch_list: List[Dict[str, Any]]) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """
    自定义 Collate：
      - 张量字段：统一转 Tensor 并指定 dtype，按批次 stack
      - 元数据字段：保持 Python 列表
    """
    if not batch_list:
        return {}, {}

    tensor_keys = ['x_ref', 'x_alt', 'z', 'tss_dist', 'snv_idx']
    dtype_map = {
        'x_ref': torch.float32,
        'x_alt': torch.float32,
        'z': torch.float32,        # 标量回归
        'tss_dist': torch.int64,
        'snv_idx': torch.int64,
    }
    meta_keys = ['chrom', 'strand']

    tensor_batch: Dict[str, torch.Tensor] = {}
    metadata_batch: Dict[str, List[Any]] = {k: [] for k in meta_keys}

    # 张量字段
    for key in tensor_keys:
        vals = []
        for i, item in enumerate(batch_list):
            if key not in item:
                raise KeyError(f"collate 失败：样本 {i} 缺少键 '{key}'")
            v = item[key]
            if not isinstance(v, torch.Tensor):
                try:
                    v = torch.as_tensor(v, dtype=dtype_map[key])
                except Exception as e:
                    raise TypeError(f"collate 失败：键 '{key}' 的元素无法转为 Tensor，类型={type(item[key])}") from e
            else:
                if v.dtype != dtype_map[key]:
                    v = v.to(dtype_map[key])
            vals.append(v)
        try:
            tensor_batch[key] = torch.stack(vals, dim=0)
        except Exception as e:
            shapes = [tuple(v.shape) for v in vals]
            raise RuntimeError(f"collate 失败：键 '{key}' 的样本形状不一致，形状列表={shapes}") from e

    # 元数据字段
    for item in batch_list:
        for k in meta_keys:
            metadata_batch[k].append(item.get(k))

    return tensor_batch, metadata_batch


# ---------------- DataModule ----------------
class PTDataModule(pl.LightningDataModule):
    def __init__(self,
                 batch_size: int = BATCH_SIZE,
                 num_workers: int = NUM_WORKERS):
        super().__init__()
        self.batch_size = batch_size
        self.num_workers = int(num_workers)
        self.pin_memory = bool(PIN_MEMORY)

        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None

    def setup(self, stage: str | None = None):
        # 训练+验证
        if stage in ("fit", None):
            print(f"[DataModule] setup(fit): 正在加载训练集 (dir: {TRAIN_DIR}) ...")
            train_files = [f"{ch}.pt" for ch in TRAIN_CHROMS]          # ← 对齐常量名
            self.train_dataset = PTDataset(train_files, TRAIN_DIR)

            print(f"[DataModule] setup(fit): 正在加载验证集 (dir: {TEST_DIR}) ...")
            print(f"[DataModule] 注意: 验证集使用 {TEST_CHROMOSOMES} (与测试集相同)")
            val_files = [f"{ch}.pt" for ch in TEST_CHROMOSOMES]        # ← 对齐常量名
            self.val_dataset = PTDataset(val_files, TEST_DIR)
            print("[DataModule] setup(fit) 完成。")

        # 测试
        if stage == "test":
            print(f"[DataModule] setup(test): 正在加载测试集 (dir: {TEST_DIR}) ...")
            test_files = [f"{ch}.pt" for ch in TEST_CHROMOSOMES]
            self.test_dataset = PTDataset(test_files, TEST_DIR)
            print("[DataModule] setup(test) 完成。")

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            collate_fn=custom_collate_fn,
            persistent_workers=True if (self.num_workers > 0) else False,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            collate_fn=custom_collate_fn,
            persistent_workers=True if (self.num_workers > 0) else False,
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            collate_fn=custom_collate_fn,
            persistent_workers=True if (self.num_workers > 0) else False,
        )


# ---------------- 独立运行自检 ----------------
if __name__ == '__main__':
    print(f"--- 正在测试 PTDataModule (R2) ---")
    # 直接按 config 的路径跑
    dm = PTDataModule(batch_size=4, num_workers=0)
    dm.setup("fit")

    print(f"  训练集样本数: {len(dm.train_dataset) if dm.train_dataset else 0}")
    print(f"  验证集样本数: {len(dm.val_dataset) if dm.val_dataset else 0}")

    try:
        train_loader = dm.train_dataloader()
        tensor_batch, metadata_batch = next(iter(train_loader))
        print("\n--- Collate 成功 ---")
        for k, v in tensor_batch.items():
            print(f"  {k}: {tuple(v.shape)}, {v.dtype}")
        print("  chrom[0..3]:", metadata_batch["chrom"][:4])
        print("  strand[0..3]:", metadata_batch["strand"][:4])
        print("\n--- DataModule 测试通过 ---")
    except Exception as e:
        print("\n--- DataModule 测试失败 ---")
        print(e)
        import traceback; traceback.print_exc()
