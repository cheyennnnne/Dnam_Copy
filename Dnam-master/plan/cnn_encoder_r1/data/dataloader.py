#!/usr/bin/env python
# -*- coding: utf-8-sig -*-

"""
Nov2_CNN-Enc 数据加载模块 (DataModule)
(修改版：
 1. (关键修复 P1) 修复 setup() 中的 PTDataset 调用，
    将 [TRAIN_DIR] 修正为 TRAIN_DIR (str)。
 2. 添加自定义 collate_fn。
 3. 修复 __main__ 独立运行时的路径覆盖问题。
 4. 修复 import 逻辑。
)
"""

import pytorch_lightning as pl
from torch.utils.data import DataLoader
import torch
from typing import List, Dict, Any, Tuple
import os
import sys

# --- (导入逻辑) ---
try:
    from plan.cnn_encoder_r1.conf.config import *
    from plan.cnn_encoder_r1.data.dataset import PTDataset
except ImportError:
    print("警告: 无法从 'plan.cnn_encoder.conf.config' 导入。")
    print("将尝试从相对路径导入 (如果作为脚本独立运行)。")

    DATA_FILE_PATH = os.path.abspath(__file__)
    DATA_DIR_PATH = os.path.dirname(DATA_FILE_PATH)
    PROJECT_ROOT = os.path.dirname(DATA_DIR_PATH)
    REPO_ROOT_PATH = os.path.dirname(os.path.dirname(PROJECT_ROOT))

    if REPO_ROOT_PATH not in sys.path:
        sys.path.insert(0, REPO_ROOT_PATH)
        print(f"[Debug] 已将 {REPO_ROOT_PATH} 添加到 sys.path")

    try:
        from plan.cnn_encoder_r1.conf.config import *
        from plan.cnn_encoder_r1.data.dataset import PTDataset
    except ImportError as e_inner:
        if PROJECT_ROOT not in sys.path:
            sys.path.insert(0, PROJECT_ROOT)
            print(f"[Debug] 已将 {PROJECT_ROOT} 添加到 sys.path")
        try:
            from conf.config import *
            from data.dataset import PTDataset
        except ImportError as e_final:
            print(f"错误: 最终无法导入配置。")
            raise e_final


# --- (导入结束) ---


def custom_collate_fn(batch_list: List[Dict[str, Any]]) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """
    自定义 Collate：
      - 张量字段：统一转为 Tensor 并指定 dtype，然后按批次 stack
      - 元数据字段：保持 Python 列表
      - 若同名键缺失或形状不一致，给出明确报错
    """
    if not batch_list:
        return {}, {}

    # 约定的“张量字段”及 dtype
    tensor_keys = ['x_ref', 'x_alt', 'z', 'tss_dist', 'snv_idx']
    dtype_map = {
        'x_ref': torch.float32,
        'x_alt': torch.float32,
        'z': torch.float32,        # 标量回归/分数
        'tss_dist': torch.int64,   # 整数距离
        'snv_idx': torch.int64,    # 索引/ID
    }

    meta_keys = ['chrom', 'strand']
    tensor_batch: Dict[str, torch.Tensor] = {}
    metadata_batch: Dict[str, List[Any]] = {k: [] for k in meta_keys}

    # 逐键处理张量字段
    for key in tensor_keys:
        vals = []
        for i, item in enumerate(batch_list):
            if key not in item:
                raise KeyError(f"collate 失败：样本 {i} 缺少键 '{key}'")
            v = item[key]
            # 统一为 Tensor
            if not isinstance(v, torch.Tensor):
                try:
                    v = torch.as_tensor(v, dtype=dtype_map[key])
                except Exception as e:
                    raise TypeError(f"collate 失败：键 '{key}' 的元素无法转为 Tensor，类型={type(item[key])}") from e
            else:
                # 调整到预期 dtype
                if v.dtype != dtype_map[key]:
                    v = v.to(dtype_map[key])
            vals.append(v)

        # 形状一致性检查并堆叠
        shapes = [tuple(v.shape) for v in vals]
        try:
            tensor_batch[key] = torch.stack(vals, dim=0)
        except Exception as e:
            raise RuntimeError(f"collate 失败：键 '{key}' 的样本形状不一致，形状列表={shapes}") from e

    # 元数据字段原样汇总为列表
    for item in batch_list:
        for k in meta_keys:
            metadata_batch[k].append(item.get(k))

    return tensor_batch, metadata_batch



class PTDataModule(pl.LightningDataModule):
    """
    PyTorch Lightning DataModule
    """

    def __init__(self,
                 batch_size: int = BATCH_SIZE,
                 num_workers: int = NUM_WORKERS):
        super().__init__()
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = PIN_MEMORY

        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None

    def setup(self, stage: str):
        # --- (关键修复 P1) ---
        # PTDataset 的第一个参数必须是 str (目录), 第二个参数是 list (文件名)
        # 移除 [TRAIN_DIR] 和 [TEST_DIR] 中的方括号

        # setup() 内
        if stage == "fit" or stage is None:
            print(f"[DataModule] setup(fit): 正在加载训练集 (dir: {TRAIN_DIR})...")
            train_files = [f"{ch}.pt" for ch in TRAIN_CHROMOSOMES]
            # 原：PTDataset(TRAIN_DIR, train_files)
            self.train_dataset = PTDataset(train_files, TRAIN_DIR)

            print(f"[DataModule] setup(fit): 正在加载验证集 (dir: {TEST_DIR})...")
            print(f"[DataModule] 注意: 验证集使用 {TEST_CHROMOSOMES} (与测试集相同)")
            val_files = [f"{ch}.pt" for ch in TEST_CHROMOSOMES]
            # 原：PTDataset(TEST_DIR, val_files)
            self.val_dataset = PTDataset(val_files, TEST_DIR)
            print(f"[DataModule] setup() 完成。")

        if stage == "test":
            print(f"[DataModule] setup(test): 正在加载测试集 (dir: {TEST_DIR})...")
            test_files = [f"{ch}.pt" for ch in TEST_CHROMOSOMES]
            # 原：PTDataset(TEST_DIR, test_files)
            self.test_dataset = PTDataset(test_files, TEST_DIR)
            print(f"[DataModule] setup() 完成。")

        # --- (修复结束) ---

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            collate_fn=custom_collate_fn,
            persistent_workers=True if self.num_workers > 0 else False
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            collate_fn=custom_collate_fn,
            persistent_workers=True if self.num_workers > 0 else False
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            collate_fn=custom_collate_fn
        )


if __name__ == '__main__':
    """
    测试脚本
    """
    print(f"--- 正在测试 PTDataModule (带自定义 Collate) ---")

    # --- (路径重写: 这部分是正确的) ---
    _DATA_FILE_PATH = os.path.abspath(__file__)
    _PROJECT_DATA_DIR = os.path.dirname(_DATA_FILE_PATH)
    _PROJECT_ROOT = os.path.dirname(_PROJECT_DATA_DIR)
    _PLAN_ROOT = os.path.dirname(_PROJECT_ROOT)
    _REPO_ROOT_PATH = os.path.dirname(_PLAN_ROOT)

    globals()['TRAIN_DIR'] = os.path.join(_REPO_ROOT_PATH, "dataset", "pytorch", "train")
    globals()['TEST_DIR'] = os.path.join(_REPO_ROOT_PATH, "dataset", "pytorch", "test")

    print(f"  [Debug] 独立运行: 已重写 TRAIN_DIR 为: {TRAIN_DIR}")
    print(f"  [Debug] 独立运行: 已重写 TEST_DIR 为: {TEST_DIR}")
    # --- (路径重写结束) ---

    dm = PTDataModule(batch_size=4, num_workers=0)
    dm.setup("fit")

    print(f"\n  训练集样本数: {len(dm.train_dataset)}")
    print(f"  验证集样本数: {len(dm.val_dataset)}")

    try:
        if len(dm.train_dataset) == 0:
            raise ValueError("数据集为空, 无法创建 DataLoader。请检查 DATA_DIR 路径。")

        train_loader = dm.train_dataloader()
        tensor_batch, metadata_batch = next(iter(train_loader))

        print(f"\n--- Collate 成功 ---")
        print(f"  返回类型: {type(tensor_batch)}, {type(metadata_batch)}")

        print("\n  Tensor Batch (Tensors):")
        for key, val in tensor_batch.items():
            print(f"    {key}: {val.shape}, {val.dtype}")

        print("\n  Metadata Batch (Python Lists):")
        for key, val in metadata_batch.items():
            print(f"    {key}: (len {len(val)}), {val}")

        assert 'x_ref' in tensor_batch, "x_ref 不在 tensor_batch 中"
        assert 'chrom' in metadata_batch, "chrom 不在 metadata_batch 中"
        assert len(metadata_batch['chrom']) == 4, "metadata_batch 大小不正确"

        print("\n--- DataModule 测试通过 ---")

    except Exception as e:
        print(f"\n--- DataModule 测试失败 ---")
        print(e)
        import traceback

        traceback.print_exc()

