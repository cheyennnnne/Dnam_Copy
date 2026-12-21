#!/usr/bin/env python
# -*- coding: utf-8-sig -*-

"""
定义 PyTorch Dataset，用于加载 .pt 文件。
(R1 修改版)
改动:
- R1.1: 修正 import 路径，使其指向 'plan.cnn_encoder_r1.conf.config'
- 核心逻辑 (getitem) 无需修改，V1 已正确使用了常量。
"""

import torch
from torch.utils.data import Dataset
import os
import glob
from tqdm import tqdm
import numpy as np
import sys

# --- 路径修正 (关键) ---
# 解决 'conf' 模块导入问题
try:
    # DATA_DIR_PATH = /.../cnn_encoder_r1/data
    DATA_DIR_PATH = os.path.dirname(os.path.abspath(__file__))
    # PROJECT_ROOT_PATH = /.../cnn_encoder_r1
    PROJECT_ROOT_PATH = os.path.dirname(DATA_DIR_PATH)

    if PROJECT_ROOT_PATH not in sys.path:
        # print(f"[Debug-R1] 将 {PROJECT_ROOT_PATH} 添加到 sys.path")
        sys.path.insert(0, PROJECT_ROOT_PATH)
except Exception:
    print("警告: [dataset.py-R1] 自动修正 sys.path 失败。")

# 尝试从本地 conf 模块导入配置
try:
    # (R1.1 修改：更新为 R1 的 config 路径)
    from plan.cnn_encoder_r1.conf.config import (
        SNV_IDX_POSITIVE_STRAND,
        SNV_IDX_NEGATIVE_STRAND,
        SEQ_LENGTH,
        # (用于 __main__ 测试)
        TEST_DIR,
        TEST_CHROMOSOMES,
        TRAIN_DIR,
        TRAIN_CHROMOSOMES
    )

    # (用于 __main__ 测试)
    TEST_FILES_DEFAULT = [f + ".pt" for f in TEST_CHROMOSOMES]
    TRAIN_FILES_DEFAULT = [f + ".pt" for f in TRAIN_CHROMOSOMES]

except ImportError:
    print("错误: [dataset.py-R1] 无法导入 'plan.cnn_encoder_r1.conf.config'。")
    print(f"  当前 sys.path: {sys.path}")
    print(f"  请确保从项目根目录 (.../plan/cnn_encoder_r1) 运行此脚本。")
    sys.exit(1)


class PTDataset(Dataset):
    """
    加载一个或多个 .pt 文件的 Dataset。
    (R1 版逻辑不变)
    """

    def __init__(self, pt_files, data_dir=""):
        """
        初始化 Dataset。
        """
        super().__init__()

        if isinstance(pt_files, str):
            pt_files = [pt_files]

        self.pt_files = [os.path.join(data_dir, f) for f in pt_files if f.endswith('.pt')]

        if not self.pt_files:
            print(f"警告: [PTDataset] 在 {data_dir} 中没有找到匹配的 .pt 文件。")
            print(f"  (传入的文件名: {pt_files})")

        print(f"[PTDataset] 正在初始化... 目标文件: {self.pt_files}")

        self.all_data = {
            'x_ref': [],
            'x_alt': [],
            'z': [],
            'tss_dist': [],
            'strand': [],
            'chrom': []
        }

        self.total_samples = 0
        self._load_data()
        self._concat_data()

    def _load_data(self):
        """
        遍历所有 .pt 文件，加载数据到 self.all_data 列表中。
        """
        total_samples_loaded = 0

        if not self.pt_files:
            return

        for f_path in tqdm(self.pt_files, desc="[PTDataset] 加载 .pt 文件"):
            if not os.path.exists(f_path):
                print(f"警告: 文件 {f_path} 不存在，已跳过。")
                continue

            try:
                data_dict = torch.load(f_path, map_location='cpu')
                num_samples = data_dict.get('meta', {}).get('num_samples', len(data_dict['z']))

                assert data_dict['x_ref'].shape == (num_samples, SEQ_LENGTH, 4), f"x_ref 形状不匹配于 {f_path}"
                assert data_dict['x_alt'].shape == (num_samples, SEQ_LENGTH, 4), f"x_alt 形状不匹配于 {f_path}"
                assert data_dict['z'].shape == (num_samples,), f"z 形状不匹配于 {f_path}"

                self.all_data['x_ref'].append(data_dict['x_ref'])
                self.all_data['x_alt'].append(data_dict['x_alt'])
                self.all_data['z'].append(data_dict['z'])
                self.all_data['tss_dist'].append(data_dict['tss_dist'].long())
                self.all_data['strand'].extend(data_dict['strand'])
                self.all_data['chrom'].extend(data_dict['chrom'])

                total_samples_loaded += num_samples

            except Exception as e:
                print(f"错误: 加载文件 {f_path} 失败: {e}")

        self.total_samples = total_samples_loaded
        print(f"[PTDataset] 加载完成。总样本数: {self.total_samples}")

    def _concat_data(self):
        """
        将加载的数据列表拼接 (concat) 成单个张量。
        """
        print("[PTDataset] 正在拼接张量...")
        if not self.all_data['x_ref']:
            print("警告: [PTDataset] 没有加载到任何数据。")
            return

        self.all_data['x_ref'] = torch.cat(self.all_data['x_ref'], dim=0)
        self.all_data['x_alt'] = torch.cat(self.all_data['x_alt'], dim=0)
        self.all_data['z'] = torch.cat(self.all_data['z'], dim=0)
        self.all_data['tss_dist'] = torch.cat(self.all_data['tss_dist'], dim=0)

        assert len(self.all_data['strand']) == self.total_samples, "strand 列表长度与样本总数不匹配"
        assert len(self.all_data['chrom']) == self.total_samples, "chrom 列表长度与样本总数不匹配"

        print("[PTDataset] 拼接完成。")

    def __len__(self):
        return self.total_samples

    def __getitem__(self, idx):
        """
        获取单个样本。
        (R1.1 逻辑不变 - V1 已正确使用常量)
        """
        if idx >= self.total_samples:
            raise IndexError("索引超出范围")

        strand_val = self.all_data['strand'][idx]

        local_strand_str = None
        snv_idx = 0

        # 统一转换 (strip any whitespace just in case)
        strand_str_unified = str(strand_val).strip()

        if strand_str_unified == '+' or strand_str_unified == '1':
            # R1.1: 此处 V1 已正确使用常量 (值为 10241)
            # 在 R1 中，此常量的值在 config.py 中被修正为 10240
            # dataset.py 的 *逻辑* 无需更改。
            snv_idx = SNV_IDX_POSITIVE_STRAND
            local_strand_str = '+'
        elif strand_str_unified == '-' or strand_str_unified == '-1':
            # R1.1: 此处 V1 已正确使用常量 (值为 10239)
            # 在 R1 中，此常量的值在 config.py 中被修正为 10238
            snv_idx = SNV_IDX_NEGATIVE_STRAND
            local_strand_str = '-'

        if local_strand_str is None:
            raise ValueError(f"样本 {idx} 遇到未知的 strand 值: {strand_val} (类型: {type(strand_val)})")

        return {
            'x_ref': self.all_data['x_ref'][idx],
            'x_alt': self.all_data['x_alt'][idx],
            'z': self.all_data['z'][idx],
            'tss_dist': self.all_data['tss_dist'][idx],
            'snv_idx': snv_idx, # (R1.1: 此处返回已修正的 0-based 索引)
            'chrom': self.all_data['chrom'][idx],
            'strand': local_strand_str
        }


if __name__ == '__main__':
    """
    独立测试脚本 (R1 版)
    """
    print("正在测试 PTDataset (R1 版独立运行)...")

    try:
        data_dir_to_test = TRAIN_DIR
        files_to_test = TRAIN_FILES_DEFAULT
        print(f"数据目录 (来自 config): {data_dir_to_test}")
        print(f"测试文件 (来自 config): {files_to_test}")

        dataset = PTDataset(pt_files=files_to_test, data_dir=data_dir_to_test)

        print(f"\n数据集加载成功! 总样本数: {len(dataset)}")

        if len(dataset) > 0:
            print("\n正在测试 __getitem__[0] ...")
            try:
                sample_0 = dataset[0]
                print("样本 0 加载成功。")
                print(f"  z: {sample_0['z']}")
                print(f"  strand (统一后): {sample_0['strand']}")
                print(f"  snv_idx (R1 0-based): {sample_0['snv_idx']}")
                print(f"  chrom: {sample_0['chrom']}")

                # 验证 snv_idx 是否正确 (R1.1)
                if sample_0['strand'] == '+':
                    assert sample_0['snv_idx'] == 10240
                else:
                    assert sample_0['snv_idx'] == 10238
                print("  (R1.1) snv_idx 与 strand 匹配 (10240/10238)。")

                print("\nPTDataset (R1) 测试通过!")

            except Exception as e:
                print(f"\n测试失败: {e}")
                import traceback
                traceback.print_exc()
        else:
            print("数据集中没有样本，跳过 __getitem__ 测试。")

    except Exception as e:
        print(f"\n数据集初始化失败: {e}")
        import traceback
        traceback.print_exc()
