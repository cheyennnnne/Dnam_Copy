#!/usr/bin/env python
# -*- coding: utf-8-sig -*-

"""
定义 PyTorch Dataset，用于加载 .pt 文件。
(修改版：修正 sys.path 导入问题)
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
# 当 data/dataset.py 被 /full/path/to/python .../data/dataset.py 调用时
# 需要将 .../cnn_encoder/ (项目根) 添加到 sys.path
try:
    # DATA_DIR_PATH = /.../cnn_encoder/data
    DATA_DIR_PATH = os.path.dirname(os.path.abspath(__file__))
    # PROJECT_ROOT_PATH = /.../cnn_encoder
    PROJECT_ROOT_PATH = os.path.dirname(DATA_DIR_PATH)

    if PROJECT_ROOT_PATH not in sys.path:
        # print(f"[Debug] 将 {PROJECT_ROOT_PATH} 添加到 sys.path")
        sys.path.insert(0, PROJECT_ROOT_PATH)
except Exception:
    print("警告: 自动修正 sys.path 失败。")

# 尝试从本地 conf 模块导入配置
# 这使得此脚本可以被 train.py 导入，也可以独立运行
try:
    from plan.cnn_encoder.conf.config import (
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
    print("错误: 无法导入 'conf.config'。")
    print(f"  当前 sys.path: {sys.path}")
    print("  请确保从项目根目录 (.../cnn_encoder) 运行此脚本，")
    print("  或者确保 conf/ 目录在 PYTHONPATH 中。")
    # 退出，因为没有备用逻辑
    sys.exit(1)


class PTDataset(Dataset):
    """
    加载一个或多个 .pt 文件的 Dataset。

    功能:
    1. 在初始化时加载所有 .pt 文件到 CPU 内存。
    2. __getitem__ 根据 'strand' 动态计算固定的 'snv_idx'。
    3. 返回模型所需的所有数据字段。
    """

    def __init__(self, pt_files, data_dir=""):
        """
        初始化 Dataset。

        参数:
        pt_files (List[str]): 要加载的 .pt 文件名列表 (例如 ['chr1.pt', 'chr2.pt'])。
        data_dir (str): .pt 文件所在的目录路径 (例如 TRAIN_DIR 或 TEST_DIR)。
                       (必须是绝对路径或相对于 CWD 的正确路径)
        """
        super().__init__()

        # 确保 pt_files 是列表
        if isinstance(pt_files, str):
            pt_files = [pt_files]

        self.pt_files = [os.path.join(data_dir, f) for f in pt_files if f.endswith('.pt')]

        if not self.pt_files:
            print(f"警告: [PTDataset] 在 {data_dir} 中没有找到匹配的 .pt 文件。")
            print(f"  (传入的文件名: {pt_files})")

        print(f"[PTDataset] 正在初始化... 目标文件: {self.pt_files}")

        # 存储所有加载的数据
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

        # 将列表转换为张量 (在 CPU 上)
        self._concat_data()

    def _load_data(self):
        """
        遍历所有 .pt 文件，加载数据到 self.all_data 列表中。
        """
        total_samples_loaded = 0

        if not self.pt_files:
            return  # 没有文件可加载

        for f_path in tqdm(self.pt_files, desc="[PTDataset] 加载 .pt 文件"):
            if not os.path.exists(f_path):
                print(f"警告: 文件 {f_path} 不存在，已跳过。")
                continue

            # 使用 map_location='cpu' 避免占用 GPU 显存 (来自 DataInterface.md)
            try:
                data_dict = torch.load(f_path, map_location='cpu')

                num_samples = data_dict.get('meta', {}).get('num_samples', len(data_dict['z']))

                # 验证数据 (来自 DataInterface.md)
                assert data_dict['x_ref'].shape == (num_samples, SEQ_LENGTH, 4), f"x_ref 形状不匹配于 {f_path}"
                assert data_dict['x_alt'].shape == (num_samples, SEQ_LENGTH, 4), f"x_alt 形状不匹配于 {f_path}"
                assert data_dict['z'].shape == (num_samples,), f"z 形状不匹配于 {f_path}"

                # 添加数据到列表
                self.all_data['x_ref'].append(data_dict['x_ref'])
                self.all_data['x_alt'].append(data_dict['x_alt'])
                self.all_data['z'].append(data_dict['z'])
                # 确保 tss_dist 是 int64 (DataInterface.md)
                self.all_data['tss_dist'].append(data_dict['tss_dist'].long())

                # 列表数据 (来自 DataInterface.md)
                self.all_data['strand'].extend(data_dict['strand'])
                self.all_data['chrom'].extend(data_dict['chrom'])

                total_samples_loaded += num_samples

            except Exception as e:
                print(f"错误: 加载文件 {f_path} 失败: {e}")

        self.total_samples = total_samples_loaded
        print(f"[PTDataset] 加载完成。总样本数: {self.total_samples}")

    def _concat_data(self):
        """
        将加载的数据列表拼接 (concat) 成单个张量，以优化 __getitem__ 的速度。
        """
        print("[PTDataset] 正在拼接张量...")
        if not self.all_data['x_ref']:
            print("警告: [PTDataset] 没有加载到任何数据。")
            return

        # torch.Tensor
        self.all_data['x_ref'] = torch.cat(self.all_data['x_ref'], dim=0)
        self.all_data['x_alt'] = torch.cat(self.all_data['x_alt'], dim=0)
        self.all_data['z'] = torch.cat(self.all_data['z'], dim=0)
        self.all_data['tss_dist'] = torch.cat(self.all_data['tss_dist'], dim=0)

        # 确保列表数据长度匹配
        assert len(self.all_data['strand']) == self.total_samples, "strand 列表长度与样本总数不匹配"
        assert len(self.all_data['chrom']) == self.total_samples, "chrom 列表长度与样本总数不匹配"

        print("[PTDataset] 拼接完成。")

    def __len__(self):
        """
        返回数据集中样本的总数。
        """
        return self.total_samples

    def __getitem__(self, idx):
        """
        获取单个样本。
        (包含 strand 为 int 1/-1 和 str '1'/'
        """
        if idx >= self.total_samples:
            raise IndexError("索引超出范围")

        strand_val = self.all_data['strand'][idx]

        local_strand_str = None
        snv_idx = 0

        # 核心逻辑 (来自 Plan §0 和 §5)

        # --- 修复 (2025-11-02, V2) ---
        # 错误日志显示 'strand' 可能是 int(1), int(-1), str('+'), str('-'),
        # 并且现在是 str('1'), str('-1')。
        # 我们统一处理所有情况。

        # 统一转换 (strip any whitespace just in case)
        strand_str_unified = str(strand_val).strip()

        if strand_str_unified == '+' or strand_str_unified == '1':
            snv_idx = SNV_IDX_POSITIVE_STRAND
            local_strand_str = '+'
        elif strand_str_unified == '-' or strand_str_unified == '-1':
            snv_idx = SNV_IDX_NEGATIVE_STRAND
            local_strand_str = '-'

        # 如果 local_strand_str 仍然是 None, 说明遇到了未知值
        if local_strand_str is None:
            # 异常处理
            raise ValueError(f"样本 {idx} 遇到未知的 strand 值: {strand_val} (类型: {type(strand_val)})")

        return {
            'x_ref': self.all_data['x_ref'][idx],  # [L, 4] float32
            'x_alt': self.all_data['x_alt'][idx],  # [L, 4] float32
            'z': self.all_data['z'][idx],  # [1] float32
            'tss_dist': self.all_data['tss_dist'][idx],  # [1] int64
            'snv_idx': snv_idx,  # int
            'chrom': self.all_data['chrom'][idx],  # str
            'strand': local_strand_str  # str (确保返回的是 '+' 或 '-')
        }


if __name__ == '__main__':
    """
    独立测试脚本，用于验证 PTDataset 是否按预期工作。
    (现在使用 conf.config 中的路径)
    """
    print("正在测试 PTDataset (独立运行)...")

    try:
        # 使用从 conf.config 导入的绝对路径
        #data_dir_to_test = TEST_DIR
        #files_to_test = TEST_FILES_DEFAULT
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
                print(f"  x_ref shape: {sample_0['x_ref'].shape}")
                print(f"  z: {sample_0['z']}")
                print(f"  tss_dist: {sample_0['tss_dist']}")
                print(f"  strand (统一后): {sample_0['strand']}")
                print(f"  snv_idx: {sample_0['snv_idx']}")
                print(f"  chrom: {sample_0['chrom']}")

                # 验证 snv_idx 是否正确
                if sample_0['strand'] == '+':
                    assert sample_0['snv_idx'] == SNV_IDX_POSITIVE_STRAND
                else:
                    assert sample_0['snv_idx'] == SNV_IDX_NEGATIVE_STRAND
                print("  snv_idx 与 strand 匹配。")

                print("\n正在测试 __getitem__[-1] (最后一个样本)...")
                sample_last = dataset[-1]
                print("最后一个样本加载成功。")
                print(f"  strand (统一后): {sample_last['strand']}")
                print(f"  snv_idx: {sample_last['snv_idx']}")

                print("\nPTDataset 测试通过!")

            except Exception as e:
                print(f"\n测试失败: {e}")
                import traceback

                traceback.print_exc()
        else:
            print("数据集中没有样本，跳过 __getitem__ 测试。")
            print("请检查 config.py 中的 DATA_DIR 是否正确，")
            print(f"以及 {data_dir_to_test} 目录下是否存在 {files_to_test}")

    except Exception as e:
        print(f"\n数据集初始化失败: {e}")
        import traceback

        traceback.print_exc()

