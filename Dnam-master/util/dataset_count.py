# count_pt_samples.py
# -*- coding: utf-8 -*-

import os
import math
import multiprocessing as mp
from typing import List, Tuple

import torch
from tqdm import tqdm

# =========================
# 参数区
# =========================
DATA_ROOT = "../dataset/pytorch"  # PyTorch .pt 文件所在的根目录
FILE_SUFFIX = ".pt"  # 要统计的文件后缀
NUM_WORKERS = max(1, math.floor(os.cpu_count() * 0.8))  # 80% CPU 核心
TQDM_NCOLS = 100


# =========================
# 辅助函数
# =========================

def scan_pt_files(root: str, suffix: str) -> List[str]:
    """递归扫描所有 .pt 文件"""
    paths = []
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            if fn.endswith(suffix):
                paths.append(os.path.join(dirpath, fn))
    paths.sort()  # 保证顺序
    return paths


def _worker_count(pt_file_path: str) -> Tuple[str, int | str]:
    """
    子进程工作函数：加载单个 .pt 文件并返回样本数。
    使用 'cpu' 加载以避免占用 GPU。
    """
    try:
        # 仅加载到 CPU
        data = torch.load(pt_file_path, map_location='cpu')

        # 从 meta 字典中读取样本数，这是最可靠的方式
        if 'meta' in data and 'num_samples' in data['meta']:
            count = data['meta']['num_samples']
        else:
            # 如果 meta 不存在，回退到检查 'z' 张量的长度
            count = len(data['z'])

        return (pt_file_path, count)

    except Exception as e:
        return (pt_file_path, f"ERROR: {repr(e)}")


# =========================
# 主入口
# =========================
if __name__ == '__main__':
    # 自动创建缺失目录 (虽然此脚本只读，但保留标准)
    os.makedirs(DATA_ROOT, exist_ok=True)

    # 1. 扫描所有 .pt 文件
    pt_files = scan_pt_files(DATA_ROOT, FILE_SUFFIX)
    if len(pt_files) == 0:
        print(f"[WARN] 未在 {DATA_ROOT} 下找到 *{FILE_SUFFIX} 文件。")
        exit(0)

    print(f"[INFO] 找到 {len(pt_files)} 个 .pt 文件。开始并行统计...")

    # 2. 并行统计
    total_samples = 0
    results_list: List[Tuple[str, int | str]] = []

    with mp.Pool(processes=NUM_WORKERS) as pool:
        pbar = tqdm(total=len(pt_files), desc="Counting", ncols=TQDM_NCOLS)
        for result in pool.imap_unordered(_worker_count, pt_files, chunksize=1):
            results_list.append(result)
            pbar.update(1)
        pbar.close()

    # 3. 汇总报告
    print("\n--- 📝 文件样本数统计 ---")
    results_list.sort()  # 按文件名排序
    fail_count = 0

    for path, outcome in results_list:
        if isinstance(outcome, int):
            print(f"  {path}: {outcome} 样本")
            total_samples += outcome
        else:
            print(f"  [FAIL] {path}: {outcome}")  # 打印错误
            fail_count += 1

    print("\n--- 📊 汇总 ---")
    print(f"总文件数: {len(pt_files)}")
    print(f"总样本数: {total_samples}")
    if fail_count > 0:
        print(f"失败文件数: {fail_count}")