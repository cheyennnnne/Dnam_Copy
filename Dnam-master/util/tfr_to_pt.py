# convert_tfr_to_pt.py
# -*- coding: utf-8 -*-

import os

# =========================
# 关键修复：
# 在导入 tensorflow 之前，设置环境变量
# 告诉 TensorFlow 不要使用任何 GPU，仅使用 CPU。
# 这防止了 multiprocessing 的每个子进程都去抢占 GPU 显存。
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
# =========================

import math
import multiprocessing as mp
from typing import List, Dict, Any, Tuple

import numpy as np
import torch
import tensorflow as tf
from tqdm import tqdm

# =========================
# 参数区（可按需修改）
# =========================
INPUT_ROOT = "../dataset/tfrecords"  # 输入根目录（会递归扫描所有子目录）
OUTPUT_ROOT = "../dataset/pytorch"  # 输出根目录（镜像目录结构，扩展名改为 .pt）
TFR_GLOB_SUFFIX = ".tfr"  # 需要转换的文件后缀
COMPRESSION_PRIORITIES = ["ZLIB", None]  # 优先尝试 ZLIB，失败则回退无压缩
BATCH_SIZE = 64  # TF 数据管道的 batch_size（仅影响解析速度）
NUM_WORKERS = 8 #max(1, math.floor(os.cpu_count() * 0.8))  # 进程数：80% CPU
ACCUMULATE_IN_MEMORY = True  # True: 读完一个 .tfr 再一次性 torch.save
DTYPE = np.float32  # x_ref/x_alt 的 numpy dtype（会转换成 torch.float32）
TQDM_NCOLS = 100  # 进度条宽度


# =========================
# 解析函数（与给定 spec 对齐）
# =========================
def _parse_example(rec) -> Tuple[Tuple[tf.Tensor, tf.Tensor],
Tuple[tf.Tensor, tf.Tensor, tf.Tensor, tf.Tensor, tf.Tensor, tf.Tensor, tf.Tensor]]:
    spec = {
        "x_ref": tf.io.FixedLenFeature([], tf.string),
        "x_alt": tf.io.FixedLenFeature([], tf.string),
        "gene_id": tf.io.FixedLenFeature([], tf.string),
        "transcript_id": tf.io.FixedLenFeature([], tf.string),
        "chrom": tf.io.FixedLenFeature([], tf.string),
        "mutation_pos": tf.io.FixedLenFeature([], tf.int64),
        "strand": tf.io.FixedLenFeature([], tf.string),
        "tss_dist": tf.io.FixedLenFeature([], tf.int64),
        "z": tf.io.FixedLenFeature([], tf.float32),
    }
    ex = tf.io.parse_single_example(rec, spec)
    x_ref = tf.io.parse_tensor(ex["x_ref"], out_type=tf.float32)  # [L, 4]
    x_alt = tf.io.parse_tensor(ex["x_alt"], out_type=tf.float32)  # [L, 4]

    # 确保L是固定的 (如果不是，stack会失败)
    # x_ref.set_shape([20480, 4]) # 假设您确定是 20480
    # x_alt.set_shape([20480, 4])

    return (x_ref, x_alt), (
        ex["z"], ex["gene_id"], ex["transcript_id"],
        ex["tss_dist"], ex["strand"], ex["chrom"], ex["mutation_pos"]
    )


def _make_ds(tfr_path: str, compression_type: str | None, batch_size: int):
    """构造 tf.data.Dataset，按批输出已解析的样本。"""
    ds = tf.data.TFRecordDataset([tfr_path], compression_type=compression_type)
    ds = ds.map(_parse_example, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size, drop_remainder=False)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds


# =========================
# 单文件转换函数
# =========================
def convert_one_file(tfr_path: str) -> str:
    """
    将单个 .tfr 解析并保存为同名 .pt（路径镜像到 OUTPUT_ROOT）。
    返回输出 pt 路径。
    """
    rel = os.path.relpath(tfr_path, INPUT_ROOT)
    out_pt = os.path.join(OUTPUT_ROOT, os.path.splitext(rel)[0] + ".pt")
    os.makedirs(os.path.dirname(out_pt), exist_ok=True)

    # 试探压缩方式：优先 ZLIB，失败回退 None
    last_err = None
    for comp in COMPRESSION_PRIORITIES:
        try:
            ds = _make_ds(tfr_path, comp, BATCH_SIZE)

            # 累积容器 (仍然使用 Python List 临时累积)
            x_ref_list: List[torch.Tensor] = []
            x_alt_list: List[torch.Tensor] = []
            z_list: List[float] = []
            gene_id_list: List[str] = []
            transcript_id_list: List[str] = []
            tss_dist_list: List[int] = []
            strand_list: List[str] = []
            chrom_list: List[str] = []
            mutation_pos_list: List[int] = []

            # 解析循环
            for (x_ref_b, x_alt_b), (z_b, gene_b, tid_b, dist_b, strand_b, chrom_b, mpos_b) in ds:
                # 每个 batch 内逐条转 numpy -> torch
                x_ref_np = x_ref_b.numpy().astype(DTYPE, copy=False)
                x_alt_np = x_alt_b.numpy().astype(DTYPE, copy=False)
                z_np = z_b.numpy()
                gene_np = gene_b.numpy()
                tid_np = tid_b.numpy()
                dist_np = dist_b.numpy()
                strand_np = strand_b.numpy()
                chrom_np = chrom_b.numpy()
                mpos_np = mpos_b.numpy()

                for i in range(x_ref_np.shape[0]):
                    x_ref_list.append(torch.from_numpy(x_ref_np[i]))
                    x_alt_list.append(torch.from_numpy(x_alt_np[i]))
                    z_list.append(float(z_np[i]))
                    gene_id_list.append(gene_np[i].decode("utf-8"))
                    transcript_id_list.append(tid_np[i].decode("utf-8"))
                    tss_dist_list.append(int(dist_np[i]))
                    strand_list.append(strand_np[i].decode("utf-8"))
                    chrom_list.append(chrom_np[i].decode("utf-8"))
                    mutation_pos_list.append(int(mpos_np[i]))

            if not x_ref_list:
                # 处理空文件
                print(f"[WARN] 文件 {tfr_path} 为空，跳过。")
                return f"Skipped (empty): {tfr_path}"

            # =========================
            # 优化点：
            # 既然 L 是固定的，将 List[Tensor[L,4]] 堆叠 (stack)
            # 成为一个单一的 Tensor[N, L, 4]，极大提高存储和加载效率。
            # =========================
            x_ref_stacked = torch.stack(x_ref_list, dim=0)  # [N, L, 4]
            x_alt_stacked = torch.stack(x_alt_list, dim=0)  # [N, L, 4]

            # 组织为高效字典并保存为 .pt
            obj: Dict[str, Any] = {
                # 存储高效的堆叠张量
                "x_ref": x_ref_stacked,  # Tensor[N, L, 4] (float32)
                "x_alt": x_alt_stacked,  # Tensor[N, L, 4] (float32)

                # 其他数据也转为 Tensor 以提高加载效率
                "z": torch.tensor(z_list, dtype=torch.float32),  # Tensor[N]

                # 字符串列表保持不变 (Tensor 不支持字符串)
                "gene_id": gene_id_list,  # List[str]
                "transcript_id": transcript_id_list,  # List[str]
                "strand": strand_list,  # List[str]
                "chrom": chrom_list,  # List[str]

                # int 列表转 Tensor
                "tss_dist": torch.tensor(tss_dist_list, dtype=torch.int64),  # Tensor[N]
                "mutation_pos": torch.tensor(mutation_pos_list, dtype=torch.int64),  # Tensor[N]

                "meta": {
                    "source_tfr": tfr_path,
                    "compression": comp,
                    "num_samples": len(z_list),
                    "dtype": "float32",
                    "structure": "stacked [N, L, 4]"  # 标记为新的高效结构
                }
            }

            # 一次性保存
            torch.save(obj, out_pt)
            return out_pt

        except Exception as e:
            last_err = e
            continue

    # 若所有压缩方式均失败，抛出最后一次错误
    raise RuntimeError(f"Failed to convert {tfr_path}. Last error: {last_err}")


# =========================
# 文件收集 & 并行调度
# =========================
def scan_tfr_files(root: str, suffix: str = ".tfr") -> List[str]:
    paths = []
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            if fn.endswith(suffix):
                paths.append(os.path.join(dirpath, fn))
    paths.sort()
    return paths


def _worker(path: str) -> Tuple[str, str]:
    """子进程包装：返回 (输入路径, 输出路径 / 错误信息)"""
    try:
        outp = convert_one_file(path)
        return (path, outp)
    except Exception as e:
        return (path, f"ERROR: {repr(e)}")


# =========================
# 主入口
# =========================
if __name__ == '__main__':
    # 自动创建缺失目录
    os.makedirs(OUTPUT_ROOT, exist_ok=True)

    # 扫描全部 tfr
    tfr_files = scan_tfr_files(INPUT_ROOT, TFR_GLOB_SUFFIX)
    if len(tfr_files) == 0:
        print(f"[WARN] 未在 {INPUT_ROOT} 下找到 *{TFR_GLOB_SUFFIX} 文件。")
        exit(0)

    print(f"[INFO] 待转换文件数：{len(tfr_files)} ；输出目录：{OUTPUT_ROOT}")

    # 并行转换
    with mp.Pool(processes=NUM_WORKERS) as pool:
        results = []
        pbar = tqdm(total=len(tfr_files), desc="Convert", ncols=TQDM_NCOLS)
        for res in pool.imap_unordered(_worker, tfr_files, chunksize=1):
            results.append(res)
            pbar.update(1)
        pbar.close()

    # 汇总报告
    ok, fail, skip = 0, 0, 0
    for src, outcome in results:
        if isinstance(outcome, str) and outcome.startswith("ERROR:"):
            fail += 1
            print(f"[FAIL] {src}\n       {outcome}")
        elif isinstance(outcome, str) and outcome.startswith("Skipped"):
            skip += 1
            # print(f"[SKIP] {src}") # 可按需打印跳过的空文件
        else:
            ok += 1
            # 可按需打印：print(f"[OK]   {src} -> {outcome}")

    print(f"[DONE] 成功：{ok}；失败：{fail}；跳过（空文件）：{skip}")