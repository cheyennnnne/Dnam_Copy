#!/usr/bin/env python
# -*- coding: utf-8-sig -*-

"""
定义 PyTorch Dataset，用于加载 .pt 文件。
(R2 修正版) —— 修正 config 常量名：
- 从 config 导入 TRAIN_CHROMS, TEST_CHROMOSOMES（而不是 TEST_CHROMS）
- 其余逻辑不变；SNV 索引使用 0-based：+10240 / -10238
"""

import os
from typing import List
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

# -------- 配置导入（与 conf/config.py 保持一致） --------
from plan.cnn_encoder_r2.conf.config import (
    SNV_IDX_POSITIVE_STRAND,
    SNV_IDX_NEGATIVE_STRAND,
    SEQ_LENGTH,
    TRAIN_DIR, TRAIN_CHROMS,          # ← 这里叫 TRAIN_CHROMS
    TEST_DIR,  TEST_CHROMOSOMES       # ← 这里叫 TEST_CHROMOSOMES
)

TEST_FILES_DEFAULT  = [f + ".pt" for f in TEST_CHROMOSOMES]
TRAIN_FILES_DEFAULT = [f + ".pt" for f in TRAIN_CHROMS]


class PTDataset(Dataset):
    """
    加载一个或多个 .pt 文件的 Dataset。
    约定：
      - .pt 内包含键：x_ref(B,L,4), x_alt(B,L,4), z(B,), tss_dist(B,), strand(list[str/int]), chrom(list[str])
      - SNV 固定索引（0-based）：+链=10240、-链=10238（从 config 读取）
    """

    def __init__(self, pt_files, data_dir: str = ""):
        super().__init__()
        if isinstance(pt_files, str):
            pt_files = [pt_files]
        self.pt_files: List[str] = [os.path.join(data_dir, f) for f in pt_files if f.endswith(".pt")]
        if not self.pt_files:
            print(f"警告: [PTDataset] 在 {data_dir} 中没有找到匹配的 .pt 文件。传入: {pt_files}")

        print(f"[PTDataset] 正在初始化... 目标文件: {self.pt_files}")

        self.all_data = {
            "x_ref": [],
            "x_alt": [],
            "z": [],
            "tss_dist": [],
            "strand": [],
            "chrom": [],
        }
        self.total_samples = 0

        self._load_data()
        self._concat_data()

    def _load_data(self):
        total = 0
        if not self.pt_files:
            return

        for fpath in tqdm(self.pt_files, desc="[PTDataset] 加载 .pt 文件"):
            if not os.path.exists(fpath):
                print(f"警告: 文件 {fpath} 不存在，跳过。")
                continue
            try:
                data = torch.load(fpath, map_location="cpu")
                num = data.get("meta", {}).get("num_samples", len(data["z"]))

                assert data["x_ref"].shape == (num, SEQ_LENGTH, 4), f"x_ref 形状不匹配: {fpath}"
                assert data["x_alt"].shape == (num, SEQ_LENGTH, 4), f"x_alt 形状不匹配: {fpath}"
                assert data["z"].shape     == (num,),               f"z 形状不匹配: {fpath}"

                self.all_data["x_ref"].append(data["x_ref"])
                self.all_data["x_alt"].append(data["x_alt"])
                self.all_data["z"].append(data["z"])

                tss = data["tss_dist"]
                if not torch.is_tensor(tss):
                    tss = torch.as_tensor(tss)
                self.all_data["tss_dist"].append(tss.long())

                self.all_data["strand"].extend(data["strand"])
                self.all_data["chrom"].extend(data["chrom"])
                total += num
            except Exception as e:
                print(f"错误: 加载 {fpath} 失败: {e}")

        self.total_samples = total
        print(f"[PTDataset] 加载完成。总样本数: {self.total_samples}")

    def _concat_data(self):
        print("[PTDataset] 正在拼接张量...")
        if not self.all_data["x_ref"]:
            print("警告: [PTDataset] 没有加载到任何数据。")
            return

        self.all_data["x_ref"]     = torch.cat(self.all_data["x_ref"], dim=0)
        self.all_data["x_alt"]     = torch.cat(self.all_data["x_alt"], dim=0)
        self.all_data["z"]         = torch.cat(self.all_data["z"], dim=0)
        self.all_data["tss_dist"]  = torch.cat(self.all_data["tss_dist"], dim=0)

        assert len(self.all_data["strand"]) == self.total_samples, "strand 长度与样本数不匹配"
        assert len(self.all_data["chrom"])  == self.total_samples, "chrom 长度与样本数不匹配"
        print("[PTDataset] 拼接完成。")

    def __len__(self):
        return self.total_samples

    def __getitem__(self, idx: int):
        if idx >= self.total_samples:
            raise IndexError("索引超出范围")

        strand_val = self.all_data["strand"][idx]
        s = str(strand_val).strip()
        if s in {"+", "1"}:
            snv_idx = SNV_IDX_POSITIVE_STRAND   # 0-based: 10240
            strand  = "+"
        elif s in {"-", "-1"}:
            snv_idx = SNV_IDX_NEGATIVE_STRAND   # 0-based: 10238
            strand  = "-"
        else:
            raise ValueError(f"未知 strand 值: {strand_val} (样本 idx={idx})")

        return {
            "x_ref":    self.all_data["x_ref"][idx],
            "x_alt":    self.all_data["x_alt"][idx],
            "z":        self.all_data["z"][idx],
            "tss_dist": self.all_data["tss_dist"][idx],
            "snv_idx":  snv_idx,                 # int；collate_fn 中会转成 tensor
            "chrom":    self.all_data["chrom"][idx],
            "strand":   strand,
        }


# -----------------------------
# 独立运行自检
# -----------------------------
if __name__ == "__main__":
    print("正在测试 PTDataset (R2)...")
    try:
        data_dir = TRAIN_DIR
        files = [f + ".pt" for f in TRAIN_CHROMS]
        print(f"数据目录: {data_dir}")
        print(f"测试文件: {files}")

        ds = PTDataset(pt_files=files, data_dir=data_dir)
        print(f"加载成功，总样本: {len(ds)}")

        if len(ds) > 0:
            s0 = ds[0]
            print("样本0检查：")
            print("  z:", s0["z"])
            print("  strand:", s0["strand"])
            print("  snv_idx:", s0["snv_idx"])
            if s0["strand"] == "+":
                assert s0["snv_idx"] == 10240
            else:
                assert s0["snv_idx"] == 10238
            print("  snv_idx 与 strand 匹配 (10240/10238)")
        print("PTDataset (R2) 自检通过。")
    except Exception as e:
        print("PTDataset (R2) 自检失败：", e)
        import traceback; traceback.print_exc()
