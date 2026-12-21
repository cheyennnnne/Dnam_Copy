# /data/cy/2510/Dnam/plan/SnvBased_CNN/infer.py
# -*- coding: utf-8 -*-

from __future__ import annotations
import os
import sys
import json
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List, Tuple, Optional

import numpy as np
import torch
import pytorch_lightning as pl

from plan.SnvBased_CNN.conf.config import CFG, print_cfg_summary
from plan.SnvBased_CNN.data.dataloader import PTDataModule
from plan.SnvBased_CNN.model.model import SNV_CNN_Lit


def find_best_ckpt(ckpt_dir: Path) -> Optional[Path]:
    if not ckpt_dir.exists():
        return None
    cands = sorted(ckpt_dir.glob("best-epoch=*-pearson=*.ckpt"))
    return cands[-1] if cands else None


@torch.no_grad()
def pearson_np(a: np.ndarray, b: np.ndarray) -> float:
    """
    计算皮尔逊相关（NumPy 版本），当方差过小返回 0.0，避免 NaN。
    """
    a = a.reshape(-1)
    b = b.reshape(-1)
    if a.size < 2 or b.size < 2:
        return 0.0
    sa = a.std()
    sb = b.std()
    if sa < 1e-8 or sb < 1e-8:
        return 0.0
    r = np.corrcoef(a, b)[0, 1]
    if np.isnan(r):
        return 0.0
    return float(r)


@torch.no_grad()
def run_manual_eval(model: SNV_CNN_Lit, dm: PTDataModule, device: torch.device) -> Dict[str, Any]:
    """
    手动评测：逐 batch 前向，聚合 All 与分染色体指标（MSE / Pearson）。
    """
    loader = dm.test_dataloader()
    preds_all: List[np.ndarray] = []
    targs_all: List[np.ndarray] = []
    chroms_all: List[str] = []

    model.eval()
    model.to(device)

    for (tensors, meta) in loader:
        # tensors: {"X_in":[B,C,L], "z":[B], "tss_dist":[B], "strand":[B], "snv_idx":[B]}
        tensors = {k: v.to(device) for k, v in tensors.items()}
        z = tensors["z"]
        z_hat = model(tensors)
        preds_all.append(z_hat.detach().cpu().numpy())
        targs_all.append(z.detach().cpu().numpy())
        chroms_all.extend(list(meta["chrom"]))

    preds = np.concatenate(preds_all, axis=0)
    targs = np.concatenate(targs_all, axis=0)
    mse_all = float(np.mean((preds - targs) ** 2))
    pear_all = pearson_np(preds, targs)

    # 分染色体
    chroms = np.array(chroms_all, dtype=object)
    per_chrom: Dict[str, Dict[str, float]] = {}
    for ch in sorted(set(chroms)):
        mask = (chroms == ch)
        if mask.sum() < 2:
            continue
        p = preds[mask]
        y = targs[mask]
        per_chrom[ch] = {
            "mse": float(np.mean((p - y) ** 2)),
            "pearson": pearson_np(p, y),
            "n": int(mask.sum()),
        }

    return {
        "all": {"mse": mse_all, "pearson": pear_all, "n": int(len(preds))},
        "per_chrom": per_chrom,
    }


def main(ckpt_path: Optional[str] = None):
    # 固定随机性（与训练保持一致）
    pl.seed_everything(CFG.TRAIN.SEED, workers=False)

    # 打印配置
    print_cfg_summary()

    # DataModule（将使用 test/chr20+chr22 作为测试集）
    dm = PTDataModule(CFG)
    dm.setup("test")

    # 选择 checkpoint
    if ckpt_path is None:
        best = find_best_ckpt(CFG.PATHS.CKPT_DIR)
        if best is None:
            print(f"[WARN] 未在 {CFG.PATHS.CKPT_DIR} 找到 best-*.ckpt，改为使用当前随机初始化权重进行测试（不推荐）。")
            ckpt_path = None
        else:
            ckpt_path = str(best)
    print(f"[Infer] 使用 checkpoint: {ckpt_path}")

    # Lightning Trainer（仅测试）
    accelerator = "gpu" if torch.cuda.is_available() else "cpu"
    devices = 1
    precision = CFG.TRAIN.PRECISION

    trainer = pl.Trainer(
        accelerator=accelerator,
        devices=devices,
        precision=precision,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=True,
    )

    # 加载模型
    if ckpt_path is not None and os.path.exists(ckpt_path):
        model = SNV_CNN_Lit.load_from_checkpoint(ckpt_path, cfg=CFG, strict=False)
        print("[Infer] 已从 ckpt 恢复权重。")
    else:
        model = SNV_CNN_Lit(CFG)
        print("[Infer] 使用随机初始化权重（仅调通流程）。")

    # 先用 Lightning 内置测试（聚合 All 指标）
    print("\n--- Lightning: trainer.test() ---")
    test_results = trainer.test(model=model, datamodule=dm, ckpt_path=None)
    # test_results: List[Dict[str, float]]

    # 再做手动评测（补充按染色体拆分）
    print("\n--- Manual Eval: overall + per-chrom ---")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manual_metrics = run_manual_eval(model, dm, device=device)

    # 打印紧凑表格
    all_mse = manual_metrics["all"]["mse"]
    all_pear = manual_metrics["all"]["pearson"]
    n_all = manual_metrics["all"]["n"]
    print("┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓")
    print("┃             Split             ┃            Metrics             ┃")
    print("┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┩")
    print(f"│ All (n={n_all:4d})              │ MSE={all_mse:.6f} | Pearson={all_pear:.6f} │")
    for ch, m in manual_metrics["per_chrom"].items():
        print(f"│ {ch:<27} │ MSE={m['mse']:.6f} | Pearson={m['pearson']:.6f} │")
    print("└───────────────────────────────┴───────────────────────────────┘")

    # 写 JSON
    out_json = Path(CFG.PATHS.LOG_DIR) / f"{CFG.PATHS.EXP_NAME}_infer.json"
    payload = {
        "exp_name": CFG.PATHS.EXP_NAME,
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "ckpt_path": ckpt_path,
        "trainer_test": test_results,
        "manual_eval": manual_metrics,
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"\n[Infer] 已写出指标到: {out_json}")


if __name__ == "__main__":
    # 支持命令行可选参数：python -m plan.SnvBased_CNN.infer [/path/to/best.ckpt]
    user_ckpt = sys.argv[1] if len(sys.argv) > 1 else None
    main(user_ckpt)
