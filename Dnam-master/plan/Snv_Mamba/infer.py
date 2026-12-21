# -*- coding: utf-8 -*-
from __future__ import annotations
import os, json
from pathlib import Path
from typing import Dict, Any, List, Tuple
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from plan.Snv_Mamba.conf.config import CFG, print_cfg_summary
from plan.Snv_Mamba.data.dataset import PTDataset
from plan.Snv_Mamba.model.model import SNV_Mamba

# -----------------------------
# 参数（脚本开头硬编码）
# -----------------------------
USE_CUDA = CFG.TRAIN.USE_CUDA and torch.cuda.is_available()
USE_BF16 = CFG.TRAIN.USE_BF16 and USE_CUDA

BATCH_TEST = CFG.DATA.BATCH_SIZE_TEST
NUM_CPUS = os.cpu_count() or 4
NUM_WORKERS = int(0.8 * NUM_CPUS) if CFG.DATA.NUM_WORKERS is None else CFG.DATA.NUM_WORKERS
PIN_MEMORY = CFG.DATA.PIN_MEMORY
PERSISTENT = CFG.DATA.PERSISTENT_WORKERS

os.makedirs(CFG.PATHS.LOG_DIR, exist_ok=True)
os.makedirs(CFG.PATHS.CKPT_DIR, exist_ok=True)

@torch.no_grad()
def pearson_np(a: np.ndarray, b: np.ndarray) -> float:
    a = a.reshape(-1); b = b.reshape(-1)
    if a.size < 2 or b.size < 2: return 0.0
    sa, sb = a.std(), b.std()
    if sa < 1e-8 or sb < 1e-8: return 0.0
    r = np.corrcoef(a, b)[0,1]
    return float(0.0 if np.isnan(r) else r)

def load_best(path: Path) -> Dict[str, Any] | None:
    p = path / "best.pt"
    return torch.load(str(p), map_location="cpu") if p.exists() else None

@torch.no_grad()
def run_eval(model: SNV_Mamba, loader: DataLoader, device: torch.device) -> Dict[str, Any]:
    model.eval()
    preds_all, targs_all, chroms_all = [], [], []
    pbar = tqdm(loader, desc="Inference", ncols=100)
    for (tensors, meta) in pbar:
        tensors = {k: v.to(device) for k, v in tensors.items()}
        with torch.cuda.amp.autocast(enabled=USE_BF16, dtype=torch.bfloat16 if USE_BF16 else torch.float32):
            z_hat = model(tensors)
        preds_all.append(z_hat.detach().cpu().numpy())
        targs_all.append(tensors["z"].detach().cpu().numpy())
        chroms_all.extend(list(meta["chrom"]))

    preds = np.concatenate(preds_all, 0)
    targs = np.concatenate(targs_all, 0)
    mse_all = float(np.mean((preds - targs)**2))
    pear_all = pearson_np(preds, targs)

    # 分染色体
    chroms = np.array(chroms_all, dtype=object)
    per_chrom: Dict[str, Dict[str, float]] = {}
    for ch in sorted(set(chroms)):
        m = (chroms == ch)
        if m.sum() < 2: continue
        p, y = preds[m], targs[m]
        per_chrom[ch] = {
            "mse": float(np.mean((p - y)**2)),
            "pearson": pearson_np(p, y),
            "n": int(m.sum()),
        }

    return {"all": {"mse": mse_all, "pearson": pear_all, "n": int(len(preds))},
            "per_chrom": per_chrom}

def main():
    print_cfg_summary()

    test_ds = PTDataset(dir_path=CFG.PATHS.TEST_DIR, chrom_filter=CFG.DATA.TEST_CHROMS)
    test_loader = DataLoader(
        test_ds, batch_size=BATCH_TEST, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY,
        persistent_workers=PERSISTENT and NUM_WORKERS>0,
        drop_last=False
    )

    device = torch.device("cuda" if USE_CUDA else "cpu")
    model = SNV_Mamba().to(device)

    ckpt = load_best(Path(CFG.PATHS.CKPT_DIR))
    if ckpt is not None:
        model.load_state_dict(ckpt["state_dict"], strict=False)
        print(f"[load] best.pt epoch={ckpt.get('epoch')} pearson={ckpt.get('best_metric'):.6f}")
    else:
        print("[warn] best.pt not found. evaluate with random init.")

    metrics = run_eval(model, test_loader, device=device)
    print("\n=== Eval Results ===")
    print(f"All (n={metrics['all']['n']}), MSE={metrics['all']['mse']:.6f}, Pearson={metrics['all']['pearson']:.6f}")
    for ch, m in metrics["per_chrom"].items():
        print(f"{ch:>6s}: n={m['n']:4d}, MSE={m['mse']:.6f}, Pearson={m['pearson']:.6f}")

    out_json = Path(CFG.PATHS.LOG_DIR) / "infer_results.json"
    with open(out_json, "w", encoding="utf-8-sig") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"[write] {out_json}")

if __name__ == "__main__":
    main()
