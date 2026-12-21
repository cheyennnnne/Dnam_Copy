# -*- coding: utf-8 -*-
from __future__ import annotations

import os
import json
import csv
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional
from collections import deque, defaultdict

import numpy as np
import torch
from torch import amp
from tqdm import tqdm

from plan.Snv_CNN.conf.config import CFG, print_cfg_summary
from plan.Snv_CNN.data.dataloader import build_dataloaders
from plan.Snv_CNN.model.model import SNV_CNN

# 目录
os.makedirs(CFG.PATHS.OUTPUT_ROOT, exist_ok=True)
os.makedirs(CFG.PATHS.LOG_DIR, exist_ok=True)
os.makedirs(CFG.PATHS.CKPT_DIR, exist_ok=True)


@torch.no_grad()
def pearson_np(a: np.ndarray, b: np.ndarray) -> float:
    a = a.reshape(-1); b = b.reshape(-1)
    if a.size < 2 or b.size < 2:
        return 0.0
    sa = a.std(); sb = b.std()
    if sa < 1e-8 or sb < 1e-8:
        return 0.0
    r = np.corrcoef(a, b)[0, 1]
    return float(0.0 if np.isnan(r) else r)


def find_best_ckpt(ckpt_dir: Path) -> Optional[Path]:
    cand = ckpt_dir / "best.pt"
    return cand if cand.exists() else None


def _scan_pt_files(root: Path) -> List[Path]:
    files = []
    for dp, _, fns in os.walk(root):
        for fn in fns:
            if fn.endswith(".pt"):
                files.append(Path(dp) / fn)
    files.sort()
    return files


def _build_geneid_iters_from_pt(test_dir: Path, chrom_filter: List[str]) -> Dict[str, deque]:
    """
    不改动 data 脚本的前提下，从 .pt 文件直接读取 gene_id 序列。
    假设 DataLoader(test) 的样本顺序与“按文件排序后逐样本顺序”一致。
    返回: {chrom_name(stem): deque([gene_id,...])}
    """
    pt_files = _scan_pt_files(test_dir)
    chrom_set = set(chrom_filter) if chrom_filter else None

    # 将文件按 stem 过滤（如 'chr20.pt' -> 'chr20'）
    selected: Dict[str, List[Path]] = defaultdict(list)
    for p in pt_files:
        stem = p.stem
        if (chrom_set is None) or (stem in chrom_set):
            selected[stem].append(p)

    # 保持每个染色体文件列表的排序
    gene_iters: Dict[str, deque] = {}
    for chrom, files in selected.items():
        buf: List[str] = []
        for fp in files:
            payload = torch.load(fp, map_location="cpu")
            g = payload.get("gene_id", None)
            if g is None:
                # 若pt内没有gene_id则填空占位，长度与z一致
                N = int(torch.as_tensor(payload.get("z")).numel())
                buf.extend([""] * N)
            else:
                # 转为str列表
                if isinstance(g, (list, tuple)):
                    buf.extend([str(x) for x in g])
                else:
                    # 单一值广播
                    N = int(torch.as_tensor(payload.get("z")).numel())
                    buf.extend([str(g)] * N)
        gene_iters[chrom] = deque(buf)
    return gene_iters


@torch.no_grad()
def run_eval(model: SNV_CNN,
             loader,
             device: torch.device,
             use_autocast: bool,
             test_dir: Path,
             chrom_filter: List[str]) -> Tuple[Dict[str, Any], List[Tuple[str, str, float, float]]]:
    """
    返回:
      metrics: {"all": {...}, "per_chrom": {...}}
      rows: [(chrom, gene_id, z_ref, z_pre), ...]
    """
    # 若 meta 中没有 gene_id，则从 .pt 构建一个按顺序弹出的 gene_id 迭代器
    gene_iters = _build_geneid_iters_from_pt(test_dir, chrom_filter)

    preds_all: List[np.ndarray] = []
    targs_all: List[np.ndarray] = []
    chroms_all: List[str] = []
    rows: List[Tuple[str, str, float, float]] = []

    pbar = tqdm(loader, desc="Infer", ncols=100)
    for tensors, meta in pbar:
        tensors = {k: v.to(device) for k, v in tensors.items()}
        z = tensors["z"]

        with amp.autocast("cuda",
                          enabled=use_autocast and device.type == "cuda",
                          dtype=torch.bfloat16):
            z_hat = model(tensors)

        z_hat = torch.atleast_1d(z_hat).squeeze(-1)
        z = torch.atleast_1d(z).squeeze(-1)

        z_hat_np = z_hat.detach().to(torch.float32).cpu().numpy()
        z_np = z.detach().to(torch.float32).cpu().numpy()

        preds_all.append(z_hat_np)
        targs_all.append(z_np)

        batch_chroms = list(meta["chrom"])
        chroms_all.extend(batch_chroms)

        # 优先使用 meta["gene_id"]；若不存在则从 gene_iters 逐个弹出
        if "gene_id" in meta:
            batch_genes = list(meta["gene_id"])
        else:
            batch_genes = []
            for c in batch_chroms:
                c = str(c)
                if c not in gene_iters or not gene_iters[c]:
                    # 兜底占位
                    batch_genes.append("")
                else:
                    batch_genes.append(gene_iters[c].popleft())

        for c, g, y, yhat in zip(batch_chroms, batch_genes, z_np.ravel(), z_hat_np.ravel()):
            rows.append((str(c), str(g), float(y), float(yhat)))

    preds = np.concatenate(preds_all, axis=0) if preds_all else np.zeros((0,), dtype=np.float32)
    targs = np.concatenate(targs_all, axis=0) if targs_all else np.zeros((0,), dtype=np.float32)
    chroms = np.array(chroms_all, dtype=object) if chroms_all else np.array([], dtype=object)

    mse_all = float(np.mean((preds - targs) ** 2)) if preds.size > 0 else 0.0
    pear_all = pearson_np(preds, targs)

    per_chrom: Dict[str, Dict[str, float]] = {}
    if chroms.size > 0:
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

    metrics = {
        "all": {"mse": mse_all, "pearson": pear_all, "n": int(preds.size)},
        "per_chrom": per_chrom,
    }
    return metrics, rows


def save_csv(rows: List[Tuple[str, str, float, float]], out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["chrom", "gene_id", "z_ref", "z_pre"])
        writer.writerows(rows)


def save_metrics_txt(metrics: Dict[str, Any], out_txt: Path) -> None:
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    lines: List[str] = []
    lines.append("=== Overall ===")
    overall = metrics.get("all", {})
    lines.append(f"n={overall.get('n', 0)}")
    lines.append(f"mse={overall.get('mse', 0.0):.6f}")
    lines.append(f"pearson={overall.get('pearson', 0.0):.6f}")
    lines.append("")
    lines.append("=== Per Chrom ===")
    for ch, v in metrics.get("per_chrom", {}).items():
        lines.append(f"{ch}\tn={v.get('n', 0)}\tmse={v.get('mse', 0.0):.6f}\tpearson={v.get('pearson', 0.0):.6f}")
    with open(out_txt, "w", encoding="utf-8-sig") as f:
        f.write("\n".join(lines))


def main():
    print_cfg_summary()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, _, test_loader = build_dataloaders(CFG)
    model = SNV_CNN(CFG).to(device)

    best = find_best_ckpt(Path(CFG.PATHS.CKPT_DIR))
    if best is None:
        print(f"[WARN] 未找到 {CFG.PATHS.CKPT_DIR}/best.pt，使用随机权重评估。")
    else:
        ckpt = torch.load(best, map_location="cpu")
        state = ckpt["model"] if "model" in ckpt else ckpt
        model.load_state_dict(state, strict=True)
        print(f"[Infer] Loaded best: epoch={ckpt.get('epoch')} pearson={ckpt.get('val_pearson')}")

    use_autocast = torch.cuda.is_available() and torch.cuda.is_bf16_supported()

    metrics, rows = run_eval(
        model=model,
        loader=test_loader,
        device=device,
        use_autocast=use_autocast,
        test_dir=Path(CFG.PATHS.TEST_DIR),
        chrom_filter=list(CFG.DATA.TEST_CHROMS) if hasattr(CFG.DATA, "TEST_CHROMS") else []
    )

    out_prefix = Path(CFG.PATHS.LOG_DIR) / CFG.PATHS.EXP_NAME
    out_json = out_prefix.with_suffix(".infer.json")
    out_txt = out_prefix.with_suffix(".infer.txt")
    out_csv = out_prefix.with_suffix(".infer.csv")

    with open(out_json, "w", encoding="utf-8-sig") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    save_metrics_txt(metrics, out_txt)
    save_csv(rows, out_csv)

    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
