# -*- coding: utf-8 -*-
from __future__ import annotations
import os, math, time, csv, random
from pathlib import Path
from typing import Tuple, Dict, Any, List
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import AdamW
from tqdm import tqdm

from plan.Snv_Mamba.conf.config import CFG, print_cfg_summary
from plan.Snv_Mamba.data.dataset import PTDataset
from plan.Snv_Mamba.model.model import SNV_Mamba

# -----------------------------
# 参数（脚本开头硬编码）
# -----------------------------
SEED = CFG.TRAIN.SEED
USE_CUDA = CFG.TRAIN.USE_CUDA and torch.cuda.is_available()
USE_BF16 = CFG.TRAIN.USE_BF16 and USE_CUDA
TORCH_COMPILE = CFG.TRAIN.TORCH_COMPILE
COMPILE_MODE = CFG.TRAIN.COMPILE_MODE

LR = CFG.TRAIN.LEARNING_RATE
WD = CFG.TRAIN.WEIGHT_DECAY
BETAS = CFG.TRAIN.BETAS
MAX_EPOCHS = CFG.TRAIN.MAX_EPOCHS
WARMUP_EPOCHS = CFG.TRAIN.WARMUP_EPOCHS
EARLYSTOP_PATIENCE = CFG.TRAIN.EARLYSTOP_PATIENCE

BATCH_TRAIN = CFG.DATA.BATCH_SIZE_TRAIN
BATCH_VAL   = CFG.DATA.BATCH_SIZE_VAL

NUM_CPUS = os.cpu_count() or 4
NUM_WORKERS = int(0.8 * NUM_CPUS) if CFG.DATA.NUM_WORKERS is None else CFG.DATA.NUM_WORKERS
PIN_MEMORY = CFG.DATA.PIN_MEMORY
PERSISTENT = CFG.DATA.PERSISTENT_WORKERS
CLIP_NORM  = CFG.DATA.CLIP_GRAD_NORM

# 目录保证
os.makedirs(CFG.PATHS.LOG_DIR, exist_ok=True)
os.makedirs(CFG.PATHS.CKPT_DIR, exist_ok=True)

try:
    torch.set_float32_matmul_precision("high")
except Exception:
    pass
torch.backends.cudnn.benchmark = True

# -----------------------------
# 工具函数
# -----------------------------
def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

class RunningPearson:
    """在线 Pearson 统计：以 sum 聚合避免存所有样本"""
    __slots__ = ("n","sx","sy","sxx","syy","sxy")
    def __init__(self):
        self.n = 0
        self.sx = 0.0
        self.sy = 0.0
        self.sxx = 0.0
        self.syy = 0.0
        self.sxy = 0.0
    @torch.no_grad()
    def update(self, y_hat: torch.Tensor, y: torch.Tensor):
        x = y_hat.detach().to(torch.float32).reshape(-1).cpu()
        t = y.detach().to(torch.float32).reshape(-1).cpu()
        self.n += x.numel()
        self.sx += float(x.sum())
        self.sy += float(t.sum())
        self.sxx += float((x*x).sum())
        self.syy += float((t*t).sum())
        self.sxy += float((x*t).sum())
    def value(self) -> float:
        n = float(self.n)
        if n < 2: return 0.0
        num = n*self.sxy - self.sx*self.sy
        den = math.sqrt(max(1e-12, (n*self.sxx - self.sx*self.sx) * (n*self.syy - self.sy*self.sy)))
        return float(num/den) if den > 0 else 0.0

@torch.no_grad()
def pearson_np(a: np.ndarray, b: np.ndarray) -> float:
    a = a.reshape(-1); b = b.reshape(-1)
    if a.size < 2 or b.size < 2: return 0.0
    sa, sb = a.std(), b.std()
    if sa < 1e-8 or sb < 1e-8: return 0.0
    r = np.corrcoef(a, b)[0,1]
    return float(0.0 if np.isnan(r) else r)

@torch.no_grad()
def eval_loop(model: SNV_Mamba, loader: DataLoader, device: torch.device) -> Tuple[float,float]:
    model.eval()
    preds, targs = [], []
    pbar = tqdm(loader, desc="Eval", ncols=100)
    for (tensors, _meta) in pbar:
        tensors = {k: v.to(device) for k, v in tensors.items()}
        with torch.amp.autocast('cuda', dtype=torch.bfloat16 if USE_BF16 else torch.float32, enabled=True):
            z_hat = model(tensors)
        # 转为 float32 再 numpy，避免 bfloat16 错误
        preds.append(z_hat.detach().to(torch.float32).cpu().numpy())
        targs.append(tensors["z"].detach().to(torch.float32).cpu().numpy())
    P = np.concatenate(preds, 0); Y = np.concatenate(targs, 0)
    mse = float(np.mean((P - Y)**2))
    pr  = pearson_np(P, Y)
    return mse, pr

def save_ckpt(path: Path, model: torch.nn.Module, epoch: int, best_metric: float):
    obj = {"epoch": epoch, "best_metric": best_metric, "state_dict": model.state_dict(),
           "cfg": {"EXP_NAME": CFG.PATHS.EXP_NAME}}
    torch.save(obj, str(path))

def write_log_csv(path: Path, rows: List[Dict[str, Any]]):
    head = ["epoch","time_sec","train_loss","train_pearson","val_mse","val_pearson","lr"]
    newfile = not path.exists()
    with open(path, "a", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=head)
        if newfile: w.writeheader()
        for r in rows: w.writerow(r)

# -----------------------------
# 训练入口
# -----------------------------
def main():
    set_seed(SEED)
    print_cfg_summary()

    # 数据
    train_ds = PTDataset(dir_path=CFG.PATHS.TRAIN_DIR, chrom_filter=None)
    val_ds   = PTDataset(dir_path=CFG.PATHS.TEST_DIR,  chrom_filter=CFG.DATA.VAL_CHROMS)

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_TRAIN, shuffle=CFG.DATA.SHUFFLE_TRAIN,
        num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY,
        persistent_workers=PERSISTENT and NUM_WORKERS>0,
        drop_last=CFG.DATA.DROP_LAST_TRAIN,
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_VAL, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY,
        persistent_workers=PERSISTENT and NUM_WORKERS>0,
        drop_last=False
    )

    # 模型
    model = SNV_Mamba()
    device = torch.device("cuda" if USE_CUDA else "cpu")
    model.to(device)
    if TORCH_COMPILE:
        model = torch.compile(model, mode=COMPILE_MODE)

    # 优化器与 warmup
    optim = AdamW(model.parameters(), lr=LR, weight_decay=WD, betas=BETAS)
    total_steps = max(1, (len(train_loader) * MAX_EPOCHS))
    warmup_steps = max(1, int(WARMUP_EPOCHS * len(train_loader)))

    def lr_factor(step: int):
        if step < warmup_steps:
            return float(step+1) / float(max(1,warmup_steps))
        t = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * t))

    # 训练循环
    best_metric = -1e9
    best_epoch = -1
    no_improve = 0
    log_rows: List[Dict[str, Any]] = []
    global_step = 0

    for epoch in range(1, MAX_EPOCHS+1):
        t0 = time.time()
        model.train()
        pbar = tqdm(train_loader, desc=f"Train|Epoch {epoch}", ncols=100)
        epoch_loss = 0.0
        rp = RunningPearson()  # 在线训练 Pearson

        for tensors, _meta in pbar:
            global_step += 1
            for g in optim.param_groups:
                g["lr"] = LR * lr_factor(global_step)

            tensors = {k: v.to(device) for k, v in tensors.items()}
            z = tensors["z"]
            with torch.amp.autocast('cuda', dtype=torch.bfloat16 if USE_BF16 else torch.float32, enabled=True):
                z_hat = model(tensors)
                loss = F.mse_loss(z_hat, z)

            optim.zero_grad(set_to_none=True)
            loss.backward()
            if CLIP_NORM and CLIP_NORM > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=CLIP_NORM)
            optim.step()

            # 统计
            epoch_loss += float(loss.detach().to(torch.float32).cpu().item())
            rp.update(z_hat, z)
            # 实时显示当前训练 Pearson
            pbar.set_postfix({
                "loss": f"{(epoch_loss / max(1, rp.n)):.4f}",
                "pear": f"{rp.value():.4f}",
                "lr": f"{optim.param_groups[0]['lr']:.2e}"
            })

        # 验证
        val_mse, val_pr = eval_loop(model, val_loader, device=device)
        train_loss_avg = epoch_loss / max(1, len(train_loader))
        train_pr = rp.value()

        # 早停与保存
        if val_pr > best_metric:
            best_metric = val_pr
            best_epoch = epoch
            save_ckpt(Path(CFG.PATHS.CKPT_DIR) / "best.pt", model, epoch, best_metric)
            no_improve = 0
        else:
            no_improve += 1

        # 日志
        row = {
            "epoch": epoch,
            "time_sec": round(time.time() - t0, 3),
            "train_loss": train_loss_avg,
            "train_pearson": train_pr,
            "val_mse": val_mse,
            "val_pearson": val_pr,
            "lr": optim.param_groups[0]['lr'],
        }
        log_rows.append(row)
        write_log_csv(Path(CFG.PATHS.LOG_DIR) / "train_log.csv", [row])

        if no_improve >= EARLYSTOP_PATIENCE:
            break

    save_ckpt(Path(CFG.PATHS.CKPT_DIR) / "last.pt", model, epoch, best_metric)
    print(f"[best] epoch={best_epoch} pearson={best_metric:.6f}")

if __name__ == "__main__":
    main()
