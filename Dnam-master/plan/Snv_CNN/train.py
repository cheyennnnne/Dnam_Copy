# -*- coding: utf-8 -*-
from __future__ import annotations
import os, math, csv, time, json, random
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
# from torch.cuda.amp import autocast, GradScaler
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from tqdm import tqdm

from plan.Snv_CNN.conf.config import CFG, print_cfg_summary
from plan.Snv_CNN.data.dataloader import build_dataloaders
from plan.Snv_CNN.model.model import SNV_CNN

os.makedirs(CFG.PATHS.CKPT_DIR, exist_ok=True)
os.makedirs(CFG.PATHS.LOG_DIR, exist_ok=True)


# torch.set_float32_matmul_precision("high")
#torch.backends.cudnn.conv.fp32_precision = 'tf32'
#torch.backends.cuda.matmul.fp32_precision = 'tf32'


def set_seed(seed: int):
    random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True

def autocast_dtype():
    if CFG.TRAIN.PRECISION == "bf16-mixed" and torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    if CFG.TRAIN.PRECISION in ("16-mixed","fp16","16") and torch.cuda.is_available():
        return torch.float16
    return None

def pearsonr_torch(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    x = x.float(); y = y.float()
    x = x - x.mean(); y = y - y.mean()
    vx = (x * x).mean(); vy = (y * y).mean()
    if vx <= 0 or vy <= 0: return torch.zeros((), device=x.device)
    return (x * y).mean() / (vx.sqrt() * vy.sqrt())

def build_scheduler(optimizer, num_warmup: int, num_total: int, mode="cosine"):
    def lr_lambda(step):
        if step < num_warmup:
            return float(step) / max(1, num_warmup)
        t = (step - num_warmup) / max(1, (num_total - num_warmup))
        if mode == "cosine":
            return 0.5 * (1 + math.cos(math.pi * t))
        return 1.0
    return LambdaLR(optimizer, lr_lambda)

def train_one_epoch(model, loader, optimizer, scaler, device, lambda_p, clip_max_norm, use_autocast):
    model.train()
    loss_meter, p_meter = 0.0, 0.0
    n_total = 0
    pbar = tqdm(loader, desc="Train", ncols=100)
    for batch in pbar:
        tensors, _meta = batch
        tensors = {k: v.to(device) for k, v in tensors.items()}
        z = tensors["z"]
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda',enabled=use_autocast, dtype=autocast_dtype() if use_autocast else None):
            z_hat = model(tensors)
            loss_mse = F.mse_loss(z_hat, z)
            zc = (z_hat - z_hat.mean()) / (z_hat.std(unbiased=False) + 1e-6)
            pc = (z - z.mean()) / (z.std(unbiased=False) + 1e-6)
            corr = (zc * pc).mean()
            loss = loss_mse + lambda_p * (1.0 - corr.clamp(-1, 1))
        if scaler is not None:
            scaler.scale(loss).backward()
            if clip_max_norm is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_max_norm)
            scaler.step(optimizer); scaler.update()
        else:
            loss.backward()
            if clip_max_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_max_norm)
            optimizer.step()
        bs = z.numel()
        n_total += bs
        loss_meter += loss.item() * bs
        with torch.no_grad():
            p = pearsonr_torch(z_hat.detach(), z.detach())
        p_meter += float(p.item()) * bs
        pbar.set_postfix(loss=f"{loss_meter/n_total:.4f}", pear=f"{p_meter/n_total:.4f}")
    return loss_meter / max(1, n_total), p_meter / max(1, n_total)

@torch.no_grad()
def evaluate(model, loader, device, use_autocast):
    model.eval()
    loss_meter, p_meter, n_total = 0.0, 0.0, 0
    pbar = tqdm(loader, desc="Eval", ncols=100)
    for batch in pbar:
        tensors, _meta = batch
        tensors = {k: v.to(device) for k, v in tensors.items()}
        z = tensors["z"]
        with torch.amp.autocast('cuda',enabled=use_autocast, dtype=autocast_dtype() if use_autocast else None):
            z_hat = model(tensors)
            loss = F.mse_loss(z_hat, z)
        bs = z.numel()
        n_total += bs
        loss_meter += loss.item() * bs
        p = pearsonr_torch(z_hat, z)
        p_meter += float(p.item()) * bs
        pbar.set_postfix(loss=f"{loss_meter/n_total:.4f}", pear=f"{p_meter/n_total:.4f}")
    return loss_meter / max(1, n_total), p_meter / max(1, n_total)

def main():
    print_cfg_summary()
    set_seed(CFG.TRAIN.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, val_loader, test_loader = build_dataloaders(CFG)

    model = SNV_CNN(CFG).to(device)
    if CFG.TRAIN.TORCH_COMPILE and hasattr(torch, "compile"):
        try:
            model = torch.compile(model, mode=CFG.TRAIN.COMPILE_MODE)
            print("[Compile] torch.compile OK.")
        except Exception as e:
            print(f"[Compile] torch.compile skipped: {e}")

    optimizer = AdamW(model.parameters(), lr=CFG.TRAIN.LEARNING_RATE,
                      betas=CFG.TRAIN.BETAS, weight_decay=CFG.TRAIN.WEIGHT_DECAY)

    total_steps = CFG.TRAIN.MAX_EPOCHS * max(1, len(train_loader))
    warmup_steps = CFG.TRAIN.WARMUP_EPOCHS * max(1, len(train_loader))
    scheduler = build_scheduler(optimizer, warmup_steps, total_steps, CFG.TRAIN.SCHEDULER)

    use_autocast = (CFG.TRAIN.PRECISION in ("16-mixed","bf16-mixed")) and torch.cuda.is_available()
    scaler = torch.amp.GradScaler('cuda',enabled=(CFG.TRAIN.PRECISION=="16-mixed" and torch.cuda.is_available()))

    best_pear = -1e9
    best_path = Path(CFG.PATHS.CKPT_DIR) / "best.pt"
    patience = CFG.TRAIN.EARLYSTOP_PATIENCE
    bad_epochs = 0

    csv_path = Path(CFG.PATHS.LOG_DIR) / "train_log.csv"
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        import csv
        writer = csv.writer(f)
        writer.writerow(["epoch","time_sec","train_loss","train_pearson","val_loss","val_pearson"])

    for epoch in range(1, CFG.TRAIN.MAX_EPOCHS + 1):
        tic = time.perf_counter()
        tr_loss, tr_pear = train_one_epoch(
            model, train_loader, optimizer, scaler, device,
            lambda_p=CFG.TRAIN.LAMBDA_PEARSON,
            clip_max_norm=CFG.DATA.CLIP_GRAD_NORM,
            use_autocast=use_autocast
        )
        scheduler.step()
        va_loss, va_pear = evaluate(model, val_loader, device, use_autocast)
        toc = time.perf_counter()

        improved = (va_pear > best_pear)
        if improved:
            best_pear = va_pear
            torch.save({"model": model.state_dict(), "epoch": epoch, "val_pearson": best_pear}, best_path)
            bad_epochs = 0
            print(f"[Checkpoint] Best updated: epoch={epoch} pearson={best_pear:.6f} -> {best_path}")
        else:
            bad_epochs += 1
            print(f"[EarlyStop] No improvement ({bad_epochs}/{patience}).")

        with open(csv_path, "a", encoding="utf-8-sig", newline="") as f:
            import csv
            writer = csv.writer(f)
            writer.writerow([epoch, f"{toc-tic:.3f}", f"{tr_loss:.6f}", f"{tr_pear:.6f}", f"{va_loss:.6f}", f"{va_pear:.6f}"])

        print(f"Epoch {epoch:02d} | time {toc-tic:.2f}s | train loss {tr_loss:.6f} pearson {tr_pear:.6f} | val loss {va_loss:.6f} pearson {va_pear:.6f}")

        if bad_epochs >= patience:
            print("[EarlyStop] Patience exhausted. Stop training.")
            break

    if best_path.exists():
        ckpt = torch.load(best_path, map_location="cpu")
        model.load_state_dict(ckpt["model"])
        print(f"[Load Best] epoch={ckpt.get('epoch')} val_pearson={ckpt.get('val_pearson')}")
    te_loss, te_pear = evaluate(model, test_loader, device, use_autocast)
    print(f"[Test] loss {te_loss:.6f} pearson {te_pear:.6f}")

if __name__ == "__main__":
    main()
