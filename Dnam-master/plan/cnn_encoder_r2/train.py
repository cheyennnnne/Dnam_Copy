#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
train.py (R2)
- 与 plan.cnn_encoder_r2 / conf.config 对齐
- 使用 Lightning 原生回调与指标
- 可选目标标准化（STANDARDIZE_TARGET）
"""

import os
import json
from datetime import datetime

import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import (
    ModelCheckpoint, EarlyStopping, LearningRateMonitor, TQDMProgressBar, Callback
)
from pytorch_lightning.loggers import TensorBoardLogger

# =========================
# 导入 R2 配置与模块
# =========================
from plan.cnn_encoder_r2.conf.config import (
    # 路径/实验
    EXP_NAME, OUTPUT_DIR, METRICS_JSON,

    # 数据与训练
    SEED, PRECISION, MAX_EPOCHS, BATCH_SIZE, ACCUM_STEPS, NUM_WORKERS,
    GRAD_CLIP_VAL, EARLY_STOP_PATIENCE, SAVE_BEST_BY, USE_TORCH_COMPILE,
    STANDARDIZE_TARGET,

    # 仅用于自检（不会在此用到的其它常量忽略）
)

# 你的 DataModule（与现有 dataloader.py 对齐）
from plan.cnn_encoder_r2.data.dataloader import PTDataModule

# R2 模型（上一条消息给出的完整实现）
from plan.cnn_encoder_r2.model.model import CnnEncModelR2


# =========================
# 进度条（单行 TQDM）
# =========================
class SingleLineTQDM(TQDMProgressBar):
    def __init__(self, refresh_rate: int = 1, ncols: int = 120):
        super().__init__(refresh_rate=refresh_rate, process_position=0)
        self._ncols = ncols

    def get_tqdm_kwargs(self, *args, **kwargs):
        base = super().get_tqdm_kwargs(*args, **kwargs)
        base.update(dict(leave=False, ncols=self._ncols, position=0, dynamic_ncols=False,
                         miniters=1, mininterval=0.05))
        return base

    def init_validation_tqdm(self):
        bar = super().init_validation_tqdm()
        bar.disable = True
        return bar

    def init_test_tqdm(self):
        bar = super().init_test_tqdm()
        bar.disable = True
        return bar


# =========================
# JSON 指标记录（按 epoch 追加）
# =========================
class JSONMetricsLogger(Callback):
    def __init__(self, json_path: str):
        super().__init__()
        self.json_path = json_path
        os.makedirs(os.path.dirname(json_path), exist_ok=True)
        try:
            with open(self.json_path, "r", encoding="utf-8-sig") as f:
                buf = json.load(f)
            self.buf = buf if isinstance(buf, list) else []
        except Exception:
            self.buf = []

    def _flush(self):
        with open(self.json_path, "w", encoding="utf-8-sig") as f:
            json.dump(self.buf, f, ensure_ascii=False, indent=2)

    def on_train_epoch_end(self, trainer, pl_module) -> None:
        m = trainer.callback_metrics
        rec = {
            "epoch": int(trainer.current_epoch),
            "global_step": int(trainer.global_step),
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "phase": "train",
        }
        for k in ["train_epoch/mse", "lr"]:
            if k in m:
                try:
                    rec[k] = float(m[k])
                except Exception:
                    pass
        self.buf.append(rec)
        self._flush()

    def on_validation_epoch_end(self, trainer, pl_module) -> None:
        m = trainer.callback_metrics
        rec = {
            "epoch": int(trainer.current_epoch),
            "global_step": int(trainer.global_step),
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "phase": "val",
        }
        for k in ["val_all/pearson", "val_all/mse"]:
            if k in m:
                try:
                    rec[k] = float(m[k])
                except Exception:
                    pass
        self.buf.append(rec)
        self._flush()

    def on_test_epoch_end(self, trainer, pl_module) -> None:
        m = trainer.callback_metrics
        rec = {
            "epoch": int(trainer.current_epoch),
            "global_step": int(trainer.global_step),
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "phase": "test",
        }
        for k in ["test_all/pearson", "test_all/mse"]:
            if k in m:
                try:
                    rec[k] = float(m[k])
                except Exception:
                    pass
        self.buf.append(rec)
        self._flush()


def main():
    # ---------- 环境与目录 ----------
    pl.seed_everything(SEED, workers=True)

    CKPT_DIR = os.path.join(OUTPUT_DIR, "checkpoints")
    LOG_DIR = os.path.join(OUTPUT_DIR, "logs")
    os.makedirs(CKPT_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)

    accelerator = "gpu" if torch.cuda.is_available() else "cpu"

    print(f"--- CNN-Enc R2 训练 ---")
    print(f"  实验: {EXP_NAME}")
    print(f"  设备: {accelerator}")
    print(f"  精度: {PRECISION}")
    print(f"  批量: {BATCH_SIZE}  (梯度累积 x {ACCUM_STEPS})")
    print(f"  日志: {LOG_DIR}")
    print(f"  最优模型监控: {SAVE_BEST_BY}")

    # ---------- DataModule ----------
    dm = PTDataModule(
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
    )

    # 为了统计 z 的 mean/std（仅当需要）
    z_mean = None
    z_std = None
    if STANDARDIZE_TARGET:
        print("[R2] 统计训练集 z 的 mean/std ...")
        dm.setup(stage="fit")
        # 假设你的 PTDataset 暴露 all_data['z']（如无，可改为遍历 DataLoader 统计）
        z_cpu = dm.train_dataset.all_data["z"]
        z_mean = float(z_cpu.mean())
        z_std = float(z_cpu.std())
        print(f"[R2] z_mean={z_mean:.6f}  z_std={z_std:.6f}")

    # ---------- Model ----------
    model = CnnEncModelR2()
    # 注入 z 统计（模型可用或忽略）
    model.z_mean = z_mean
    model.z_std = z_std

    # ---------- Callbacks ----------
    ckpt_cb = ModelCheckpoint(
        dirpath=CKPT_DIR,
        filename="best_model-{epoch:02d}-{val_all/pearson:.4f}",
        monitor=SAVE_BEST_BY,
        mode="max",
        save_top_k=1,
        verbose=True
    )
    es_cb = EarlyStopping(
        monitor=SAVE_BEST_BY,
        patience=EARLY_STOP_PATIENCE,
        mode="max",
        verbose=True
    )
    lr_cb = LearningRateMonitor(logging_interval="epoch")
    tqdm_cb = SingleLineTQDM()
    json_cb = JSONMetricsLogger(METRICS_JSON)

    tb_logger = TensorBoardLogger(save_dir=LOG_DIR, name=EXP_NAME)

    # ---------- Trainer ----------
    trainer = pl.Trainer(
        accelerator=accelerator,
        devices=1,
        precision=PRECISION,
        max_epochs=MAX_EPOCHS,
        accumulate_grad_batches=ACCUM_STEPS,
        logger=tb_logger,
        callbacks=[ckpt_cb, es_cb, lr_cb, tqdm_cb, json_cb],
        gradient_clip_val=GRAD_CLIP_VAL,
        log_every_n_steps=50,
        enable_progress_bar=True,
        enable_model_summary=False,
        num_sanity_val_steps=2,
    )

    # ---------- Fit ----------
    print("\n[Trainer] 开始训练 ...")
    # 若上面未 setup('fit')（STANDARDIZE_TARGET=False），fit 会自动触发
    trainer.fit(model, datamodule=dm)

    print("\n[Trainer] 训练完成")
    print(f"  最优 ckpt: {ckpt_cb.best_model_path}")
    print(f"  最优指标({SAVE_BEST_BY}): {ckpt_cb.best_model_score}")

    # ---------- Test ----------
    print("\n[Trainer] 最终测试（使用最优 ckpt） ...")
    trainer.test(model=model, datamodule=dm, ckpt_path="best")

    print("\n--- 训练流程结束 ---")
    print(f"[Metrics JSON] {METRICS_JSON}")


if __name__ == "__main__":
    # 关闭 torch.compile（按 R2 建议；待曲线稳定后再考虑开启）
    if USE_TORCH_COMPILE:
        print("[警告] R2 建议先关闭 torch.compile；请在 conf.config 里设 USE_TORCH_COMPILE=False")
    main()
