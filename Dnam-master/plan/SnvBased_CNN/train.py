#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import warnings
import inspect
from datetime import datetime
from pathlib import Path  # <--- 新增导入

import torch
import torch._dynamo
import pytorch_lightning as pl
from pytorch_lightning.callbacks import (
    ModelCheckpoint, EarlyStopping, LearningRateMonitor, TQDMProgressBar
)

# ---- 让 torch.compile 对整数状态更宽容，减少无谓重编译
torch._dynamo.config.allow_unspec_int_on_nn_module = True
torch._dynamo.config.recompile_limit = 128

# ---- TF32（A100/4090 等架构加速 matmul/conv）
try:
    torch.set_float32_matmul_precision("high")
except Exception:
    pass

# ====== 本工程内导入 ======
# 与 model.py 保持一致：model 通过单个 cfg 驱动
from model.model import SNV_CNN_Lit
from data.dataloader import PTDataModule

# 关键：与 model.py 同源的配置对象（属性式访问）
from plan.SnvBased_CNN.conf.config import CFG


def _pretty(d):
    """
    修改后的 _pretty 函数，用于正确序列化 Path 对象。
    """
    def default_serializer(o):
        """ 自定义序列化函数 """
        if isinstance(o, Path):
            # 如果是 Path 对象，将其转换为字符串
            return str(o)
        # 如果是其他无法序列化的类型，抛出标准错误
        raise TypeError(f'Object of type {o.__class__.__name__} is not JSON serializable')

    return json.dumps(
        d,
        ensure_ascii=False,
        indent=1,
        # default 会在 json 无法序列化时被调用
        default=default_serializer
    )


def _cfg_summary():
    """将常用字段组织成和你之前输出一致的结构，便于核对。"""
    try:
        d = {
            "PATHS": {
                "DATA_ROOT": getattr(CFG.PATHS, "DATA_ROOT", None),
                "TRAIN_DIR": getattr(CFG.PATHS, "TRAIN_DIR", None),
                "TEST_DIR": getattr(CFG.PATHS, "TEST_DIR", None),
                "OUTPUT_ROOT": getattr(CFG.PATHS, "OUTPUT_ROOT", None),
                "EXP_NAME": getattr(CFG.PATHS, "EXP_NAME", None),
                "LOG_DIR": getattr(CFG.PATHS, "LOG_DIR", None),
                "CKPT_DIR": getattr(CFG.PATHS, "CKPT_DIR", None),
            },
            "DATA": {
                "SEQ_LEN": getattr(CFG.DATA, "SEQ_LEN", None),
                "INPUT_CHANNELS": getattr(CFG.MODEL, "INPUT_CHANNELS", None),
                "BATCH_SIZE_TRAIN": getattr(CFG.DATA, "BATCH_SIZE_TRAIN", None),
                "BATCH_SIZE_VAL": getattr(CFG.DATA, "BATCH_SIZE_VAL", None),
                "BATCH_SIZE_TEST": getattr(CFG.DATA, "BATCH_SIZE_TEST", None),
                "NUM_WORKERS": getattr(CFG.DATA, "NUM_WORKERS", None),
                "PIN_MEMORY": getattr(CFG.DATA, "PIN_MEMORY", None),
                "PERSISTENT_WORKERS": getattr(CFG.DATA, "PERSISTENT_WORKERS", None),
                "DROP_LAST_TRAIN": getattr(CFG.DATA, "DROP_LAST_TRAIN", None),
                "SHUFFLE_TRAIN": getattr(CFG.DATA, "SHUFFLE_TRAIN", None),
                "NORM_ONEHOT": getattr(CFG.DATA, "NORM_ONEHOT", None),
                "SNV_IDX_POS": getattr(CFG.DATA, "SNV_IDX_POS", None),
                "SNV_IDX_NEG": getattr(CFG.DATA, "SNV_IDX_NEG", None),
                "SNV_IDX_POS_1BASED": getattr(CFG.DATA, "SNV_IDX_POS_1BASED", None),
                "SNV_IDX_NEG_1BASED": getattr(CFG.DATA, "SNV_IDX_NEG_1BASED", None),
                "VAL_CHROMS": getattr(CFG.DATA, "VAL_CHROMS", None),
                "TEST_CHROMS": getattr(CFG.DATA, "TEST_CHROMS", None),
            },
            "MODEL": {
                "INPUT_CHANNELS": getattr(CFG.MODEL, "INPUT_CHANNELS", None),
                "INCLUDE_ALT_IN_CONTEXT": getattr(CFG.MODEL, "INCLUDE_ALT_IN_CONTEXT", None),
                "USE_SOFT_DIFF": getattr(CFG.MODEL, "USE_SOFT_DIFF", None),
                "RADIAL_EMB_DIM": getattr(CFG.MODEL, "RADIAL_EMB_DIM", None),
                "COND_DIM": getattr(CFG.MODEL, "COND_DIM", None),
                "LOCAL_CH": getattr(CFG.MODEL, "LOCAL_CH", None),
                "LOCAL_HDC_LAYERS": getattr(CFG.MODEL, "LOCAL_HDC_LAYERS", None),
                "LOCAL_ASPP_RATES": getattr(CFG.MODEL, "LOCAL_ASPP_RATES", None),
                "GLOBAL_CH": getattr(CFG.MODEL, "GLOBAL_CH", None),
                "GLOBAL_STRIDE": getattr(CFG.MODEL, "GLOBAL_STRIDE", None),
                "GLOBAL_ASPP_RATES": getattr(CFG.MODEL, "GLOBAL_ASPP_RATES", None),
                "W_LOCAL": getattr(CFG.MODEL, "W_LOCAL", None),
                "FUSION_HIDDEN": getattr(CFG.MODEL, "FUSION_HIDDEN", None),
                "HEAD_MLP": getattr(CFG.MODEL, "HEAD_MLP", None),
                "HEAD_DROPOUT": getattr(CFG.MODEL, "HEAD_DROPOUT", None),
                "TSS_BINS": getattr(CFG.MODEL, "TSS_BINS", None),
                "SOFT_RADIUS": getattr(CFG.MODEL, "SOFT_RADIUS", None),
            },
            "TRAIN": {
                "SEED": getattr(CFG.TRAIN, "SEED", None),
                "LEARNING_RATE": getattr(CFG.TRAIN, "LEARNING_RATE", None),
                "WEIGHT_DECAY": getattr(CFG.TRAIN, "WEIGHT_DECAY", None),
                "BETAS": getattr(CFG.TRAIN, "BETAS", None),
                "SCHEDULER": getattr(CFG.TRAIN, "SCHEDULER", None),
                "WARMUP_EPOCHS": getattr(CFG.TRAIN, "WARMUP_EPOCHS", None),
                "MAX_EPOCHS": getattr(CFG.TRAIN, "MAX_EPOCHS", None),
                "PRECISION": getattr(CFG.TRAIN, "PRECISION", None),
                "LOG_EVERY_N_STEPS": getattr(CFG.TRAIN, "LOG_EVERY_N_STEPS", None),
                "CKPT_SAVE_TOP_K": getattr(CFG.TRAIN, "CKPT_SAVE_TOP_K", None),
                "MONITOR": getattr(CFG.TRAIN, "MONITOR", None),
                "MONITOR_MODE": getattr(CFG.TRAIN, "MONITOR_MODE", None),
                "EARLYSTOP_PATIENCE": getattr(CFG.TRAIN, "EARLYSTOP_PATIENCE", None),
                "CLIP_GRAD_NORM": getattr(CFG.TRAIN, "CLIP_GRAD_NORM", None),
                "TORCH_COMPILE": getattr(CFG.TRAIN, "TORCH_COMPILE", None),
                "COMPILE_MODE": getattr(CFG.TRAIN, "COMPILE_MODE", None),
                "LAMBDA_PEARSON": getattr(CFG.TRAIN, "LAMBDA_PEARSON", None),
                "USE_ANTI_SYMMETRY_LOSS": getattr(CFG.TRAIN, "USE_ANTI_SYMMETRY_LOSS", None),
            }
        }
    except Exception:
        d = {}
    return d


def build_callbacks():
    ckpt_cb = ModelCheckpoint(
        dirpath=getattr(CFG.PATHS, "CKPT_DIR", None),
        filename="{epoch}-{val_all_pearson:.5f}",
        monitor=getattr(CFG.TRAIN, "MONITOR", "val_all/pearson"),
        mode=getattr(CFG.TRAIN, "MONITOR_MODE", "max"),
        save_top_k=getattr(CFG.TRAIN, "CKPT_SAVE_TOP_K", 1),
        save_last=True,
        auto_insert_metric_name=False,
    )
    es_cb = EarlyStopping(
        monitor=getattr(CFG.TRAIN, "MONITOR", "val_all/pearson"),
        patience=getattr(CFG.TRAIN, "EARLYSTOP_PATIENCE", 8),
        mode=getattr(CFG.TRAIN, "MONITOR_MODE", "max")
    )
    lr_cb = LearningRateMonitor(logging_interval="step")
    pbar = TQDMProgressBar(refresh_rate=1)
    return [ckpt_cb, es_cb, lr_cb, pbar]


def main():
    # 目录就绪
    os.makedirs(getattr(CFG.PATHS, "LOG_DIR", "./logs"), exist_ok=True)
    os.makedirs(getattr(CFG.PATHS, "CKPT_DIR", "./checkpoints"), exist_ok=True)

    # 配置摘要
    print("\n=== CONFIG SUMMARY (SNV-CNN-R5) ===")
    S = _cfg_summary()
    print("[PATHS]\n" + _pretty(S.get("PATHS", {})))
    print("\n[DATA]\n" + _pretty(S.get("DATA", {})))
    print("\n[MODEL]\n" + _pretty(S.get("MODEL", {})))
    print("\n[TRAIN]\n" + _pretty(S.get("TRAIN", {})))
    print("====================================\n")

    # 随机种子
    pl.seed_everything(getattr(CFG.TRAIN, "SEED", 3407), workers=True)

    # -------- DataModule：自动匹配入参 --------
    dm_kwargs_full = {
        # 路径相关：两套都准备，签名支持哪个就用哪个
        "data_root": getattr(CFG.PATHS, "DATA_ROOT", None),
        "train_dir": getattr(CFG.PATHS, "TRAIN_DIR", None),
        "val_dir": getattr(CFG.PATHS, "TEST_DIR", None),   # 你的数据按染色体划分，val/test 同根时仅用 chroms 区分即可
        "test_dir": getattr(CFG.PATHS, "TEST_DIR", None),

        # Data 超参
        "seq_len": getattr(CFG.DATA, "SEQ_LEN", None),
        "batch_size_train": getattr(CFG.DATA, "BATCH_SIZE_TRAIN", 4),
        "batch_size_val": getattr(CFG.DATA, "BATCH_SIZE_VAL", 8),
        "batch_size_test": getattr(CFG.DATA, "BATCH_SIZE_TEST", 8),
        "num_workers": getattr(CFG.DATA, "NUM_WORKERS", 4),
        "pin_memory": getattr(CFG.DATA, "PIN_MEMORY", True),
        "persistent_workers": (
            getattr(CFG.DATA, "NUM_WORKERS", 0) > 0 and
            getattr(CFG.DATA, "PERSISTENT_WORKERS", True)
        ),
        "shuffle_train": getattr(CFG.DATA, "SHUFFLE_TRAIN", True),
        "drop_last_train": getattr(CFG.DATA, "DROP_LAST_TRAIN", False),
        "norm_onehot": getattr(CFG.DATA, "NORM_ONEHOT", False),

        # 任务相关
        "include_alt": getattr(CFG.MODEL, "INCLUDE_ALT_IN_CONTEXT", True),
        "soft_diff": getattr(CFG.MODEL, "USE_SOFT_DIFF", True),
        "snv_idx_pos": getattr(CFG.DATA, "SNV_IDX_POS", None),
        "snv_idx_neg": getattr(CFG.DATA, "SNV_IDX_NEG", None),
        "val_chroms": getattr(CFG.DATA, "VAL_CHROMS", None),
        "test_chroms": getattr(CFG.DATA, "TEST_CHROMS", None),
    }
    # 过滤掉 None 值，避免把缺省参数硬塞进去
    dm_kwargs_full = {k: v for k, v in dm_kwargs_full.items() if v is not None}

    # 只保留 DataModule 支持的入参，避免 unexpected keyword argument
    dm_sig = inspect.signature(PTDataModule.__init__)
    dm_kwargs = {k: v for k, v in dm_kwargs_full.items() if k in dm_sig.parameters}

    # 安全兜底：如果签名里既没有 train_dir/val_dir/test_dir，也没有 data_root，则显式补一个 data_root
    if not any(p in dm_kwargs for p in ("data_root", "train_dir", "val_dir", "test_dir")):
        if getattr(CFG.PATHS, "DATA_ROOT", None) is not None and "data_root" in dm_sig.parameters:
            dm_kwargs["data_root"] = CFG.PATHS.DATA_ROOT

    print(f"[DataModule] 使用的入参：{sorted(list(dm_kwargs.keys()))}")
    dm = PTDataModule(**dm_kwargs)

    # -------- 模型：与 model.py 对齐（仅传 cfg）--------
    model = SNV_CNN_Lit(CFG)

    # 可选：训练阶段手写指标，减少 metrics 进入编译图
    if hasattr(model, "use_manual_metrics_in_train"):
        model.use_manual_metrics_in_train = True

    # ---- torch.compile（按配置开关）
    if getattr(CFG.TRAIN, "TORCH_COMPILE", False):
        try:
            model = torch.compile(model, mode=getattr(CFG.TRAIN, "COMPILE_MODE", "max-autotune"))
            print(f"[Compile] torch.compile(mode='{getattr(CFG.TRAIN, 'COMPILE_MODE', 'max-autotune')}') 成功。")
        except Exception as e:
            warnings.warn(f"[Compile] 失败，回退到 eager：{e}")

    # -------- Callbacks & Trainer --------
    callbacks = build_callbacks()
    trainer = pl.Trainer(
        default_root_dir=getattr(CFG.PATHS, "OUTPUT_ROOT", "./output"),
        max_epochs=getattr(CFG.TRAIN, "MAX_EPOCHS", 20),
        precision=getattr(CFG.TRAIN, "PRECISION", "16-mixed"),
        logger=True,
        enable_checkpointing=True,
        log_every_n_steps=getattr(CFG.TRAIN, "LOG_EVERY_N_STEPS", 50),
        callbacks=callbacks,
        gradient_clip_val=getattr(CFG.TRAIN, "CLIP_GRAD_NORM", 0.0) or 0.0,
        gradient_clip_algorithm="norm",
        deterministic=False,
        benchmark=True,
    )

    print(f"--- [Trainer-{getattr(CFG.PATHS, 'EXP_NAME', 'Exp')}] 开始训练 ---")
    trainer.fit(model, datamodule=dm)

    print("\n--- 验证集评估 ---")
    trainer.validate(model, datamodule=dm, ckpt_path="best")

    print("\n--- 测试集评估 ---")
    trainer.test(model, datamodule=dm, ckpt_path="best")


if __name__ == "__main__":
    main()