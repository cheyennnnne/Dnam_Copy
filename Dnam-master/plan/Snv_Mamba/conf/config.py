# -*- coding: utf-8 -*-
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Literal, Optional
import os

# -----------------------------
# 目录在 import 时自动创建
# -----------------------------

@dataclass
class Paths:
    DATA_ROOT: Path = Path("/data/cy/2510/Dnam/dataset/pytorch")
    TRAIN_DIR: Path = field(default_factory=lambda: Paths.DATA_ROOT / "train")
    TEST_DIR:  Path = field(default_factory=lambda: Paths.DATA_ROOT / "test")
    OUTPUT_ROOT: Path = Path("/data/cy/2510/Dnam/output")
    EXP_NAME: str = "SNV-Mamba-R1-PureTorch"
    CKPT_DIR: Path = field(init=False)
    LOG_DIR:  Path = field(init=False)
    def __post_init__(self):
        self.CKPT_DIR = self.OUTPUT_ROOT / self.EXP_NAME / "checkpoints"
        self.LOG_DIR  = self.OUTPUT_ROOT / self.EXP_NAME / "logs"
        os.makedirs(self.CKPT_DIR, exist_ok=True)
        os.makedirs(self.LOG_DIR,  exist_ok=True)

@dataclass
class DataCfg:
    SEQ_LEN: int = 20480
    # 比赛约定的 SNV 基准位置（0-based）
    SNV_IDX_POS_1BASED: int = 10241
    SNV_IDX_NEG_1BASED: int = 10239
    @property
    def SNV_IDX_POS(self) -> int: return self.SNV_IDX_POS_1BASED - 1
    @property
    def SNV_IDX_NEG(self) -> int: return self.SNV_IDX_NEG_1BASED - 1

    VAL_CHROMS: List[str]  = field(default_factory=lambda: ["chr20", "chr21", "chr22"])
    TEST_CHROMS: List[str] = field(default_factory=lambda: ["chr20", "chr21", "chr22"])

    BATCH_SIZE_TRAIN: int = 128
    BATCH_SIZE_VAL: int   = 128
    BATCH_SIZE_TEST: int  = 128
    NUM_WORKERS: Optional[int] = None   # None -> 80% CPU 核
    PIN_MEMORY: bool      = True
    PERSISTENT_WORKERS: bool = True
    SHUFFLE_TRAIN: bool = True
    DROP_LAST_TRAIN: bool = False

    NORM_ONEHOT: bool = False   # 与原版对齐
    CLIP_GRAD_NORM: Optional[float] = 1.0

@dataclass
class ModelCfg:
    # 输入 11 通道：ref(4)+alt(4)+d1(1)+dsoft(1)+center(1)
    INCLUDE_ALT_IN_CONTEXT: bool = True
    USE_SOFT_DIFF: bool = True
    SOFT_RADIUS: int = 128
    INPUT_CHANNELS: int = 11

    # Mamba 主干
    D_MODEL: int = 256
    N_LAYERS_LOCAL: int = 4      # 近端局部栈
    N_LAYERS_GLOBAL: int = 4     # 全局低频栈
    DROPOUT: float = 0.1
    GLOBAL_STRIDE: int = 20      # 远端轻降采样，保持 O(L/stride)

    # 条件与读出
    RADIAL_EMB_DIM: int = 64
    COND_DIM: int = 128
    FUSION_HIDDEN: int = 256
    HEAD_MLP: List[int] = field(default_factory=lambda: [256, 128, 1])
    HEAD_DROPOUT: float = 0.10
    W_LOCAL: int = 1024
    TSS_BINS: List[int] = field(default_factory=lambda: [
        -65536, -16384, -4096, -1024, -256, -64, -16, 0,
         16, 64, 256, 1024, 4096, 16384, 65536
    ])

@dataclass
class TrainCfg:
    SEED: int = 3407
    LEARNING_RATE: float = 5e-4
    WEIGHT_DECAY: float = 1e-2
    BETAS: tuple[float, float] = (0.9, 0.999)

    MAX_EPOCHS: int = 50
    WARMUP_EPOCHS: int = 2

    # 训练精度策略：默认 CUDA + bf16 混合
    USE_CUDA: bool = True
    USE_BF16: bool = True
    TORCH_COMPILE: bool = False
    COMPILE_MODE: Literal["default", "reduce-overhead", "max-autotune"] = "max-autotune"

    EARLYSTOP_PATIENCE: int = 8
    MONITOR: str = "val/pearson"
    MONITOR_MODE: Literal["min","max"] = "max"

    SAVE_EVERY_EPOCH: bool = False   # 可选：按需保存

@dataclass
class Cfg:
    PATHS: Paths = field(default_factory=Paths)
    DATA: DataCfg = field(default_factory=DataCfg)
    MODEL: ModelCfg = field(default_factory=ModelCfg)
    TRAIN: TrainCfg = field(default_factory=TrainCfg)

CFG = Cfg()

def print_cfg_summary():
    from pprint import pprint
    print("\n=== CONFIG SUMMARY (SNV-Mamba R1 PureTorch) ===")
    print("[PATHS]"); pprint({
        "DATA_ROOT": str(CFG.PATHS.DATA_ROOT),
        "TRAIN_DIR": str(CFG.PATHS.TRAIN_DIR),
        "TEST_DIR":  str(CFG.PATHS.TEST_DIR),
        "OUTPUT_ROOT": str(CFG.PATHS.OUTPUT_ROOT),
        "EXP_NAME": CFG.PATHS.EXP_NAME,
        "CKPT_DIR": str(CFG.PATHS.CKPT_DIR),
        "LOG_DIR":  str(CFG.PATHS.LOG_DIR),
    })
    print("\n[DATA]"); pprint({
        "SEQ_LEN": CFG.DATA.SEQ_LEN,
        "VAL_CHROMS": CFG.DATA.VAL_CHROMS,
        "TEST_CHROMS": CFG.DATA.TEST_CHROMS,
        "BATCH_SIZE_TRAIN": CFG.DATA.BATCH_SIZE_TRAIN,
        "BATCH_SIZE_VAL": CFG.DATA.BATCH_SIZE_VAL,
        "BATCH_SIZE_TEST": CFG.DATA.BATCH_SIZE_TEST,
        "NUM_WORKERS": CFG.DATA.NUM_WORKERS,
        "PIN_MEMORY": CFG.DATA.PIN_MEMORY,
        "PERSISTENT_WORKERS": CFG.DATA.PERSISTENT_WORKERS,
        "DROP_LAST_TRAIN": CFG.DATA.DROP_LAST_TRAIN,
        "SHUFFLE_TRAIN": CFG.DATA.SHUFFLE_TRAIN,
        "NORM_ONEHOT": CFG.DATA.NORM_ONEHOT,
        "SNV_IDX_POS": CFG.DATA.SNV_IDX_POS,
        "SNV_IDX_NEG": CFG.DATA.SNV_IDX_NEG,
    })
    print("\n[MODEL]"); pprint({
        "INPUT_CHANNELS": CFG.MODEL.INPUT_CHANNELS,
        "INCLUDE_ALT_IN_CONTEXT": CFG.MODEL.INCLUDE_ALT_IN_CONTEXT,
        "USE_SOFT_DIFF": CFG.MODEL.USE_SOFT_DIFF,
        "RADIAL_EMB_DIM": CFG.MODEL.RADIAL_EMB_DIM,
        "COND_DIM": CFG.MODEL.COND_DIM,
        "D_MODEL": CFG.MODEL.D_MODEL,
        "N_LAYERS_LOCAL": CFG.MODEL.N_LAYERS_LOCAL,
        "N_LAYERS_GLOBAL": CFG.MODEL.N_LAYERS_GLOBAL,
        "GLOBAL_STRIDE": CFG.MODEL.GLOBAL_STRIDE,
        "W_LOCAL": CFG.MODEL.W_LOCAL,
        "FUSION_HIDDEN": CFG.MODEL.FUSION_HIDDEN,
    })
    print("\n[TRAIN]"); pprint({
        "MAX_EPOCHS": CFG.TRAIN.MAX_EPOCHS,
        "USE_CUDA": CFG.TRAIN.USE_CUDA,
        "USE_BF16": CFG.TRAIN.USE_BF16,
        "LR": CFG.TRAIN.LEARNING_RATE,
        "WD": CFG.TRAIN.WEIGHT_DECAY,
        "EARLYSTOP_PATIENCE": CFG.TRAIN.EARLYSTOP_PATIENCE,
    })
