# -*- coding: utf-8 -*-
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Literal, Optional

@dataclass
class Paths:
    DATA_ROOT: Path = Path("/data/cy/2510/Dnam/dataset/pytorch")
    TRAIN_DIR: Path = field(default_factory=lambda: Paths.DATA_ROOT / "train")
    TEST_DIR: Path  = field(default_factory=lambda: Paths.DATA_ROOT / "test")
    OUTPUT_ROOT: Path = Path("/data/cy/2510/Dnam/output")
    EXP_NAME: str = "SNV-CNN-R5-PureTorch"
    CKPT_DIR: Path = field(init=False)
    LOG_DIR: Path  = field(init=False)
    def __post_init__(self):
        self.CKPT_DIR = self.OUTPUT_ROOT / self.EXP_NAME / "checkpoints"
        self.LOG_DIR  = self.OUTPUT_ROOT / self.EXP_NAME / "logs"
        self.CKPT_DIR.mkdir(parents=True, exist_ok=True)
        self.LOG_DIR.mkdir(parents=True, exist_ok=True)

@dataclass
class DataCfg:
    SEQ_LEN: int = 20480
    SNV_IDX_POS_1BASED: int = 10241
    SNV_IDX_NEG_1BASED: int = 10239
    @property
    def SNV_IDX_POS(self) -> int: return self.SNV_IDX_POS_1BASED - 1
    @property
    def SNV_IDX_NEG(self) -> int: return self.SNV_IDX_NEG_1BASED - 1
    VAL_CHROMS: List[str]  = field(default_factory=lambda: ["chr20","chr21", "chr22"])
    TEST_CHROMS: List[str] = field(default_factory=lambda: ["chr20", "chr21","chr22"])

    BATCH_SIZE_TRAIN: int = 128
    BATCH_SIZE_VAL: int   = 128
    BATCH_SIZE_TEST: int  = 128
    NUM_WORKERS: Optional[int] = None  # None -> use 80% CPU cores
    PIN_MEMORY: bool      = True
    PERSISTENT_WORKERS: bool = True
    SHUFFLE_TRAIN: bool = True
    DROP_LAST_TRAIN: bool = False

    NORM_ONEHOT: bool = False
    CLIP_GRAD_NORM: Optional[float] = 1.0

@dataclass
class ModelCfg:
    USE_SOFT_DIFF: bool = True
    SOFT_RADIUS: int = 128
    INCLUDE_ALT_IN_CONTEXT: bool = True
    INPUT_CHANNELS: int = 11
    W_LOCAL: int = 1024
    LOCAL_CH: int = 256
    LOCAL_HDC_LAYERS: int = 4
    LOCAL_ASPP_RATES: List[int] = field(default_factory=lambda: [1,2,4,8,16])
    GLOBAL_STRIDE: int = 20
    GLOBAL_CH: int = 256
    GLOBAL_ASPP_RATES: List[int] = field(default_factory=lambda: [4,8,16,32,64])
    RADIAL_EMB_DIM: int = 64
    COND_DIM: int = 128
    FUSION_HIDDEN: int = 256
    HEAD_MLP: List[int] = field(default_factory=lambda: [256,128,1])
    HEAD_DROPOUT: float = 0.10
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
    SCHEDULER: Literal["cosine", "onecycle"] = "cosine"
    WARMUP_EPOCHS: int = 2
    MAX_EPOCHS: int = 50
    PRECISION: Literal["32", "16-mixed", "bf16-mixed"] = "bf16-mixed"
    TORCH_COMPILE: bool = False
    COMPILE_MODE: Literal["default", "reduce-overhead", "max-autotune"] = "max-autotune"
    LAMBDA_PEARSON: float = 0.10
    USE_ANTI_SYMMETRY_LOSS: bool = False
    MONITOR: str = "val_all/pearson"
    MONITOR_MODE: Literal["min","max"] = "max"
    EARLYSTOP_PATIENCE: int = 8
    CKPT_SAVE_TOP_K: int = 1
    LOG_EVERY_N_STEPS: int = 50

@dataclass
class Cfg:
    PATHS: Paths = field(default_factory=Paths)
    DATA: DataCfg = field(default_factory=DataCfg)
    MODEL: ModelCfg = field(default_factory=ModelCfg)
    TRAIN: TrainCfg = field(default_factory=TrainCfg)

CFG = Cfg()

def print_cfg_summary():
    from pprint import pprint
    print("\n=== CONFIG SUMMARY (SNV-CNN-R5 PureTorch) ===")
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
        "SNV_IDX_POS_1BASED": CFG.DATA.SNV_IDX_POS_1BASED,
        "SNV_IDX_NEG_1BASED": CFG.DATA.SNV_IDX_NEG_1BASED,
    })
    print("\n[MODEL]"); pprint({
        "INPUT_CHANNELS": CFG.MODEL.INPUT_CHANNELS,
        "INCLUDE_ALT_IN_CONTEXT": CFG.MODEL.INCLUDE_ALT_IN_CONTEXT,
        "USE_SOFT_DIFF": CFG.MODEL.USE_SOFT_DIFF,
        "RADIAL_EMB_DIM": CFG.MODEL.RADIAL_EMB_DIM,
        "COND_DIM": CFG.MODEL.COND_DIM,
        "LOCAL_CH": CFG.MODEL.LOCAL_CH,
        "LOCAL_HDC_LAYERS": CFG.MODEL.LOCAL_HDC_LAYERS,
        "LOCAL_ASPP_RATES": CFG.MODEL.LOCAL_ASPP_RATES,
        "GLOBAL_CH": CFG.MODEL.GLOBAL_CH,
        "GLOBAL_STRIDE": CFG.MODEL.GLOBAL_STRIDE,
        "GLOBAL_ASPP_RATES": CFG.MODEL.GLOBAL_ASPP_RATES,
        "W_LOCAL": CFG.MODEL.W_LOCAL,
        "FUSION_HIDDEN": CFG.MODEL.FUSION_HIDDEN,
        "HEAD_MLP": CFG.MODEL.HEAD_MLP,
        "HEAD_DROPOUT": CFG.MODEL.HEAD_DROPOUT,
        "TSS_BINS": CFG.MODEL.TSS_BINS,
        "SOFT_RADIUS": CFG.MODEL.SOFT_RADIUS,
    })
    print("\n[TRAIN]"); pprint({
        "SEED": CFG.TRAIN.SEED,
        "LEARNING_RATE": CFG.TRAIN.LEARNING_RATE,
        "WEIGHT_DECAY": CFG.TRAIN.WEIGHT_DECAY,
        "BETAS": CFG.TRAIN.BETAS,
        "SCHEDULER": CFG.TRAIN.SCHEDULER,
        "WARMUP_EPOCHS": CFG.TRAIN.WARMUP_EPOCHS,
        "MAX_EPOCHS": CFG.TRAIN.MAX_EPOCHS,
        "PRECISION": CFG.TRAIN.PRECISION,
        "TORCH_COMPILE": CFG.TRAIN.TORCH_COMPILE,
        "COMPILE_MODE": CFG.TRAIN.COMPILE_MODE,
        "LAMBDA_PEARSON": CFG.TRAIN.LAMBDA_PEARSON,
        "EARLYSTOP_PATIENCE": CFG.TRAIN.EARLYSTOP_PATIENCE,
    })
    print("=============================================\n")
