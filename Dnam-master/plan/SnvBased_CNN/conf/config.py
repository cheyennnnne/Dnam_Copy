# /data/cy/2510/Dnam/plan/SnvBased_CNN/config.py
# -*- coding: utf-8 -*-

from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Literal, Optional


# -----------------------------
# 基础与路径
# -----------------------------

@dataclass
class Paths:
    # 数据集根目录（保持与现有数据一致）
    DATA_ROOT: Path = Path("/data/cy/2510/Dnam/dataset/pytorch")
    TRAIN_DIR: Path = field(default_factory=lambda: Paths.DATA_ROOT / "train")
    TEST_DIR: Path  = field(default_factory=lambda: Paths.DATA_ROOT / "test")

    # 实验输出根目录与本次实验名
    OUTPUT_ROOT: Path = Path("/data/cy/2510/Dnam/output")
    EXP_NAME: str = "SNV-CNN-R5"
    # 具体输出子目录
    CKPT_DIR: Path = field(init=False)
    LOG_DIR: Path  = field(init=False)

    def __post_init__(self):
        self.CKPT_DIR = self.OUTPUT_ROOT / self.EXP_NAME / "checkpoints"
        self.LOG_DIR  = self.OUTPUT_ROOT / self.EXP_NAME / "logs"
        # 创建目录（惰性由调用方触发）
        self.CKPT_DIR.mkdir(parents=True, exist_ok=True)
        self.LOG_DIR.mkdir(parents=True, exist_ok=True)


# -----------------------------
# 数据设置
# -----------------------------

@dataclass
class DataCfg:
    # 固定序列长度（赛事约定）
    SEQ_LEN: int = 20480

    # SNV 固定索引（按赛事定义）。为避免混淆，提供 1-based 常量并派生 0-based。
    # 若你的数据管道已经直接给出 snv_idx，可忽略这些常量。
    SNV_IDX_POS_1BASED: int = 10241
    SNV_IDX_NEG_1BASED: int = 10239
    @property
    def SNV_IDX_POS(self) -> int:
        return self.SNV_IDX_POS_1BASED - 1  # 0-based
    @property
    def SNV_IDX_NEG(self) -> int:
        return self.SNV_IDX_NEG_1BASED - 1  # 0-based

    # 验证 / 测试划分（遵循你之前设置）
    VAL_CHROMS: List[str]  = field(default_factory=lambda: ["chr20","chr21", "chr22"])
    TEST_CHROMS: List[str] = field(default_factory=lambda: ["chr20","chr21", "chr22"])

    # DataLoader
    BATCH_SIZE_TRAIN: int = 128
    BATCH_SIZE_VAL: int   = 128
    BATCH_SIZE_TEST: int  = 128
    NUM_WORKERS: int      = 4
    PIN_MEMORY: bool      = True
    PERSISTENT_WORKERS: bool = True
    SHUFFLE_TRAIN: bool = True
    DROP_LAST_TRAIN: bool = False

    # 归一化/标准化（如无必要，可保持 False）
    NORM_ONEHOT: bool = False  # 对 one-hot 不建议做中心化
    CLIP_GRAD_NORM: Optional[float] = 1.0  # None 表示不裁剪


# -----------------------------
# 模型设置（R5：Binary-Pulse + Radial-Attention）
# -----------------------------

@dataclass
class ModelCfg:
    # 输入通道构造
    USE_SOFT_DIFF: bool = True          # 开启软扩散差分 Δ_soft
    SOFT_RADIUS: int = 128              # 软扩散半径（三角/高斯）
    INCLUDE_ALT_IN_CONTEXT: bool = True # 上下文是否使用 ref+alt；若显存紧张可只用 ref
    INPUT_CHANNELS: int = 11            # 默认：ref(4)+alt(4)+d1(1)+dsoft(1)+center(1)=11

    # 近端塔（不降采样，高分辨）
    W_LOCAL: int = 1024                 # 裁剪窗口半径（±W）
    LOCAL_CH: int = 256                 # 近端通道数
    LOCAL_HDC_LAYERS: int = 4           # HDC 堆叠层数
    LOCAL_ASPP_RATES: List[int] = field(default_factory=lambda: [1, 2, 4, 8, 16])

    # 远端塔（空洞金字塔；可选轻下采样）
    GLOBAL_STRIDE: int = 20             # 0=不降采样；10/20 轻下采样
    GLOBAL_CH: int = 256
    GLOBAL_ASPP_RATES: List[int] = field(default_factory=lambda: [4, 8, 16, 32, 64])

    # 径向/条件编码
    RADIAL_EMB_DIM: int = 64            # 径向嵌入维度（|Δ|, signΔ）
    COND_DIM: int = 128                 # 条件向量（tss_dist + strand）维度

    # 融合与读出
    FUSION_HIDDEN: int = 256
    HEAD_MLP: List[int] = field(default_factory=lambda: [256, 128, 1])
    HEAD_DROPOUT: float = 0.10

    # TSS 距离分桶（对数分段；可按数据分布微调）
    TSS_BINS: List[int] = field(default_factory=lambda: [
        -65536, -16384, -4096, -1024, -256, -64, -16, 0,
         16,     64,     256,   1024, 4096, 16384, 65536
    ])


# -----------------------------
# 训练与日志
# -----------------------------

@dataclass
class TrainCfg:
    SEED: int = 3407

    # 优化
    LEARNING_RATE: float = 2e-4
    WEIGHT_DECAY: float = 1e-2
    BETAS: tuple[float, float] = (0.9, 0.999)

    # 学习率调度
    SCHEDULER: Literal["cosine", "onecycle"] = "cosine"
    WARMUP_EPOCHS: int = 2                 # cosine warmup（占比也可用 WARMUP_RATIO）
    MAX_EPOCHS: int = 20

    # 混合精度/编译
    PRECISION: Literal["32", "16-mixed", "bf16-mixed"] = "16-mixed"
    TORCH_COMPILE: bool = True
    COMPILE_MODE: Literal["default", "reduce-overhead", "max-autotune"] = "max-autotune"

    # 损失项
    LAMBDA_PEARSON: float = 0.10          # L = MSE + λ*(1-Pearson)
    USE_ANTI_SYMMETRY_LOSS: bool = False  # 初期关闭；后续可设 0.02~0.05

    # 监控指标与早停
    MONITOR: str = "val_all/pearson"
    MONITOR_MODE: Literal["min", "max"] = "max"
    EARLYSTOP_PATIENCE: int = 8
    CKPT_SAVE_TOP_K: int = 1

    # 日志频率
    LOG_EVERY_N_STEPS: int = 50


# -----------------------------
# 汇总 CFG
# -----------------------------

@dataclass
class Cfg:
    PATHS: Paths = field(default_factory=Paths)
    DATA: DataCfg = field(default_factory=DataCfg)
    MODEL: ModelCfg = field(default_factory=ModelCfg)
    TRAIN: TrainCfg = field(default_factory=TrainCfg)


# 全局配置对象，供其他脚本直接导入使用
CFG = Cfg()


# -----------------------------
# 便捷函数（可选）
# -----------------------------

def print_cfg_summary():
    """简明打印关键配置，便于启动时核对。"""
    from pprint import pprint
    print("\n=== CONFIG SUMMARY (SNV-CNN-R5) ===")
    print("[PATHS]")
    pprint({
        "DATA_ROOT": str(CFG.PATHS.DATA_ROOT),
        "TRAIN_DIR": str(CFG.PATHS.TRAIN_DIR),
        "TEST_DIR":  str(CFG.PATHS.TEST_DIR),
        "OUTPUT_ROOT": str(CFG.PATHS.OUTPUT_ROOT),
        "EXP_NAME": CFG.PATHS.EXP_NAME,
        "CKPT_DIR": str(CFG.PATHS.CKPT_DIR),
        "LOG_DIR":  str(CFG.PATHS.LOG_DIR),
    })
    print("\n[DATA]")
    pprint({
        "SEQ_LEN": CFG.DATA.SEQ_LEN,
        "VAL_CHROMS": CFG.DATA.VAL_CHROMS,
        "TEST_CHROMS": CFG.DATA.TEST_CHROMS,
        "BATCH_SIZE_TRAIN": CFG.DATA.BATCH_SIZE_TRAIN,
        "BATCH_SIZE_VAL": CFG.DATA.BATCH_SIZE_VAL,
        "BATCH_SIZE_TEST": CFG.DATA.BATCH_SIZE_TEST,
    })
    print("\n[MODEL]")
    pprint({
        "INPUT_CHANNELS": CFG.MODEL.INPUT_CHANNELS,
        "USE_SOFT_DIFF": CFG.MODEL.USE_SOFT_DIFF,
        "SOFT_RADIUS": CFG.MODEL.SOFT_RADIUS,
        "W_LOCAL": CFG.MODEL.W_LOCAL,
        "GLOBAL_STRIDE": CFG.MODEL.GLOBAL_STRIDE,
        "LOCAL_ASPP_RATES": CFG.MODEL.LOCAL_ASPP_RATES,
        "GLOBAL_ASPP_RATES": CFG.MODEL.GLOBAL_ASPP_RATES,
    })
    print("\n[TRAIN]")
    pprint({
        "LR": CFG.TRAIN.LEARNING_RATE,
        "WD": CFG.TRAIN.WEIGHT_DECAY,
        "SCHEDULER": CFG.TRAIN.SCHEDULER,
        "MAX_EPOCHS": CFG.TRAIN.MAX_EPOCHS,
        "PRECISION": CFG.TRAIN.PRECISION,
        "TORCH_COMPILE": CFG.TRAIN.TORCH_COMPILE,
        "LAMBDA_PEARSON": CFG.TRAIN.LAMBDA_PEARSON,
        "MONITOR": f"{CFG.TRAIN.MONITOR}({CFG.TRAIN.MONITOR_MODE})",
    })
    print("====================================\n")


if __name__ == "__main__":
    print_cfg_summary()
