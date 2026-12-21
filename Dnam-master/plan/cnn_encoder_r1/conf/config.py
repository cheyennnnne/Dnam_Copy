#!/usr/bin/env python
# -*- coding: utf-8-sig -*-

"""
Nov2_CNN-Enc 模型项目的全局配置文件
(R1 修改版)
改动:
- R1.1: 修正 SNV 索引为 0-based (10240 / 10238)
- R1.3: 调整差分放大系数 (Alpha=6.0, Beta=0.15)
- R1.2: 新增掩码锐化系数 (GAMMA_MASK_SHARPEN)
- R1.7: 调整学习率 (2.5e-4) 和调度器 (新增 Warmup)
- R1.8: 新增开关暂时关闭 torch.compile
- 实验名: 更改为 "CNN-Enc-R1" 以分离日志
"""

import torch
import os
import multiprocessing

# --- 1. 关键路径设置 (保持不变) ---
# 路径逻辑是健壮的，会自动适应新的 'plan/cnn_encoder_r1' 目录
CONF_FILE_PATH = os.path.abspath(__file__)
CONF_DIR = os.path.dirname(CONF_FILE_PATH)
PROJECT_ROOT = os.path.dirname(CONF_DIR) # (将指向 .../plan/cnn_encoder_r1)
REPO_ROOT = os.path.abspath(os.path.join(PROJECT_ROOT, "../../")) # (仍将指向 .../Dnam)
print(f"[Config-R1] REPO_ROOT: {REPO_ROOT}")
print(f"[Config-R1] PROJECT_ROOT: {PROJECT_ROOT}")

# --- 路径定义 ---
# 数据路径 (共享 V1 的数据)
DATA_DIR = os.path.join(REPO_ROOT, "dataset", "pytorch")
TRAIN_DIR = os.path.join(DATA_DIR, "train")
TEST_DIR = os.path.join(DATA_DIR, "test")

# 输出路径 (R1 修改：使用新实验名)
OUTPUT_DIR = os.path.join(REPO_ROOT, "output")
EXP_NAME = "CNN-Enc-R1" # (R1 修改)
CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, EXP_NAME, "checkpoints")
LOG_DIR = os.path.join(OUTPUT_DIR, EXP_NAME, "logs")

# 自动创建缺失目录
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)


# --- 2. 数据集定义 (保持不变) ---
TRAIN_CHROMOSOMES = [f"chr{i}" for i in range(1, 20)] # chr1..19
TEST_CHROMOSOMES = ["chr20", "chr21", "chr22"]


# --- 3. 关键特征参数 (R1.1 修改) ---
SEQ_LENGTH = 20480

# (R1.1 修改：修正为 0-based 索引)
# 原始 V1 (1-based): 10241 / 10239
# 赛题中心点 (L=20480) 0-based 应为 10239.5
# 0-based 索引 (10240 对应 1-based 的 10241; 10238 对应 1-based 的 10239)
SNV_IDX_POSITIVE_STRAND = 10240 # (R1.1 修改)
SNV_IDX_NEGATIVE_STRAND = 10238 # (R1.1 修改)

SNV_MASK_RADII = [4, 16, 64]
TSS_DIST_BINS = [-float('inf'), -4096, -1024, -256, -64, -16, 0, 16, 64, 256, 1024, 4096, float('inf')]
POS_REL_BINS = [-float('inf'), -4096, -2048, -1024, -512, -256, -128, -64, -32, -8, -2, 0, 2, 8, 32, 64, 128, 256, 512, 1024, 2048, 4096, float('inf')]


# --- 4. 模型架构超参数 (R1.2, R1.3 修改) ---
CNN_D_MODEL = 128
CNN_STRIDES = [4, 4, 4]
CNN_KERNELS = [15, 31, 31]
CNN_DILATIONS = [1, 2, 4]
SEQ_LENGTH_DOWN_SAMPLED = SEQ_LENGTH // (CNN_STRIDES[0] * CNN_STRIDES[1] * CNN_STRIDES[2]) # 320

D_DIFF_EMBED = 64
D_MODEL_TRANSFORMER = 384

# (R1.3 修改：提高 alpha，降低 beta)
ALPHA_SNV_AMPLIFY = 6.0      # (R1.3 修改, 原为 3.0)
BETA_SNV_AMPLIFY = 0.15      # (R1.3 修改, 原为 0.2)

# (R1.2 新增：掩码锐化系数)
GAMMA_MASK_SHARPEN = 3.0     # (R1.2 新增, 建议 2.0 ~ 4.0)

SNV_HIGH_RES_WINDOW = 512

TRANSFORMER_LAYERS = 8
TRANSFORMER_HEADS = 8
TRANSFORMER_D_FFN_MULT = 8
TRANSFORMER_DROPOUT = 0.1
TRANSFORMER_LOCAL_WINDOW = 256

HEAD_MLP_DIMS = [D_MODEL_TRANSFORMER * 3, 768, 256]
HEAD_DROPOUT = 0.1


# --- 5. 训练与优化参数 (R1.7, R1.8 修改) ---
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PRECISION = "bf16-mixed" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else "32-true"
NUM_WORKERS = 22 if multiprocessing.cpu_count() > 22 else int(multiprocessing.cpu_count() * 0.8)
PIN_MEMORY = True

# (R1.8 新增：暂时关闭 compile)
USE_TORCH_COMPILE = False

# (R1.7 修改：提高学习率)
LEARNING_RATE = 2.5e-4 # (R1.7 修改, 原为 1e-4, 建议 2e-4 ~ 3e-4)
WEIGHT_DECAY = 0.01

# (R1.7 修改：明确调度器类型和 Warmup)
SCHEDULER_TYPE = "CosineAnnealingWithWarmup" # (R1.7 修改, 原为 "CosineAnnealing")
WARMUP_EPOCHS = 4  # (R1.7 新增, 占 MAX_EPOCHS=40 的 10%)

BATCH_SIZE = 32
GRAD_ACCUMULATION_STEPS = 128 // BATCH_SIZE

MAX_EPOCHS = 40
EARLY_STOPPING_PATIENCE = 5

LOSS_PEARSON_WEIGHT = 0.1
LOSS_SYM_WEIGHT = 0.05
USE_ANTI_SYMMETRY_LOSS = True

# --- 6. 其他 ---
RANDOM_SEED = 42

if __name__ == '__main__':
    """
    运行此脚本以打印所有配置。
    """
    print(f"--- Nov2_CNN-Enc R1 配置 (绝对路径版) ---")
    print(f"  项目根目录 (PROJECT_ROOT): {PROJECT_ROOT}")
    print(f"  仓库根目录 (REPO_ROOT): {REPO_ROOT}")
    print(f"  数据目录 (DATA_DIR): {DATA_DIR}")
    print(f"  日志目录 (LOG_DIR): {LOG_DIR}")
    print(f"  检查点目录 (CHECKPOINT_DIR): {CHECKPOINT_DIR}")
    print(f"  训练染色体: {TRAIN_CHROMOSOMES}")
    print(f"  验证/测试染色体: {TEST_CHROMOSOMES}")
    print(f"\n--- R1 关键修改 ---")
    print(f"  SNV 索引 (+): {SNV_IDX_POSITIVE_STRAND} (0-based)")
    print(f"  SNV 索引 (-): {SNV_IDX_NEGATIVE_STRAND} (0-based)")
    print(f"  掩码 Gamma (R1.2): {GAMMA_MASK_SHARPEN}")
    print(f"  放大 Alpha (R1.3): {ALPHA_SNV_AMPLIFY}")
    print(f"  平滑 Beta (R1.3): {BETA_SNV_AMPLIFY}")
    print(f"  学习率 (R1.7): {LEARNING_RATE}")
    print(f"  Warmup (R1.7): {WARMUP_EPOCHS} Epochs")
    print(f"  Torch Compile (R1.8): {USE_TORCH_COMPILE}")
    print(f"\n--- 训练参数 ---")
    print(f"  设备: {DEVICE}")
    print(f"  精度: {PRECISION}")
    print(f"  等效批量: {BATCH_SIZE * GRAD_ACCUMULATION_STEPS}")
    print(f"  CPU 工作线程: {NUM_WORKERS}")
