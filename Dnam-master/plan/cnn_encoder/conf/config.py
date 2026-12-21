#!/usr/bin/env python
# -*- coding: utf-8-sig -*-

"""
Nov2_CNN-Enc 模型项目的全局配置文件
(修改版：使用 abspath 确保路径健壮性)
"""

import torch
import os
import multiprocessing

# --- 1. 关键路径设置 (修改) ---
# 使路径独立于 CWD (Current Working Directory)
# CONF_FILE_PATH = /.../cnn_encoder/conf/config.py
CONF_FILE_PATH = os.path.abspath(__file__)
# CONF_DIR = /.../cnn_encoder/conf
CONF_DIR = os.path.dirname(CONF_FILE_PATH)
# PROJECT_ROOT = /.../cnn_encoder
PROJECT_ROOT = os.path.dirname(CONF_DIR)

# 根据你的原始 ../../../ 逻辑，REPO_ROOT 在 PROJECT_ROOT 的上三级
# REPO_ROOT = /data/cy/2510/Dnam
REPO_ROOT = os.path.abspath(os.path.join(PROJECT_ROOT, "../../"))
print(REPO_ROOT)

# --- 路径定义 ---
# (dataloader.py 的日志显示数据在此路径)
DATA_DIR = os.path.join(REPO_ROOT, "dataset", "pytorch")
TRAIN_DIR = os.path.join(DATA_DIR, "train")
TEST_DIR = os.path.join(DATA_DIR, "test")

# (config.py 的日志显示输出在此路径)
OUTPUT_DIR = os.path.join(REPO_ROOT, "output")
EXP_NAME = "CNN-EncV1"
CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, EXP_NAME, "checkpoints")
LOG_DIR = os.path.join(OUTPUT_DIR, EXP_NAME, "logs")

# 自动创建缺失目录
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)


# --- 2. 数据集定义 (来自 Plan §0) ---
# 训练集染色体
TRAIN_CHROMOSOMES = [f"chr{i}" for i in range(1, 20)] # chr1..19
# 验证/测试集染色体 (dev=test)
TEST_CHROMOSOMES = ["chr20", "chr21", "chr22"]


# --- 3. 关键特征参数 (来自 Plan §0, §5) ---
# 固定序列长度
SEQ_LENGTH = 20480

# 固定 SNV 索引 (重要约定)
# 0-based 索引
SNV_IDX_POSITIVE_STRAND = 10241 # 'L': 20480, 'C': 10239.5
SNV_IDX_NEGATIVE_STRAND = 10239

# SNV 掩码构造半径 (bp)
SNV_MASK_RADII = [4, 16, 64]

# TSS 距离分桶 (bucket)
# 示例：根据 tss_dist 的范围和分布来定义
# (这里使用 Plan §1.2 中的示例分桶)
TSS_DIST_BINS = [-float('inf'), -4096, -1024, -256, -64, -16, 0, 16, 64, 256, 1024, 4096, float('inf')]
# 相对位置编码分桶 (与 TSS 类似)
POS_REL_BINS = [-float('inf'), -4096, -2048, -1024, -512, -256, -128, -64, -32, -8, -2, 0, 2, 8, 32, 64, 128, 256, 512, 1024, 2048, 4096, float('inf')]


# --- 4. 模型架构超参数 (来自 Plan §3, §7) ---
# 共享 CNN (F_shared)
CNN_D_MODEL = 128            # d0 (Plan §3.1)
CNN_STRIDES = [4, 4, 4]      # (Plan §7)
CNN_KERNELS = [15, 31, 31]
CNN_DILATIONS = [1, 2, 4]
# 计算下采样后的长度 L'
# L' = L / (stride1 * stride2 * stride3)
# 20480 / (4*4*4) = 20480 / 64 = 320
SEQ_LENGTH_DOWN_SAMPLED = SEQ_LENGTH // (CNN_STRIDES[0] * CNN_STRIDES[1] * CNN_STRIDES[2]) # 320

# 差分与门控 (Plan §3.2, §7)
D_DIFF_EMBED = 64            # d1 (Plan §3.2)
D_MODEL_TRANSFORMER = 384    # d (Plan §7)
ALPHA_SNV_AMPLIFY = 3.0      # α (Plan §7)
BETA_SNV_AMPLIFY = 0.2       # β (Plan §7)

# 全局 Token (Plan §3.4)
SNV_HIGH_RES_WINDOW = 512    # w (bp) (Plan §7)

# Transformer Encoder (Plan §3.5, §7)
TRANSFORMER_LAYERS = 12       # N (Plan §7)
TRANSFORMER_HEADS = 8        # heads (Plan §7)
TRANSFORMER_D_FFN_MULT = 8   # FFN 隐层倍数 (Plan §7)
TRANSFORMER_DROPOUT = 0.1
TRANSFORMER_LOCAL_WINDOW = 256 # 局部滑窗大小 (Plan §7)

# 读出头 (Plan §3.6, §7)
HEAD_MLP_DIMS = [D_MODEL_TRANSFORMER * 3, 768, 256] # [Input, H1, H2] (Plan §7)
HEAD_DROPOUT = 0.1


# --- 5. 训练与优化参数 (来自 Plan §4, §7) ---
# 硬件
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PRECISION = "bf16-mixed" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else "32-true" # (Plan §4.2)
# (根据你的 config 输出调整)
NUM_WORKERS = 22 if multiprocessing.cpu_count() > 22 else int(multiprocessing.cpu_count() * 0.8)
PIN_MEMORY = True

# 优化器
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 0.01

# 调度器 (Plan §4.2)
SCHEDULER_TYPE = "CosineAnnealing" # "OneCycleLR" or "CosineAnnealing"

# 批量 (Plan §4.2, §7)
BATCH_SIZE = 32 # 实际单卡批量 (受显存限制)
GRAD_ACCUMULATION_STEPS = 128 // BATCH_SIZE # 梯度累积到等效 32

# 训练
MAX_EPOCHS = 40
EARLY_STOPPING_PATIENCE = 5 # 早停耐心

# 损失函数 (Plan §4.1, §7)
LOSS_PEARSON_WEIGHT = 0.1 # (1 - Pearson) 的权重
LOSS_SYM_WEIGHT = 0.05    # L_sym 的权重
USE_ANTI_SYMMETRY_LOSS = True # 是否启用 L_sym (Plan §4.1)

# --- 6. 其他 ---
# 随机种子
RANDOM_SEED = 42

if __name__ == '__main__':
    """
    运行此脚本以打印所有配置，并检查计算的 L' 是否正确。
    """
    print(f"--- Nov2_CNN-Enc 项目配置 (绝对路径版) ---")
    print(f"  项目根目录 (PROJECT_ROOT): {PROJECT_ROOT}")
    print(f"  仓库根目录 (REPO_ROOT): {REPO_ROOT}")
    print(f"  数据目录 (DATA_DIR): {DATA_DIR}")
    print(f"  日志目录 (LOG_DIR): {LOG_DIR}")
    print(f"  检查点目录 (CHECKPOINT_DIR): {CHECKPOINT_DIR}")
    print(f"  训练染色体: {TRAIN_CHROMOSOMES}")
    print(f"  验证/测试染色体: {TEST_CHROMOSOMES}")
    print(f"\n--- 模型参数 ---")
    print(f"  序列长度 (L): {SEQ_LENGTH}")
    print(f"  CNN 总步幅: {CNN_STRIDES[0] * CNN_STRIDES[1] * CNN_STRIDES[2]}")
    print(f"  下采样后长度 (L'): {SEQ_LENGTH_DOWN_SAMPLED}")
    print(f"  Transformer 维度 (d): {D_MODEL_TRANSFORMER}")
    print(f"  Transformer 层数 (N): {TRANSFORMER_LAYERS}")
    print(f"  Transformer 头数: {TRANSFORMER_HEADS}")
    print(f"\n--- 训练参数 ---")
    print(f"  设备: {DEVICE}")
    print(f"  精度: {PRECISION}")
    print(f"  单卡批量 (BATCH_SIZE): {BATCH_SIZE}")
    print(f"  梯度累积 (GRAD_ACCUMULATION_STEPS): {GRAD_ACCUMULATION_STEPS}")
    print(f"  等效批量: {BATCH_SIZE * GRAD_ACCUMULATION_STEPS}")
    print(f"  学习率 (LR): {LEARNING_RATE}")
    print(f"  CPU 工作线程 (NUM_WORKERS): {NUM_WORKERS}")

