# conf/config.py
# -*- coding: utf-8 -*-
"""
R2 配置（与 plan.cnn_encoder_r2 对齐）
- SNV 索引统一为 0-based：+链=10240，-链=10238 （对应赛方1-based 10241/10239）
- 掩码：max 归一 + 温度锐化（GAMMA_MASK_SHARPEN）
- 放大量级 α 默认 6.0；对称正则默认关闭（训练起量后再打开）
- 目录/数据划分/训练参数与 Lightning 管线一致
"""

# =========================
# 路径与数据集划分
# =========================
DATA_ROOT = "/data/cy/2510/Dnam/dataset/pytorch"
TRAIN_DIR = f"{DATA_ROOT}/train"
TEST_DIR  = f"{DATA_ROOT}/test"

# 训练集（已定）
TRAIN_CHROMS = [
    "chr1","chr2","chr3","chr4","chr5","chr6","chr7","chr8","chr9",
    "chr10","chr11","chr12","chr13","chr14","chr15","chr16","chr17","chr18","chr19"
]

# 验证=测试（合并）：chr20/21/22
TEST_CHROMOSOMES = ["chr20","chr21","chr22"]
VAL_CHROMS = TEST_CHROMOSOMES  # 与 test 合并一致

# =========================
# 全局随机种子与日志
# =========================
SEED = 3407
EXP_NAME = "CNN-Enc-R2V2"
OUTPUT_DIR = f"/data/cy/2510/Dnam/output/{EXP_NAME}"
METRICS_JSON = f"{OUTPUT_DIR}/logs/{EXP_NAME}_metrics.json"

# =========================
# 输入长度与 SNV 位置（0-based）
# =========================
SEQ_LENGTH = 20480
# 金字塔步幅 4×4×4 = 64 → 下采样长度
SEQ_LENGTH_DOWN_SAMPLED = SEQ_LENGTH // 64  # = 320

# 赛方给的 SNV 索引(1-based)：+ 10241, - 10239
# 统一转换为 0-based：
SNV_IDX_POSITIVE_STRAND = 10240  # +
SNV_IDX_NEGATIVE_STRAND = 10238  # -

# =========================
# CNN 主干（金字塔）
# =========================
CNN_D_MODEL   = 128            # 最终通道
CNN_STRIDES   = [4, 4, 4]      # 总步幅 64
CNN_KERNELS   = [15, 31, 31]
CNN_DILATIONS = [1, 2, 4]

# =========================
# 差分与 Transformer 维度
# =========================
D_DIFF_EMBED        = 64       # x_diff 的嵌入通道
D_MODEL_TRANSFORMER = 512      # Transformer d_model

# =========================
# SNV 掩码与放大
# =========================
# 半径需与步幅匹配，覆盖更稳：原 [4,16,64] → R2: [16,64,256]
SNV_MASK_RADII = [32, 128, 256]
# 温度锐化（max 归一后再幂次）
GAMMA_MASK_SHARPEN = 2.0
# 放大量级（关键）：(1 + α·M)；β 为平滑旁路权重
ALPHA_SNV_AMPLIFY = 3.0
BETA_SNV_AMPLIFY  = 0.15

# =========================
# 位置/距离桶
# =========================
# 相对 SNV 的位置桶（下采样尺度使用；边界越密，近处分辨率越高）
POS_REL_BINS = [
    -2048,-1024,-768,-512,-384,-256,-192,-128,-96,-64,-48,-32,-24,-16,-12,-8,-6,-4,-3,-2,-1,
     0,
     1, 2, 3, 4, 6, 8,12,16,24,32,48,64,96,128,192,256,384,512,768,1024,2048
]
# TSS 距离桶（bp）
TSS_DIST_BINS = [
    -32768,-16384,-8192,-4096,-2048,-1024,-512,-256,-128,-64,-32,-16,-8,-4,-2,-1,
     0,
     1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768
]

# =========================
# Transformer
# =========================
TRANSFORMER_LAYERS     = 8
TRANSFORMER_HEADS      = 8
TRANSFORMER_D_FFN_MULT = 4
TRANSFORMER_LOCAL_WINDOW = 256   # patch 局部窗大小
TRANSFORMER_DROPOUT    = 0.1

# =========================
# 读出头（MLP）
# =========================
# 注意：模型里会用 head_mlp_dims[1:]，所以把 d_model 放在第 0 位占位更直观
HEAD_MLP_DIMS  = [D_MODEL_TRANSFORMER, 768, 256]
HEAD_DROPOUT   = 0.10

# =========================
# 训练配置
# =========================
LEARNING_RATE = 2.0e-4
WEIGHT_DECAY  = 1.0e-2
BATCH_SIZE    = 16               # 建议配合梯度累积
ACCUM_STEPS   = 2               # 等效 batch size = 32
MAX_EPOCHS    = 40
GRAD_CLIP_VAL = 1.0
PRECISION     = "16-mixed"      # 或 32
NUM_WORKERS   = 8

# 调度器（在 train.py 中选择使用）
SCHEDULER_TYPE      = "CosineAnnealing"  # or "OneCycleLR"
WARMUP_STEPS_RATIO  = 0.1                # 若实现 Cosine + Warmup 可用

# =========================
# 对称正则（建议起量后再打开）
# =========================
USE_ANTI_SYMMETRY_LOSS = False
LOSS_SYM_WEIGHT        = 0.05

# =========================
# 目标标准化（建议开启；实现见 DataModule/LightningModule）
# =========================
STANDARDIZE_TARGET = True       # 训练时 z 标准化；评估/落盘反标准化
Z_STATS_SAVE_PATH  = f"{OUTPUT_DIR}/logs/{EXP_NAME}_z_stats.json"

# =========================
# 其它开关
# =========================
USE_TORCH_COMPILE = False       # 调试阶段先关闭；曲线稳定后再打开
SAVE_BEST_BY      = "val_all/pearson"  # 以 Pearson 选最优
EARLY_STOP_PATIENCE = 5

# =========================
# 快速自检（可选）
# =========================
def _sanity_check():
    assert SEQ_LENGTH % (CNN_STRIDES[0]*CNN_STRIDES[1]*CNN_STRIDES[2]) == 0, \
        "SEQ_LENGTH 必须能被总步幅整除"
    assert SEQ_LENGTH_DOWN_SAMPLED == SEQ_LENGTH // (CNN_STRIDES[0]*CNN_STRIDES[1]*CNN_STRIDES[2]), \
        "SEQ_LENGTH_DOWN_SAMPLED 与步幅不一致"
    assert SNV_IDX_POSITIVE_STRAND < SEQ_LENGTH and SNV_IDX_NEGATIVE_STRAND < SEQ_LENGTH, \
        "SNV 索引越界（0-based）"

try:
    _sanity_check()
except Exception as _e:
    print("[config] Sanity check warning:", _e)
