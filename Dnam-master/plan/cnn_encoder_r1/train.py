#!/usr/bin/env python
# -*- coding: utf-8-sig -*-

"""
plan.cnn_encoder_r1.train (R1 修改版)

R1 改动:
- (R1.7) 目标标准化: 在 trainer.fit() 之前手动 setup(fit)，计算 z_mean/z_std 并注入模型。
- (R1.8) 关闭编译: USE_TORCH_COMPILE = False, 并注释掉 compile_hot_paths(model) 调用。
- (R1.8) 更新日志: JSONMetricsLogger 现在会记录 R1 model.py 中新增的诊断指标 (snv_gain, std)。
- (R1) 路径: 更新所有 import 和日志路径以匹配 cnn_encoder_r1 目录。
"""

# ===== 0) 环境修复：必须在 import torch 之前 =====
import os

os.environ.pop("TORCH_LOGS", None)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TENSORBOARD_NO_TF", "1")
os.environ.setdefault("PYTHONWARNINGS", "ignore")
os.environ.setdefault("COLUMNS", "140")
os.environ.setdefault("LINES", "40")

# ===== 1) 标准库 =====
import sys
import time
import json
import types
import warnings
import multiprocessing as mp
from datetime import datetime

# ===== 2) 第三方库（此处才 import torch）=====
import torch
import pytorch_lightning as pl
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.callbacks import (
    ModelCheckpoint, EarlyStopping, LearningRateMonitor, TQDMProgressBar, Callback
)

# ===== 3) 精度与编译设置 =====
# (V1)
torch.backends.cuda.matmul.fp32_precision = 'tf32'
torch.backends.cudnn.conv.fp32_precision = 'tf32'
torch.set_float32_matmul_precision('high')

import torch._dynamo as dynamo

dynamo.config.allow_unspec_int_on_nn_module = True

warnings.filterwarnings("ignore", module="torch.utils._sympy")
warnings.filterwarnings("ignore", message="Precision bf16-mixed is not supported by the model summary")
warnings.filterwarnings("ignore", message="Please use the new API settings to control TF32 behavior")

# ===== 4) 绝对导入 (R1) 工程模块 =====
from plan.cnn_encoder_r1.conf.config import (
    DEVICE, PRECISION, MAX_EPOCHS, BATCH_SIZE, GRAD_ACCUMULATION_STEPS,
    RANDOM_SEED, LOG_DIR, CHECKPOINT_DIR, EARLY_STOPPING_PATIENCE,
    # (R1) 导入 R1 配置
    EXP_NAME
)
from plan.cnn_encoder_r1.data.dataloader import PTDataModule
from plan.cnn_encoder_r1.model.model import Nov2Model

# ===== 5) 统一参数（R1 修改）=====
# (R1.8) 暂时关闭 torch.compile
USE_TORCH_COMPILE = False
TORCH_COMPILE_DYNAMIC = True
GRAD_CLIP_VAL = 1.0
LOG_EVERY_N_STEPS = 50
CHECK_VAL_EVERY_N_EPOCH = 1
OVERRIDE_NUM_WORKERS = None
# (R1) 更新日志路径
METRICS_JSON_PATH = os.path.join(LOG_DIR, f"{EXP_NAME}_metrics.json")

if OVERRIDE_NUM_WORKERS is None:
    try:
        cpu_cnt = os.cpu_count() or mp.cpu_count() or 8
    except Exception:
        cpu_cnt = 8
    NUM_WORKERS_EFF = max(1, int(cpu_cnt * 0.8))
else:
    NUM_WORKERS_EFF = int(OVERRIDE_NUM_WORKERS)


# ===== 6) (V1) 验证与指标归约禁编译 (保留) =====
@torch._dynamo.disable()
@torch.no_grad()
def _reduce_and_log_metrics(self, split: str):
    if split == "val":
        pearson = self.val_pearson.compute().item()
        mse = self.val_mse.compute().item()
        self.log_dict({"val_all/pearson": pearson, "val_all/mse": mse}, prog_bar=True)
        self.val_pearson.reset()
        self.val_mse.reset()
    elif split == "test":
        pearson = self.test_pearson.compute().item()
        mse = self.test_mse.compute().item()
        self.log_dict({"test_all/pearson": pearson, "test_all/mse": mse}, prog_bar=True)
        self.test_pearson.reset()
        self.test_mse.reset()


def _patched_on_validation_epoch_end(self) -> None:
    _reduce_and_log_metrics(self, "val")


def _patched_on_test_epoch_end(self) -> None:
    _reduce_and_log_metrics(self, "test")


def inject_epoch_end_hooks(model_inst):
    model_inst._reduce_and_log_metrics = types.MethodType(_reduce_and_log_metrics, model_inst)
    model_inst.on_validation_epoch_end = types.MethodType(_patched_on_validation_epoch_end, model_inst)
    model_inst.on_test_epoch_end = types.MethodType(_patched_on_test_epoch_end, model_inst)


def inject_validation_step_guard(model_inst):
    import inspect
    orig_val_step_bound = model_inst.validation_step
    orig_val_step_unbound = model_inst.__class__.validation_step
    sig = inspect.signature(orig_val_step_unbound)
    has_dli = ("dataloader_idx" in sig.parameters)

    @torch._dynamo.disable()
    def _wrapped_val_step(self, *args, **kwargs):
        if has_dli:
            return orig_val_step_bound(*args, **kwargs)
        else:
            if len(args) >= 3:
                batch, batch_idx, *_ = args
                return orig_val_step_bound(batch, batch_idx)
            if "dataloader_idx" in kwargs:
                kwargs.pop("dataloader_idx")
            return orig_val_step_bound(*args, **kwargs)

    model_inst.validation_step = types.MethodType(_wrapped_val_step, model_inst)


def inject_log_guard(model_inst):
    orig_log_bound = model_inst.log

    @torch._dynamo.disable()
    def _wrapped_log(*args, **kwargs):
        return orig_log_bound(*args, **kwargs)

    model_inst.log = _wrapped_log


# ===== 7) (V1) 编译函数 (保留定义，但不调用) =====
def compile_hot_paths(model_inst):
    if not USE_TORCH_COMPILE:
        return model_inst
    cls = model_inst.__class__
    compiled_forward_unbound = torch.compile(cls.forward, dynamic=TORCH_COMPILE_DYNAMIC)

    def _forward_bound(self, *args, **kwargs):
        return compiled_forward_unbound(self, *args, **kwargs)

    model_inst.forward = types.MethodType(_forward_bound, model_inst)

    compiled_train_unbound = torch.compile(cls.training_step, dynamic=TORCH_COMPILE_DYNAMIC)

    def _train_step_bound(self, *args, **kwargs):
        return compiled_train_unbound(self, *args, **kwargs)

    model_inst.training_step = types.MethodType(_train_step_bound, model_inst)
    return model_inst


# ===== 8) (V1) 自定义进度条 (保留) =====
class SingleLineTrainTQDM(TQDMProgressBar):
    def __init__(self, refresh_rate: int = 1, ncols: int = 120):
        super().__init__(refresh_rate=refresh_rate, process_position=0)
        self._ncols = ncols

    def get_tqdm_kwargs(self, *args, **kwargs):
        base = super().get_tqdm_kwargs(*args, **kwargs)
        base.update(
            dict(
                leave=False,
                ncols=self._ncols,
                position=0,
                file=sys.stdout,
                dynamic_ncols=False,
                miniters=1,
                mininterval=0.1,
                ascii=False,
            )
        )
        return base

    def init_train_tqdm(self):
        return super().init_train_tqdm()

    def init_validation_tqdm(self):
        bar = super().init_validation_tqdm()
        bar.disable = True
        return bar

    def init_test_tqdm(self):
        bar = super().init_test_tqdm()
        bar.disable = True
        return bar

    def init_predict_tqdm(self):
        bar = super().init_predict_tqdm()
        bar.disable = True
        return bar


# ===== 9) (R1.8) JSON 指标记录回调 (更新) =====
class JSONMetricsLogger(Callback):
    """
    (R1.8) 在每个 epoch 结束时，把关键指标追加入 JSON 文件。
    (R1.8) 更新: 记录 R1 model.py 中新增的 train_step/* 诊断指标。
    """

    def __init__(self, json_path: str):
        super().__init__()
        self.json_path = json_path
        os.makedirs(os.path.dirname(self.json_path), exist_ok=True)
        try:
            with open(self.json_path, "r", encoding="utf-8-sig") as f:
                self.buf = json.load(f)
                if not isinstance(self.buf, list):
                    self.buf = []
        except Exception:
            self.buf = []

    @staticmethod
    def _to_float(x):
        try:
            import torch
            if isinstance(x, torch.Tensor):
                x = x.detach().float().item()
        except Exception:
            pass
        try:
            return float(x)
        except Exception:
            return None

    def on_train_epoch_end(self, trainer, pl_module):
        m = trainer.callback_metrics
        rec = {
            "epoch": int(trainer.current_epoch),
            "global_step": int(trainer.global_step),
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "phase": "train",
        }

        # (R1.8) 记录 R1 model.py 中新增的 *step-level* 诊断指标
        # R1 model.py 现在记录 train_step/* 和 train_epoch/mse

        # 记录 Epoch 级指标
        if "train_epoch/mse" in m:
            rec["train_epoch/mse"] = self._to_float(m["train_epoch/mse"])

        # 记录 Step 级指标 (来自 R1 model.py 的 self.log_dict)
        step_keys_to_log = [
            "train_step/loss",
            "train_step/loss_mse",
            "train_step/loss_sym",
            "train_step/snv_gain",  # (R1.8)
            "train_step/pred_std",  # (R1.8)
            "train_step/tgt_std",  # (R1.8)
            "lr"  # (来自 LRMonitor)
        ]

        for k in step_keys_to_log:
            if k in m:
                rec[k] = self._to_float(m[k])

        self.buf.append(rec)
        self._flush()

    def on_validation_epoch_end(self, trainer, pl_module):
        m = trainer.callback_metrics
        rec = {
            "epoch": int(trainer.current_epoch),
            "global_step": int(trainer.global_step),
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "phase": "val",
        }
        # (R1.7) val_all/* 指标已在 model.py 中反标准化，此处 V1 逻辑不变
        for k in ["val_all/pearson", "val_all/mse"]:
            if k in m:
                rec[k] = self._to_float(m[k])
        self.buf.append(rec)
        self._flush()

        pear = rec.get("val_all/pearson", None)
        mse = rec.get("val_all/mse", None)
        print(f"[VAL] epoch={rec['epoch']} pearson={pear:.6f} mse={mse:.6f}" if (
                    pear is not None and mse is not None) else f"[VAL] epoch={rec['epoch']} (metrics updated)")

    def on_test_epoch_end(self, trainer, pl_module):
        m = trainer.callback_metrics
        rec = {
            "epoch": int(trainer.current_epoch),
            "global_step": int(trainer.global_step),
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "phase": "test",
        }
        for k in ["test_all/pearson", "test_all/mse"]:
            if k in m:
                rec[k] = self._to_float(m[k])
        self.buf.append(rec)
        self._flush()

    def _flush(self):
        with open(self.json_path, "w", encoding="utf-8-sig") as f:
            json.dump(self.buf, f, ensure_ascii=False, indent=2)


# ===== 10) (R1) 主流程 (修改) =====
def main():
    print(f"--- Nov2_CNN-Enc 训练开始 (R1 版) ---")
    print(f"  实验名称: {EXP_NAME}")
    print(f"  设备: {DEVICE}")
    print(f"  精度: {PRECISION}")
    print(f"  最大 Epochs: {MAX_EPOCHS}")
    print(f"  等效批量: {BATCH_SIZE * GRAD_ACCUMULATION_STEPS}")

    # (R1) 确保 R1 目录存在
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)

    pl.seed_everything(RANDOM_SEED, workers=True)

    # --- (R1.7) 目标标准化 ---
    print("\n[Trainer-R1] 正在初始化 DataModule (用于计算 z_std)...")
    dm = PTDataModule(batch_size=BATCH_SIZE, num_workers=NUM_WORKERS_EFF)

    print("[Trainer-R1] 正在加载训练数据以计算 z 统计量 (dm.setup('fit'))...")
    dm.setup('fit')

    z_data_cpu = dm.train_dataset.all_data['z']
    z_mean = z_data_cpu.mean()
    z_std = z_data_cpu.std()

    print(f"[Trainer-R1] 目标 z 统计 (训练集): z_mean = {z_mean:.6f}, z_std = {z_std:.6f}")
    if z_std < 1e-6:
        print("警告: z_std 非常小，可能导致数值不稳定。")
        z_std = torch.tensor(1.0)
    print(f"  (将以此标准化目标，模型 MSE loss 基线将为 1.0)")
    # --- (R1.7 结束) ---

    print("\n[Trainer-R1] 正在初始化 Nov2Model...")
    model = Nov2Model()

    # (R1.7) 将 z 统计量注入模型
    model.z_mean = z_mean
    model.z_std = z_std
    print("[Trainer-R1] z_mean/z_std 已注入模型。")

    # (V1) 注入 Dynamo 钩子 (保留)
    inject_epoch_end_hooks(model)
    inject_validation_step_guard(model)
    inject_log_guard(model)

    # (R1.8) 禁用 torch.compile
    # model = compile_hot_paths(model) # V1 调用
    print(f"[Trainer-R1] (R1.8) torch.compile 已禁用 (USE_TORCH_COMPILE={USE_TORCH_COMPILE})。")

    logger = TensorBoardLogger(
        save_dir=LOG_DIR,
        name=EXP_NAME,  # (R1)
        version=f"run_{time.strftime('%Y%m%d-%H%M%S')}"
    )
    print(f"[Trainer-R1] 日志将保存到: {logger.log_dir}")

    ckpt_cb = ModelCheckpoint(
        dirpath=CHECKPOINT_DIR,
        filename="best_model-{epoch:02d}-{val_all/pearson:.4f}",
        monitor="val_all/pearson",
        mode="max",
        save_top_k=1,
        verbose=True
    )
    es_cb = EarlyStopping(
        monitor="val_all/pearson",
        patience=EARLY_STOPPING_PATIENCE,
        mode="max",
        verbose=True
    )
    lr_cb = LearningRateMonitor(logging_interval='epoch')  # (R1.7) 调度器按 epoch 更新

    pb_cb = SingleLineTrainTQDM(refresh_rate=1, ncols=120)
    # (R1.8) 使用更新后的 JSON 记录器
    json_cb = JSONMetricsLogger(METRICS_JSON_PATH)

    print("[Trainer-R1] 正在配置 Trainer...")
    trainer = pl.Trainer(
        accelerator=DEVICE,
        devices=1,
        precision=PRECISION,
        max_epochs=MAX_EPOCHS,
        accumulate_grad_batches=GRAD_ACCUMULATION_STEPS,
        logger=logger,
        callbacks=[ckpt_cb, es_cb, lr_cb, pb_cb, json_cb],
        gradient_clip_val=GRAD_CLIP_VAL,
        log_every_n_steps=LOG_EVERY_N_STEPS,
        check_val_every_n_epoch=CHECK_VAL_EVERY_N_EPOCH,
        enable_progress_bar=True,
        enable_model_summary=False,
        num_sanity_val_steps=2,
    )

    print("\n--- [Trainer-R1] 开始训练 (trainer.fit()) ---")
    # (R1.7) dm 已经 setup('fit')
    trainer.fit(model, datamodule=dm)
    print("\n--- [Trainer-R1] 训练完成 ---")
    print(f"最佳模型保存在: {ckpt_cb.best_model_path}")
    print(f"最佳模型分数 (Pearson): {ckpt_cb.best_model_score}")

    print("\n--- [Trainer-R1] 开始最终测试 (trainer.test() @ best checkpoint) ---")
    # (R1) V1 逻辑不变，trainer.test 会自动调用 dm.setup(stage='test')
    # (R1.7) model.py 的 test_step 会使用已注入的 z_mean/z_std 进行反标准化
    trainer.test(model=model, datamodule=dm, ckpt_path="best")
    print("\n--- Nov2_CNN-Enc (R1) 流程结束 ---")
    print(f"[Metrics JSON] {METRICS_JSON_PATH}")


if __name__ == "__main__":
    main()
