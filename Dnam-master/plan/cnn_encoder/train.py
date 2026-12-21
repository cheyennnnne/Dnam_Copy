#!/usr/bin/env python
# -*- coding: utf-8-sig -*-

"""
plan.cnn_encoder.train
修复/增强：
- 统一 TF32（新旧 API 同步）
- 验证/测试路径与度量归约禁编译；LightningModule.log 禁编译
- 仅编译未绑定 forward/training_step，再手动绑定（避免 self 重复）
- 进度条：训练==单行 tqdm；验证/测试==禁用 per-batch 进度，仅在 epoch 结束打印汇总
- 指标记录：每个 epoch 追加写入 JSON（utf-8-sig）
- 绝对导入 plan.cnn_encoder.*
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
# 新 API
torch.backends.cuda.matmul.fp32_precision = 'tf32'
torch.backends.cudnn.conv.fp32_precision = 'tf32'
# 旧 API 同步（Lightning 内部仍会查询）
torch.set_float32_matmul_precision('high')

# 允许模块内整型动态，降低 Dynamo 重编译
import torch._dynamo as dynamo
dynamo.config.allow_unspec_int_on_nn_module = True

# 抑制无害警告
warnings.filterwarnings("ignore", module="torch.utils._sympy")
warnings.filterwarnings("ignore", message="Precision bf16-mixed is not supported by the model summary")
warnings.filterwarnings("ignore", message="Please use the new API settings to control TF32 behavior")

# ===== 4) 绝对导入工程模块 =====
from plan.cnn_encoder.conf.config import (
    DEVICE, PRECISION, MAX_EPOCHS, BATCH_SIZE, GRAD_ACCUMULATION_STEPS,
    RANDOM_SEED, LOG_DIR, CHECKPOINT_DIR, EARLY_STOPPING_PATIENCE
)
from plan.cnn_encoder.data.dataloader import PTDataModule
from plan.cnn_encoder.model.model import Nov2Model

# ===== 5) 统一参数（集中硬编码）=====
USE_TORCH_COMPILE = True
TORCH_COMPILE_DYNAMIC = True
GRAD_CLIP_VAL = 1.0
LOG_EVERY_N_STEPS = 50
CHECK_VAL_EVERY_N_EPOCH = 1
OVERRIDE_NUM_WORKERS = None
METRICS_JSON_PATH = os.path.join(LOG_DIR, "Nov2_CNN_Enc_metrics.json")  # 指标 JSON 路径

# CPU 并行：默认占 80% 核
if OVERRIDE_NUM_WORKERS is None:
    try:
        cpu_cnt = os.cpu_count() or mp.cpu_count() or 8
    except Exception:
        cpu_cnt = 8
    NUM_WORKERS_EFF = max(1, int(cpu_cnt * 0.8))
else:
    NUM_WORKERS_EFF = int(OVERRIDE_NUM_WORKERS)

# ===== 6) 验证与指标归约禁编译 =====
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
    """
    让 validation_step 不进入编译图；兼容两种签名：
      - validation_step(self, batch, batch_idx)
      - validation_step(self, batch, batch_idx, dataloader_idx)
    """
    import inspect
    orig_val_step_bound = model_inst.validation_step       # 已绑定
    orig_val_step_unbound = model_inst.__class__.validation_step  # 未绑定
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

# —— log 禁编译，避免因动态 metric 名触发重编译 ——
def inject_log_guard(model_inst):
    orig_log_bound = model_inst.log
    @torch._dynamo.disable()
    def _wrapped_log(*args, **kwargs):
        return orig_log_bound(*args, **kwargs)
    model_inst.log = _wrapped_log

# ===== 7) 仅编译未绑定的 forward 与 training_step，再手动绑定 =====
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

# ===== 8) 自定义进度条：训练单行，验证/测试禁用 per-batch 刷新 =====
class SingleLineTrainTQDM(TQDMProgressBar):
    """训练单行 tqdm；Sanity/Train 显示，Val/Test/Pred 不显示 per-batch bar。"""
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

    # 训练/ sanity: 正常单行
    def init_train_tqdm(self):
        return super().init_train_tqdm()

    # 验证/测试/预测：返回禁用的 tqdm（不渲染）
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

# ===== 9) JSON 指标记录回调 =====
class JSONMetricsLogger(Callback):
    """
    在每个 epoch 结束时，把关键指标追加入 JSON 文件（utf-8-sig）。
    记录内容：epoch、global_step、时间戳、val_all/pearson、val_all/mse、train/loss 等（若存在）。
    """
    def __init__(self, json_path: str):
        super().__init__()
        self.json_path = json_path
        os.makedirs(os.path.dirname(self.json_path), exist_ok=True)
        # 若文件已存在，读入历史；否则从空列表开始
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
        m = trainer.callback_metrics  # 包含通过 self.log() 打印的指标
        rec = {
            "epoch": int(trainer.current_epoch),
            "global_step": int(trainer.global_step),
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "phase": "train",
        }
        # 常见训练指标
        for k in ["train/loss", "train/loss_mse", "train/loss_sym", "lr"]:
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
        for k in ["val_all/pearson", "val_all/mse"]:
            if k in m:
                rec[k] = self._to_float(m[k])
        self.buf.append(rec)
        self._flush()
        # 仅打印一行验证汇总，避免多行进度
        pear = rec.get("val_all/pearson", None)
        mse = rec.get("val_all/mse", None)
        print(f"[VAL] epoch={rec['epoch']} pearson={pear:.6f} mse={mse:.6f}" if (pear is not None and mse is not None) else f"[VAL] epoch={rec['epoch']} (metrics updated)")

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

# ===== 10) 主流程 =====
def main():
    print(f"--- Nov2_CNN-Enc 训练开始(单行训练进度 + 验证静默 + JSON 指标) ---")
    print(f"  设备: {DEVICE}")
    print(f"  精度: {PRECISION}")
    print(f"  最大 Epochs: {MAX_EPOCHS}")
    print(f"  等效批量: {BATCH_SIZE * GRAD_ACCUMULATION_STEPS}")

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)

    pl.seed_everything(RANDOM_SEED, workers=True)

    print("\n[Trainer] 正在初始化 DataModule...")
    dm = PTDataModule(batch_size=BATCH_SIZE, num_workers=NUM_WORKERS_EFF)

    print("[Trainer] 正在初始化 Nov2Model...")
    model = Nov2Model()

    # 注入：验证与指标归约禁编译 + log 禁编译
    inject_epoch_end_hooks(model)
    inject_validation_step_guard(model)
    inject_log_guard(model)

    # 仅编译未绑定 forward/training_step
    model = compile_hot_paths(model)

    logger = TensorBoardLogger(
        save_dir=LOG_DIR,
        name="Nov2_CNN_Enc",
        version=f"run_{time.strftime('%Y%m%d-%H%M%S')}"
    )
    print(f"[Trainer] 日志将保存到: {logger.log_dir}")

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
    lr_cb = LearningRateMonitor(logging_interval='epoch')

    # —— 使用“训练单行 + 验证静默”的进度条；新增 JSON 指标记录回调 ——
    pb_cb = SingleLineTrainTQDM(refresh_rate=1, ncols=120)
    json_cb = JSONMetricsLogger(METRICS_JSON_PATH)

    print("[Trainer] 正在配置 Trainer...")
    trainer = pl.Trainer(
        accelerator=DEVICE,
        devices=1,
        precision=PRECISION,                     # 例如 'bf16-mixed'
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

    print("\n--- [Trainer] 开始训练 (trainer.fit()) ---")
    trainer.fit(model, datamodule=dm)
    print("\n--- [Trainer] 训练完成 ---")
    print(f"最佳模型保存在: {ckpt_cb.best_model_path}")
    print(f"最佳模型分数 (Pearson): {ckpt_cb.best_model_score}")

    print("\n--- [Trainer] 开始最终测试 (trainer.test() @ best checkpoint) ---")
    if not hasattr(dm, 'test_dataset') or not getattr(dm, 'test_dataset'):
        print("[Trainer] setup(test) 尚未运行, 正在手动调用...")
        dm.setup(stage='test')
    trainer.test(model=model, datamodule=dm, ckpt_path="best")
    print("\n--- Nov2_CNN-Enc 流程结束 ---")
    print(f"[Metrics JSON] {METRICS_JSON_PATH}")

if __name__ == "__main__":
    main()
