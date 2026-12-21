#!/usr/bin/env python
# -*- coding: utf-8-sig -*-

"""
Nov2_CNN-Enc 模型独立推理/测试脚本
(来自 Nov2_CNN-Enc_Plan.md §6)

功能:
1. 自动查找 'CHECKPOINT_DIR' 中最新的 "best" checkpoint
2. 加载 DataModule (test set)
3. 加载 Nov2Model (from checkpoint)
4. 运行 trainer.test()
5. (模型内部的 on_test_epoch_end 会自动打印分染色体和合并的 MSE/Pearson)
"""

import torch
import pytorch_lightning as pl
import os
import glob

# --- 1. 导入配置和本地模块 ---
# (确保项目根目录在 sys.path 中)
try:
    from conf.config import *
    from data.dataloader import PTDataModule
    from model.model import Nov2Model
except ImportError:
    print("错误: 无法导入模块。")
    print("请确保 infer.py 在项目根目录下运行,")
    print("并且 'conf/', 'data/', 'plan/' 目录存在。")
    import sys

    # 将当前目录 (假设为项目根) 添加到 sys.path
    project_root = os.path.dirname(os.path.abspath(__file__))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    from conf.config import *
    from data.dataloader import PTDataModule
    from model.model import Nov2Model


def find_best_checkpoint(ckpt_dir: str) -> str | None:
    """
    在指定目录中查找最新的 'best_model' checkpoint。

    参数:
    ckpt_dir (str): CHECKPOINT_DIR 路径

    返回:
    str | None: 最佳 checkpoint 的路径，如果找不到则返回 None
    """
    print(f"[Infer] 正在搜索 {ckpt_dir} 中的 'best_model-*.ckpt' ...")

    # 查找所有匹配的文件
    ckpt_files = glob.glob(os.path.join(ckpt_dir, "best_model-*.ckpt"))

    if not ckpt_files:
        print(f"错误: 在 {ckpt_dir} 中未找到 'best_model-*.ckpt' 文件。")
        print("请先运行 train.py 以生成 checkpoint。")
        return None

    # 按修改时间排序，获取最新的文件
    # (这在多次训练后很有用)
    try:
        latest_ckpt = max(ckpt_files, key=os.path.getmtime)
        print(f"[Infer] 找到最新的 checkpoint: {latest_ckpt}")
        return latest_ckpt
    except Exception as e:
        print(f"错误: 查找最新 checkpoint 失败: {e}")
        return None


def run_inference():
    """
    主推理/测试函数
    """
    print(f"--- Nov2_CNN-Enc 独立测试开始 ---")
    print(f"  设备: {DEVICE}")
    print(f"  精度: {PRECISION}")

    # --- 2. 设置随机种子 (确保可复现) ---
    pl.seed_everything(RANDOM_SEED, workers=True)

    # --- 3. 查找并加载模型 ---
    best_ckpt_path = find_best_checkpoint(CHECKPOINT_DIR)

    if best_ckpt_path is None:
        return  # 结束

    print(f"\n[Infer] 正在从 {best_ckpt_path} 加载模型...")
    try:
        # 使用 load_from_checkpoint 加载模型状态和超参数
        model = Nov2Model.load_from_checkpoint(
            checkpoint_path=best_ckpt_path
        )
        model.to(DEVICE)
        model.eval()  # 确保处于评估模式

        # (可选) 编译模型以加速推理
        try:
            model = torch.compile(model)
            print("[Infer] 模型已使用 torch.compile() 加速推理。")
        except Exception:
            print("[Infer] torch.compile() 失败，使用标准模式推理。")

        print("[Infer] 模型加载成功。")

    except Exception as e:
        print(f"错误: 加载 checkpoint 失败: {e}")
        import traceback
        traceback.print_exc()
        return

    # --- 4. 实例化 DataModule ---
    print("\n[Infer] 正在初始化 DataModule (用于 test set)...")
    data_module = PTDataModule(
        batch_size=BATCH_SIZE,  # 可以使用更大的 batch_size 进行推理
        num_workers=NUM_WORKERS
    )
    # (data_module.setup(stage='test') 会自动调用)

    # --- 5. 实例化 Trainer ---
    print("[Infer] 正在配置 Trainer...")
    trainer = pl.Trainer(
        # 硬件
        accelerator=DEVICE,
        devices=1,
        precision=PRECISION,

        # 关闭日志和回调，仅用于测试
        logger=False,
        callbacks=None,
        enable_checkpointing=False,
        enable_progress_bar=True
    )

    # --- 6. 运行测试 ---
    # (来自 Plan §4, §8)
    # Nov2Model.on_test_epoch_end 将被自动调用
    # 它会打印所有需要的指标 (合并 + 分染色体)
    print("\n--- [Infer] 开始最终测试 (trainer.test()) ---")

    trainer.test(
        model=model,
        datamodule=data_module
        # ckpt_path=best_ckpt_path # 已经手动加载，不需要在此处指定
    )

    print("\n--- Nov2_CNN-Enc 独立测试结束 ---")


if __name__ == '__main__':
    """
    项目执行入口
    """
    # 确保目录存在 (conf.config 已经做了)
    if not os.path.exists(CHECKPOINT_DIR):
        print(f"警告: 检查点目录 {CHECKPOINT_DIR} 不存在。")
        # (但我们不会创建它，因为我们是来 *读取* checkpoint 的)

    # 运行推理
    run_inference()
