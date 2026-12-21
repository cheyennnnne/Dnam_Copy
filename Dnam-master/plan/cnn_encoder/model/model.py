#!/usr/bin/env python
# -*- coding: utf-8-sig -*-

"""
Nov2_CNN-Enc 完整模型架构 (LightningModule)
基于 Nov2_CNN-Enc_Plan.md §2, §3
(修改版：
 1. (最终修复) 接收 (tensor_batch, metadata_batch) 元组以修复 torch.compile 重编译。
 2. 移除 training_step 中的 Pearson 损失项。
 3. 移除 if z.std() 分支。
 4. 为 val/test PearsonCorrCoef 添加 compute_on_cpu=True。
 5. 移除未使用的 self.train_pearson。
 ... (及所有历史修复) ...
)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from torchmetrics.regression import MeanSquaredError, PearsonCorrCoef
import numpy as np
import math
from typing import List, Dict, Any, Tuple, Union

# --- (修复: 移至全局作用域以解决 UnboundLocalError) ---
import torch._dynamo
from torchmetrics.functional.regression import pearson_corrcoef as pearson_fn

# --- (修复结束) ---


# 导入配置
try:
    from plan.cnn_encoder.conf.config import *
except ImportError:
    print("警告: 无法从 'conf.config' 导入配置。")
    print("将尝试从相对路径导入 (如果作为脚本运行)。")
    import sys
    import os

    MODEL_FILE_PATH = os.path.abspath(__file__)
    MODEL_DIR = os.path.dirname(MODEL_FILE_PATH)
    PROJECT_ROOT = os.path.dirname(MODEL_DIR)
    if PROJECT_ROOT not in sys.path:
        sys.path.insert(0, PROJECT_ROOT)
    try:
        from conf.config import *
    except ImportError as e:
        print(f"错误: 最终无法导入 'conf.config'。请检查 PYTHONPATH。")
        print(f"  PROJECT_ROOT: {PROJECT_ROOT}")
        raise e


# --- 1. 辅助函数 (特征工程) ---

@torch.no_grad()
def bucketize_tensor(x: torch.Tensor, boundaries: List[float]) -> torch.Tensor:
    """
    将张量分桶。
    """
    boundaries_tensor = torch.tensor(boundaries, device=x.device, dtype=x.dtype)
    x_contiguous = x.contiguous()
    return torch.bucketize(x_contiguous, boundaries_tensor)


@torch.no_grad()
def build_snv_mask(snv_idx: torch.Tensor,
                   L: int,
                   radii: List[int],
                   device: torch.device) -> torch.Tensor:
    """
    构建多尺度 SNV 掩码 'm' (来自 Plan §1.1)
    """
    B = snv_idx.shape[0]
    t = torch.arange(L, device=device, dtype=torch.float32).unsqueeze(0)  # [1, L]
    abs_dist = torch.abs(t - snv_idx.float().unsqueeze(1))
    total_mask = torch.zeros(B, L, device=device, dtype=torch.float32)
    for r in radii:
        mask_r = (1.0 - abs_dist / float(r)).clamp(min=0)
        total_mask += mask_r
    norm_factor = total_mask.sum(dim=1, keepdim=True) + 1e-6
    normalized_mask = total_mask / norm_factor
    return normalized_mask.unsqueeze(-1)  # [B, L, 1]


# --- 2. 核心 nn.Module 组件 ---

class DWSConvBlock(nn.Module):
    """
    深度可分离卷积块 (Depthwise-Separable Conv1D)
    """

    def __init__(self, in_c, out_c, kernel_size, stride, dilation, padding):
        super().__init__()
        self.d_conv = nn.Conv1d(
            in_c, in_c, kernel_size,
            stride=stride, padding=padding, dilation=dilation, groups=in_c
        )
        self.p_conv = nn.Conv1d(in_c, out_c, kernel_size=1)
        self.norm = nn.BatchNorm1d(out_c)
        self.act = nn.GELU()

    def forward(self, x):
        x = self.d_conv(x)
        x = self.p_conv(x)
        x = self.norm(x)
        x = self.act(x)
        return x


class SharedCNNStem(nn.Module):
    """
    共享 CNN 金字塔 (F_shared)
    """

    def __init__(self, in_c, d_out, strides, kernels, dilations):
        super().__init__()
        assert len(strides) == len(kernels) == len(dilations) == 3, "必须是 3 层 CNN"
        d_inter = [d_out // 2, d_out * 3 // 4, d_out]
        layers = []
        current_c = in_c
        for i in range(3):
            k, s, d = kernels[i], strides[i], dilations[i]
            padding = ((k - 1) * d) // 2
            block = DWSConvBlock(
                in_c=current_c, out_c=d_inter[i],
                kernel_size=k, stride=s, dilation=d, padding=padding
            )
            layers.append(block)
            current_c = d_inter[i]
        self.stem = nn.Sequential(*layers)

    def forward(self, x):
        x = x.permute(0, 2, 1).contiguous()
        x = self.stem(x)
        x = x.permute(0, 2, 1).contiguous()
        return x


class MLPHead(nn.Module):
    """
    读出头
    """

    def __init__(self, in_dim, hidden_dims, out_dim=1, dropout=0.1):
        super().__init__()
        layers = []
        current_dim = in_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(current_dim, h_dim))
            layers.append(nn.GELU())
            layers.append(nn.Dropout(dropout))
            current_dim = h_dim
        layers.append(nn.Linear(current_dim, out_dim))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x):
        return self.mlp(x)


# --- 3. 主模型 (LightningModule) ---

class Nov2Model(pl.LightningModule):
    """
    完整模型: CNN + Transformer Hybrid
    """

    def __init__(
            self,
            seq_length: int = SEQ_LENGTH,
            seq_length_downsampled: int = SEQ_LENGTH_DOWN_SAMPLED,  # (修复 hparams)
            cnn_d_model: int = CNN_D_MODEL,
            cnn_strides: List[int] = CNN_STRIDES,
            cnn_kernels: List[int] = CNN_KERNELS,
            cnn_dilations: List[int] = CNN_DILATIONS,
            d_diff_embed: int = D_DIFF_EMBED,
            d_model: int = D_MODEL_TRANSFORMER,
            alpha_snv: float = ALPHA_SNV_AMPLIFY,
            beta_snv: float = BETA_SNV_AMPLIFY,
            pos_rel_bins: List[float] = POS_REL_BINS,
            tss_dist_bins: List[float] = TSS_DIST_BINS,
            snv_mask_radii: List[int] = SNV_MASK_RADII,
            n_layers: int = TRANSFORMER_LAYERS,
            n_heads: int = TRANSFORMER_HEADS,
            d_ffn_mult: int = TRANSFORMER_D_FFN_MULT,
            local_window: int = TRANSFORMER_LOCAL_WINDOW,
            dropout: float = TRANSFORMER_DROPOUT,
            head_mlp_dims: List[int] = HEAD_MLP_DIMS,
            head_dropout: float = HEAD_DROPOUT,
            lr: float = LEARNING_RATE,
            weight_decay: float = WEIGHT_DECAY,
            use_sym_loss: bool = USE_ANTI_SYMMETRY_LOSS,
            w_pearson: float = LOSS_PEARSON_WEIGHT,
            w_sym: float = LOSS_SYM_WEIGHT
    ):
        super().__init__()
        self.save_hyperparameters()

        # --- 1. 共享 CNN 主干 (F_shared) ---
        self.cnn_stem = SharedCNNStem(
            in_c=4, d_out=cnn_d_model,
            strides=cnn_strides, kernels=cnn_kernels, dilations=cnn_dilations
        )
        self.total_stride = math.prod(cnn_strides)
        L_calc = self.hparams.seq_length // self.total_stride
        if L_calc != self.hparams.seq_length_downsampled:
            print(f"警告: hparams.seq_length_downsampled ({self.hparams.seq_length_downsampled}) 与 "
                  f"根据 L/strides ({L_calc}) 计算的值不匹配。将使用 hparams 中的值。")

        # --- 2. 差分嵌入 (E_diff) ---
        self.embed_xdiff_stem = SharedCNNStem(
            in_c=4, d_out=d_diff_embed,
            strides=cnn_strides, kernels=cnn_kernels, dilations=cnn_dilations
        )

        # --- 3. 差分融合与门控 ---
        self.fuse_linear = nn.Linear(cnn_d_model + d_diff_embed, d_model)
        self.gate_linear = nn.Linear(d_model, d_model)

        # --- 4. Patch Token 投影 ---
        self.patch_proj = nn.Linear(cnn_d_model + cnn_d_model + d_model, d_model)

        # --- 5. 嵌入层 ---
        self.n_pos_rel_bins = len(pos_rel_bins) + 1
        self.pos_rel_embed = nn.Embedding(self.n_pos_rel_bins, d_model)
        self.n_tss_dist_bins = len(tss_dist_bins) + 1
        self.tss_dist_embed = nn.Embedding(self.n_tss_dist_bins, d_model)

        # --- 6. 全局 Token ---
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))

        # --- 7. Transformer Encoder ---
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads,
            dim_feedforward=d_model * d_ffn_mult,
            dropout=dropout, activation=F.gelu,
            batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=n_layers,
            enable_nested_tensor=False
        )

        # --- 8. 读出头 ---
        self.mlp_head = MLPHead(
            in_dim=d_model * 3, hidden_dims=head_mlp_dims[1:],
            out_dim=1, dropout=head_dropout
        )

        # --- 9. 评估指标 ---
        self.train_mse = MeanSquaredError(squared=True)

        self.val_mse = MeanSquaredError(squared=True)
        self.val_pearson = PearsonCorrCoef(compute_on_cpu=True)
        self.test_mse = MeanSquaredError(squared=True)
        self.test_pearson = PearsonCorrCoef(compute_on_cpu=True)

        self.validation_step_outputs: List[Dict[str, Any]] = []
        self.test_step_outputs: List[Dict[str, Any]] = []

    def _create_attention_mask(self, L_prime: int, local_window: int, device: torch.device) -> torch.Tensor:
        """
        创建 Transformer 稀疏注意力掩码
        """
        N = 3 + L_prime
        mask = torch.ones(N, N, device=device, dtype=torch.bool)
        mask[:3, :] = False
        mask[:, :3] = False
        patch_indices = torch.arange(L_prime, device=device)
        local_mask = (patch_indices.unsqueeze(1) - patch_indices.unsqueeze(0)).abs() > local_window
        mask[3:, 3:] = local_mask
        return mask

    def _swap_batch(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """
        为 L_sym 交换 batch (只处理张量)
        """
        swapped_batch = batch.copy()
        swapped_batch['x_ref'] = batch['x_alt']
        swapped_batch['x_alt'] = batch['x_ref']
        return swapped_batch

    def forward(self, tensor_batch: Dict[str, Any]) -> torch.Tensor:
        """
        完整的前向传播。
        (重要): 'tensor_batch' 字典现在只包含张量。
        """
        x_ref = tensor_batch['x_ref']
        x_alt = tensor_batch['x_alt']
        tss_dist = tensor_batch['tss_dist']
        snv_idx = tensor_batch['snv_idx']

        B, L, _ = x_ref.shape
        L_prime = L // self.total_stride
        assert L_prime == self.hparams.seq_length_downsampled, "下采样长度不匹配"
        dev = x_ref.device

        # --- 1. 共享 CNN ---
        H_ref = self.cnn_stem(x_ref)
        H_alt = self.cnn_stem(x_alt)

        # --- 2. 差分特征 ---
        x_diff = x_alt - x_ref
        D = H_alt - H_ref
        E_diff = self.embed_xdiff_stem(x_diff)
        D_fuse_in = torch.cat([D, E_diff], dim=-1)
        D_fuse = self.fuse_linear(D_fuse_in)

        # --- 3. 动态特征工程 ---
        m_high_res = build_snv_mask(snv_idx, L, self.hparams.snv_mask_radii, dev)
        M_down = F.avg_pool1d(
            m_high_res.permute(0, 2, 1),
            kernel_size=self.total_stride, stride=self.total_stride
        ).permute(0, 2, 1)
        M_norm = M_down / (M_down.sum(dim=1, keepdim=True) + 1e-6)

        pos_rel_high_res = torch.arange(L, device=dev, dtype=torch.float32).unsqueeze(0) - snv_idx.float().unsqueeze(1)
        pos_rel_down = pos_rel_high_res[:, ::self.total_stride]
        pos_rel_buckets = bucketize_tensor(pos_rel_down, self.hparams.pos_rel_bins)
        PE_rel = self.pos_rel_embed(pos_rel_buckets)

        tss_dist_buckets = bucketize_tensor(tss_dist.float(), self.hparams.tss_dist_bins)
        TSS_emb = self.tss_dist_embed(tss_dist_buckets)

        # --- 4. 差分门控 (SNV 放大) ---
        gate_term = self.gate_linear(D_fuse)
        D_local = (1.0 + self.hparams.alpha_snv * M_norm) * D_fuse + self.hparams.beta_snv * gate_term

        # --- 5. Patch Token 构造 ---
        patch_in = torch.cat([H_ref, H_alt, D_local], dim=-1)
        P = self.patch_proj(patch_in)
        P = P + PE_rel

        # --- 6. 全局 Token 构造 ---
        CLS_token = self.cls_token.expand(B, -1, -1)
        TSS_token = TSS_emb.unsqueeze(1)
        SNV_token = (M_norm * D_local).sum(dim=1, keepdim=True)

        # --- 7. Transformer 输入 ---
        SEQ = torch.cat([CLS_token, SNV_token, TSS_token, P], dim=1)

        # --- 8. 注意力掩码 ---
        attn_mask = self._create_attention_mask(L_prime, self.hparams.local_window, dev)

        # --- 9. Transformer Encoder ---
        H_out = self.transformer(SEQ, mask=attn_mask)

        # --- 10. 读出头 ---
        h_cls = H_out[:, 0]
        h_snv = H_out[:, 1]
        h_tss = H_out[:, 2]
        head_in = torch.cat([h_snv, h_cls, h_tss], dim=-1)
        z_hat = self.mlp_head(head_in)

        return z_hat.squeeze(-1)

    # --- 11. 训练/验证/测试 逻辑 ---

    def on_train_epoch_start(self):
        self.train_mse.reset()

    def training_step(self,
                      batch_tuple: Tuple[Dict[str, torch.Tensor], Dict[str, Any]],
                      batch_idx: int) -> torch.Tensor:

        # (修复: P0 - 解包元组)
        tensor_batch, metadata_batch = batch_tuple

        z = tensor_batch['z']
        # 'tensor_batch' 只包含张量, 可以安全地传递给 'forward'
        z_hat_fwd = self.forward(tensor_batch)

        loss_mse = F.mse_loss(z_hat_fwd, z)
        total_loss = loss_mse
        log_dict = {}

        if self.hparams.use_sym_loss:
            swapped_batch = self._swap_batch(tensor_batch)
            with torch.no_grad():
                z_hat_rev = self.forward(swapped_batch)
            loss_sym = F.l1_loss(z_hat_fwd, -z_hat_rev)
            total_loss = total_loss + self.hparams.w_sym * loss_sym

            log_dict["train/loss_mse"] = loss_mse
            log_dict["train/loss_sym"] = loss_sym

        log_dict["train/loss"] = total_loss
        self.log_dict(log_dict, on_step=True, on_epoch=False, prog_bar=True, batch_size=z.shape[0])

        self.train_mse.update(z_hat_fwd.detach(), z.detach())

        return total_loss

    def on_train_epoch_end(self):
        self.log_dict({
            "train_epoch/mse": self.train_mse.compute()
        }, on_step=False, on_epoch=True)

    def validation_step(self,
                        batch_tuple: Tuple[Dict[str, torch.Tensor], Dict[str, Any]],
                        batch_idx: int):

        # (修复: P0 - 解包元组)
        tensor_batch, metadata_batch = batch_tuple

        z_hat = self.forward(tensor_batch)  # 'tensor_batch' 只包含张量
        z = tensor_batch['z']

        self.val_mse.update(z_hat, z)
        self.val_pearson.update(z_hat, z)

        output = {
            'preds': z_hat.detach(),
            'targets': z.detach(),
            'chrom': metadata_batch['chrom']  # (使用元数据)
        }
        self.validation_step_outputs.append(output)

    def on_validation_epoch_end(self):
        if not self.validation_step_outputs:
            print("警告: on_validation_epoch_end 收到空输出 (可能在 sanity check)。")
            self.val_mse.reset()
            self.val_pearson.reset()
            return

        val_mse_computed = self.val_mse.compute()
        val_pearson_computed = self.val_pearson.compute()

        self.log_dict({
            "val_all/mse": val_mse_computed,
            "val_all/pearson": val_pearson_computed
        }, on_step=False, on_epoch=True, prog_bar=True)

        self.val_mse.reset()
        self.val_pearson.reset()

        preds_all = torch.cat([o['preds'] for o in self.validation_step_outputs])
        targets_all = torch.cat([o['targets'] for o in self.validation_step_outputs])

        try:
            if self.validation_step_outputs[0]['chrom'] is None:
                print("警告: 'chrom' 键在 validation_step_outputs 中为 None，跳过按染色体聚合。")
                self.validation_step_outputs.clear()
                return

            chroms_all = np.concatenate([o['chrom'] for o in self.validation_step_outputs])
        except (ValueError, TypeError, IndexError):
            print("警告: on_validation_epoch_end 无法合并 chroms。")
            self.validation_step_outputs.clear()
            return

        chrom_logs = {}
        for chrom_name in TEST_CHROMOSOMES:
            mask = (chroms_all == chrom_name)
            if mask.sum() > 1:
                preds_chrom = preds_all[mask]
                targets_chrom = targets_all[mask]

                mse_chrom = F.mse_loss(preds_chrom, targets_chrom)
                # (修复: 禁用 dynamo, 在 cpu 上计算)
                with torch._dynamo.disable():
                    p_chrom = pearson_fn(preds_chrom.cpu(), targets_chrom.cpu())

                chrom_logs[f"val_{chrom_name}/mse"] = mse_chrom
                chrom_logs[f"val_{chrom_name}/pearson"] = p_chrom

        self.log_dict(chrom_logs, on_step=False, on_epoch=True)
        self.validation_step_outputs.clear()

    def test_step(self,
                  batch_tuple: Tuple[Dict[str, torch.Tensor], Dict[str, Any]],
                  batch_idx: int):

        # (修复: P0 - 解包元组)
        tensor_batch, metadata_batch = batch_tuple

        z_hat = self.forward(tensor_batch)
        z = tensor_batch['z']
        self.test_mse.update(z_hat, z)
        self.test_pearson.update(z_hat, z)
        self.test_step_outputs.append({
            'preds': z_hat.detach(),
            'targets': z.detach(),
            'chrom': metadata_batch['chrom']  # (使用元数据)
        })
        return z_hat

    def on_test_epoch_end(self):
        mse_all = self.test_mse.compute()
        pearson_all = self.test_pearson.compute()
        self.log_dict({
            "test_final/mse_all": mse_all,
            "test_final/pearson_all": pearson_all
        }, prog_bar=True)

        print("\n--- 最终测试结果 (Final Report) ---")
        print(f"  合并 (All) MSE:     {mse_all.item():.6f}")
        print(f"  合并 (All) Pearson: {pearson_all.item():.6f}")

        preds_all = torch.cat([o['preds'] for o in self.test_step_outputs])
        targets_all = torch.cat([o['targets'] for o in self.test_step_outputs])

        try:
            if not self.test_step_outputs or self.test_step_outputs[0]['chrom'] is None:
                print("警告: 'chrom' 键在 test_step_outputs 中为 None，跳过按染色体聚合。")
                self.test_step_outputs.clear()
                self.test_mse.reset()
                self.test_pearson.reset()
                return

            chroms_all = np.concatenate([o['chrom'] for o in self.test_step_outputs])
        except (ValueError, TypeError, IndexError):
            print("警告: on_test_epoch_end 无法合并 chroms。")
            self.test_step_outputs.clear()
            self.test_mse.reset()
            self.test_pearson.reset()
            return

        chrom_logs = {}
        for chrom_name in TEST_CHROMOSOMES:
            mask = (chroms_all == chrom_name)
            if mask.sum() > 1:
                preds_chrom = preds_all[mask]
                targets_chrom = targets_all[mask]

                mse_chrom = F.mse_loss(preds_chrom, targets_chrom)
                # (修复: 禁用 dynamo, 在 cpu 上计算)
                with torch._dynamo.disable():
                    p_chrom = pearson_fn(preds_chrom.cpu(), targets_chrom.cpu())

                chrom_logs[f"test_final_{chrom_name}/mse"] = mse_chrom
                chrom_logs[f"test_final_{chrom_name}/pearson"] = p_chrom
                print(f"  - {chrom_name} MSE:     {mse_chrom.item():.6f}")
                print(f"  - {chrom_name} Pearson: {p_chrom.item():.6f}")

        self.log_dict(chrom_logs)
        self.test_step_outputs.clear()
        self.test_mse.reset()
        self.test_pearson.reset()

    def configure_optimizers(self) -> Dict[str, Any]:
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.hparams.lr,
            weight_decay=self.hparams.weight_decay
        )

        if hasattr(self, 'trainer'):
            t_max = self.trainer.max_epochs
            total_steps = self.trainer.estimated_stepping_batches
        else:
            t_max = MAX_EPOCHS
            total_steps = 1000
            print("警告: 'trainer' 尚未附加。为 LR 调度器使用默认 T_max。")

        if SCHEDULER_TYPE == "CosineAnnealing":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=t_max, eta_min=self.hparams.lr / 50
            )
        elif SCHEDULER_TYPE == "OneCycleLR":
            scheduler = torch.optim.lr_scheduler.OneCycleLR(
                optimizer, max_lr=self.hparams.lr, total_steps=total_steps
            )
        else:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=t_max
            )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
                "monitor": "val_all/pearson"
            }
        }


if __name__ == '__main__':
    """
    测试脚本
    """
    print(f"--- 正在测试 Nov2Model ---")

    model = Nov2Model()
    print(f"模型实例化成功。总参数量: {sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.2f} M")

    B = 2
    L = SEQ_LENGTH
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    print(f"模型已移动到: {device}")

    # (修复: 模拟 Dataloader 的 (tensor, meta) 元组输出)
    tensor_batch_test = {
        'x_ref': torch.rand(B, L, 4, device=device),
        'x_alt': torch.rand(B, L, 4, device=device),
        'z': torch.randn(B, device=device),
        'tss_dist': torch.tensor([-150, 10240], dtype=torch.int64, device=device),
        'snv_idx': torch.tensor([SNV_IDX_POSITIVE_STRAND, SNV_IDX_NEGATIVE_STRAND], dtype=torch.int64, device=device),
    }
    metadata_batch_test = {
        'chrom': ['chr1', 'chr1'],
        'strand': ['+', '-']
    }

    print(f"\n创建虚拟批次:")
    print(f"  x_ref 形状: {tensor_batch_test['x_ref'].shape}")
    print(f"  snv_idx: {tensor_batch_test['snv_idx']}")

    try:
        model.eval()
        # 编译模型 (模拟 trainer.fit())
        compiled_model = torch.compile(model)

        with torch.no_grad():
            # (修复: 只传递 tensor_batch)
            z_hat = compiled_model(tensor_batch_test)

        print(f"\n--- 前向传播成功 ---")
        print(f"  输出 z_hat 形状: {z_hat.shape}")
        print(f"  输出 z_hat: {z_hat.cpu().numpy()}")
        assert z_hat.shape == (B,), "输出形状不正确"

        print("\n--- 测试 L_sym 逻辑 ---")
        swapped_batch = model._swap_batch(tensor_batch_test.copy())
        with torch.no_grad():
            z_hat_fwd = compiled_model(tensor_batch_test.copy())
            z_hat_rev = compiled_model(swapped_batch)
        print(f"  f(alt, ref) = {z_hat_fwd.cpu().numpy()}")
        print(f"  f(ref, alt) = {z_hat_rev.cpu().numpy()}")
        loss_sym = F.l1_loss(z_hat_fwd, -z_hat_rev)
        print(f"  L_sym (L1) = {loss_sym.item():.4f}")

        print("\n--- 模型测试通过 ---")

    except Exception as e:
        print(f"\n--- 前向传播失败 ---")
        print(e)
        import traceback

        traceback.print_exc()

