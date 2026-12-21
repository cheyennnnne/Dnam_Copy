# DNA 突变效应预测数据集与读取说明

## 1. 任务与数据概览

- 目标：输入 `(x_ref, x_alt)` 的 DNA one-hot 窗口序列（长度 20480，突变居中），回归突变对表达的效应 `z∈ℝ`（正上调，负下调）。
- 数据构成：
  - TFRecord 主样本：`x_ref, x_alt, z, gene_id, transcript_id, chrom, mutation_pos, strand, tss_dist`
  - 注释表：`variant_info.tsv`
  - 基因表：`gene_info.tsv`

## 2. 目录结构（示例）

```
dataset/
├─ data/                  # TFRecord 分染色体文件
│   ├─ chr20.tfr
│   └─ chr21.tfr
├─ annotation/
│   ├─ variant_info.tsv   # chrom pos ref alt gene gene_id transcript_id strand tss_dist z
│   └─ gene_info.tsv      # chrom pos strand gene gene_id transcript_id transcript_type
└─ scripts/
    ├─ dataset_tfr_tfonly.py
    └─ check_tfr_tf.py
```

## 3. 字段与格式

### 3.1 TFRecord 样本

| 字段            | 类型        | 含义                                          |
| --------------- | ----------- | --------------------------------------------- |
| `x_ref`         | bytes→[L,4] | 突变前 one-hot，`tf.io.serialize_tensor` 编码 |
| `x_alt`         | bytes→[L,4] | 突变后 one-hot，同上                          |
| `z`             | float32     | 表达效应标签                                  |
| `gene_id`       | string      | Ensembl 基因 ID                               |
| `transcript_id` | string      | 转录本 ID                                     |
| `chrom`         | string      | 染色体                                        |
| `mutation_pos`  | int64       | 突变的基因组坐标（1-based）                   |
| `strand`        | string/int  | 链信息，数据中出现 `+/-` 或 `±1`              |
| `tss_dist`      | int64       | 相对 TSS 距离（bp，负值为上游）               |

> One-hot 顺序：`[A,C,G,T]`，窗口长度 `L=20480`。

### 3.2 注释表

- `gene_info.tsv`
   `chrom  pos  strand  gene  gene_id  transcript_id  transcript_type`
- `variant_info.tsv`
   `chrom  pos  ref  alt  gene  gene_id  transcript_id  strand  tss_dist  z`

## 4. 读取实现（PyTorch 训练用）

> 直接用 TensorFlow 的 TFRecord 读取与 `parse_tensor` 反序列化，产出 PyTorch 张量；无需第三方 `tfrecord` 库。

```
dataset_tfr_tfonly.py
import torch, tensorflow as tf, pandas as pd
from torch.utils.data import IterableDataset

_SPEC = {
    "x_ref": tf.io.FixedLenFeature([], tf.string),
    "x_alt": tf.io.FixedLenFeature([], tf.string),
    "gene_id": tf.io.FixedLenFeature([], tf.string),
    "transcript_id": tf.io.FixedLenFeature([], tf.string),
    "chrom": tf.io.FixedLenFeature([], tf.string),
    "mutation_pos": tf.io.FixedLenFeature([], tf.int64),
    "strand": tf.io.FixedLenFeature([], tf.string),
    "tss_dist": tf.io.FixedLenFeature([], tf.int64),
    "z": tf.io.FixedLenFeature([], tf.float32),
}

def _parse(rec):
    ex = tf.io.parse_single_example(rec, _SPEC)
    xr = tf.io.parse_tensor(ex["x_ref"], out_type=tf.float32)  # [L,4]
    xa = tf.io.parse_tensor(ex["x_alt"], out_type=tf.float32)
    return xr, xa, ex

def _tfds(files, comp):  # comp in {"ZLIB", None}
    return tf.data.TFRecordDataset(files, compression_type=comp).map(_parse)

class SNVTFRecordDatasetTF(IterableDataset):
    def __init__(self, files, expect_len=20480):
        self.files = files if isinstance(files, (list,tuple)) else [files]
        self.expect_len = expect_len
    def __iter__(self):
        for comp in ("ZLIB", None):
            try:
                for xr, xa, ex in _tfds(self.files, comp):
                    xr, xa = xr.numpy(), xa.numpy()
                    yield {
                        "x_ref": torch.from_numpy(xr),
                        "x_alt": torch.from_numpy(xa),
                        "z": float(ex["z"].numpy()),
                        "gene_id": ex["gene_id"].numpy().decode(),
                        "transcript_id": ex["transcript_id"].numpy().decode(),
                        "chrom": ex["chrom"].numpy().decode(),
                        "strand": ex["strand"].numpy().decode(),
                        "tss_dist": int(ex["tss_dist"].numpy()),
                        "mutation_pos": int(ex["mutation_pos"].numpy()),
                    }
                return
            except Exception:
                if comp is None: raise
                continue

def load_gene_info(p): return pd.read_csv(p, sep="\t", dtype=str)
def load_variant_info(p): return pd.read_csv(p, sep="\t")
```

最小核查脚本 `check_tfr_tf.py`

```python
from pprint import pprint
import numpy as np
from dataset_tfr_tfonly import SNVTFRecordDatasetTF

FILES = ["../data/chr21.tfr"]  # 修改为你的路径
L = 20480
ds = SNVTFRecordDatasetTF(FILES, expect_len=L)

def find_diffs(xr, xa):  # [L,4] vs [L,4]
    return np.where(np.any(xr.numpy() != xa.numpy(), axis=1))[0]

for i, s in enumerate(ds):
    xr, xa = s["x_ref"], s["x_alt"]
    center = L // 2
    diffs = find_diffs(xr, xa)
    if diffs.size:
        nearest = int(diffs[np.argmin(np.abs(diffs - center))])
        rec = {
            "shape": tuple(xr.shape),
            "z": s["z"],
            "gene_id": s["gene_id"],
            "transcript_id": s["transcript_id"],
            "chrom": s["chrom"],
            "strand": {'1':'+','+1':'+','+':'+','-1':'-','-':'-'}.get(s["strand"], s["strand"]),
            "tss_dist": s["tss_dist"],
            "mutation_pos": s["mutation_pos"],
            "nearest_diff_idx": nearest,
            "nearest_diff_is_center": nearest == center,
            "nearest_diff_is_center-1": nearest == center-1,
            "genome_pos@nearest": s["mutation_pos"] + (nearest - center),
        }
    else:
        rec = {"shape": tuple(xr.shape), "note": "no diff found", **{k:s[k] for k in ["z","gene_id","transcript_id","chrom","strand","tss_dist","mutation_pos"]}}
    print(f"--- sample {i} ---"); pprint(rec)
    if i >= 4: break
```

## 5. 一致性验证结论（来自你的运行）

- `shape == (20480,4)`，字段齐全。
- **差异仅 1 行**，且 `nearest_diff_idx == center-1` 恒为真。
- 推断坐标：`genome_pos@nearest = mutation_pos - 1`。即窗口中心对齐 `mutation_pos`，而突变碱基写在中心左一位（off-by-one）。
- `strand` 出现 `-1`，已规范化为 `'-'` 使用。

> 训练时建议以 **中心±1** 作为突变位置掩码，或将序列右移一位对齐到中心。

## 6. 训练输入打包建议

- Siamese/差分头：`f(x_alt) - f(x_ref) → z`。
- 或拼接：`concat(x_ref, x_alt, pos_mask)`，其中 `pos_mask` 仅在中心-1 处为 1。
- 长程建模：CNN+Dilated 或 Transformer（Enformer-style）均可；20480 需下采样或局部注意力。

## 7. 依赖与环境

- `python>=3.9`
- `torch>=2.0`
- `tensorflow==2.15.*`（CPU 版即可；仅用于 TFRecord 读取与 `parse_tensor`）
- `pandas`

可选静音：

```
Windows: set TF_ENABLE_ONEDNN_OPTS=0
Linux:   export TF_ENABLE_ONEDNN_OPTS=0
```

## 8. 常见问题

- 读取报错或溢出：不要用第三方 `tfrecord` 读取 ZLIB；改用 TensorFlow 原生 `TFRecordDataset(..., compression_type="ZLIB")`。
- `strand` 为 `±1`：训练前统一映射为 `+/-`。
- 变体不在中心：本数据为 **center-1 对齐**，按第 5 节处理。

------

如需，我可以再给一键脚本把 `.tfr → .npz/.parquet` 离线转换，训练阶段彻底不依赖 TensorFlow。