

### 1. PyTorch (.pt) 数据加载接口 (简明版)



#### A. 如何加载数据

使用 `torch.load()` 加载文件。推荐使用 `map_location='cpu'` 以避免在加载时占用 GPU 显存。

Python

```
import torch

# 文件路径
pt_file_path = "../dataset/pytorch/train/chr1.pt"

# 加载数据字典到 CPU
data_dict = torch.load(pt_file_path, map_location='cpu')
```



#### B. 数据接口 (API)

加载后得的 `data_dict` 是一个 Python 字典，包含以下键：

> **符号说明:**
>
> - `N`: 样本数 (例如 5000)
> - `L`: 固定序列长度 (例如 20480)

- `'x_ref'`
  - **类型:** `torch.Tensor`
  - **形状:** `[N, L, 4]` (例如 `[5000, 20480, 4]`)
  - **Dtype:** `torch.float32`
- `'x_alt'`
  - **类型:** `torch.Tensor`
  - **形状:** `[N, L, 4]`
  - **Dtype:** `torch.float32`
- `'z'`
  - **类型:** `torch.Tensor`
  - **形状:** `[N]`
  - **Dtype:** `torch.float32`
- `'tss_dist'`, `'mutation_pos'`
  - **类型:** `torch.Tensor`
  - **形状:** `[N]`
  - **Dtype:** `torch.int64`
- `'gene_id'`, `'transcript_id'`, `'strand'`, `'chrom'`
  - **类型:** `List[str]`
  - **长度:** `N`
- `'meta'`
  - **类型:** `dict`
  - **描述:** 元信息，包含 `'num_samples'` (即 `N`), `'source_tfr'` 等。



#### C. 如何访问单个样本

直接通过索引 `idx` 访问。

Python

```
# 假设 data_dict 已加载

# 1. 获取样本总数 (推荐方式)
num_samples = data_dict['meta']['num_samples']
print(f"文件 {pt_file_path} 包含 {num_samples} 个样本。")

# 2. 访问第 0 个样本 (idx=0)
idx = 0

# 访问张量数据
x_ref_0 = data_dict['x_ref'][idx]      # 形状 [L, 4]
z_0 = data_dict['z'][idx].item()       # 获取标量值

# 访问列表数据
gene_id_0 = data_dict['gene_id'][idx]  # 这是一个 str

print(f"样本 0 的 Gene ID: {gene_id_0}, Z-score: {z_0}")
print(f"样本 0 的 x_ref 形状: {x_ref_0.shape}")
```

------

