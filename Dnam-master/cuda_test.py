import torch

print(f"Torch Version: {torch.__version__}")
print(f"CUDA version: {torch.version.cuda}")
print(f"CUDA device: {torch.device('cuda')}")
print(f"CUDA is available: {torch.cuda.is_available()}")