"""Kiểm tra nhanh môi trường AI cục bộ (Python, PyTorch, CUDA GPU)."""
import sys
import torch
import torchvision
import sklearn
import cv2
import pydicom
import matplotlib
import numpy as np

print("Python:", sys.version.split()[0])
print("PyTorch:", torch.__version__)
print("Torchvision:", torchvision.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    idx = 0
    props = torch.cuda.get_device_properties(idx)
    print(f"GPU {idx}: {props.name} ({props.total_memory / 1e9:.2f} GB VRAM)")
    # Benchmark nhẹ nhân ma trận fp16 trên GPU
    a = torch.randn(1024, 1024, device="cuda", dtype=torch.float16)
    b = torch.randn(1024, 1024, device="cuda", dtype=torch.float16)
    _ = a @ b
    torch.cuda.synchronize()
    print("GPU smoke test: OK")
print("scikit-learn:", sklearn.__version__)
print("opencv:", cv2.__version__)
print("pydicom:", pydicom.__version__)
print("numpy:", np.__version__)
print("matplotlib:", matplotlib.__version__)
