"""Report exactly which interpreter and which torch a *script* invocation gets."""
import os
import sys

print("sys.executable :", sys.executable)
print("sys.prefix     :", sys.prefix)
print("sys.base_prefix:", sys.base_prefix)
print("CUDA_VISIBLE_DEVICES:", repr(os.environ.get("CUDA_VISIBLE_DEVICES")))
print()

import torch
print("torch.__version__ :", torch.__version__)
print("torch.__file__    :", torch.__file__)
print("cuda.is_available :", torch.cuda.is_available())
print("cuda device count :", torch.cuda.device_count())
print()

try:
    from qwarm.utils.device import resolve_device
    print("resolve_device('auto') ->", resolve_device("auto"))
except Exception as e:
    print("qwarm import FAILED:", type(e).__name__, e)

print()
print("sys.path[:6]:")
for p in sys.path[:6]:
    print("   ", p)
