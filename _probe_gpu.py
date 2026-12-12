"""Prove real GPU compute works on this card, not just that CUDA reports available."""
import time
import torch

print("device name :", torch.cuda.get_device_name(0))
print("capability  :", torch.cuda.get_device_capability(0), "(RTX 5080 Blackwell = (12, 0))")
print("arch list   :", torch.cuda.get_arch_list())
print()

# Real kernel launch - this is what fails if sm_120 is unsupported.
a = torch.randn(4096, 4096, device="cuda")
b = torch.randn(4096, 4096, device="cuda")
torch.cuda.synchronize()
t0 = time.perf_counter()
for _ in range(10):
    c = a @ b
torch.cuda.synchronize()
dt = time.perf_counter() - t0
print("10x 4096^2 matmul on GPU: %.3fs" % dt)
print("result finite:", bool(torch.isfinite(c).all().item()))
print("mem allocated: %.0f MiB" % (torch.cuda.memory_allocated() / 2**20))
print()

import torch_geometric
from torch_geometric.nn import SAGEConv
print("torch_geometric:", torch_geometric.__version__)
conv = SAGEConv(16, 32).cuda()
x = torch.randn(100, 16, device="cuda")
ei = torch.randint(0, 100, (2, 400), device="cuda")
out = conv(x, ei)
print("SAGEConv on GPU ->", tuple(out.shape), "device:", out.device)
print("finite:", bool(torch.isfinite(out).all().item()))
print()

from qwarm.utils.device import resolve_device
print("qwarm resolve_device('auto') ->", resolve_device("auto"))
print()
print("GPU SMOKE TEST PASSED")
