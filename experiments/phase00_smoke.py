"""GRAM P0 smoke test: confirm torch+CUDA + a real fwd/bwd step on the 5070 Ti.
Env sanity only (no TRM model import yet -- that is P1)."""
import sys, time, torch, torch.nn as nn, torch.nn.functional as F
print("torch", torch.__version__, "| cuda_available", torch.cuda.is_available())
assert torch.cuda.is_available(), "CUDA not available!"
dev = torch.device("cuda")
print("device:", torch.cuda.get_device_name(0),
      "| capability", torch.cuda.get_device_capability(0),
      "| total_mem_GB", round(torch.cuda.get_device_properties(0).total_memory/1e9, 2))
# 1) matmul on GPU
a = torch.randn(1024, 1024, device=dev); b = torch.randn(1024, 1024, device=dev)
t0 = time.time(); c = (a @ b).sum(); torch.cuda.synchronize()
print(f"matmul ok: sum={float(c):.1f} in {time.time()-t0:.3f}s")
# 2) tiny MLP forward+backward+optimizer step
net = nn.Sequential(nn.Linear(128,256), nn.GELU(), nn.Linear(256,10)).to(dev)
opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
x = torch.randn(64,128, device=dev); y = torch.randint(0,10,(64,), device=dev)
loss0 = None
for step in range(30):
    opt.zero_grad(); loss = F.cross_entropy(net(x), y); loss.backward(); opt.step()
    if step == 0: loss0 = loss.item()
g = next(net.parameters()).grad
print(f"mlp fwd/bwd ok: loss {loss0:.4f} -> {loss.item():.4f} | grads_finite={bool(torch.isfinite(g).all())}")
print(f"peak_gpu_mem_MB={torch.cuda.max_memory_allocated()/1e6:.1f}")
import os
trm = os.path.expanduser("~/Code/GRAM/code/TinyRecursiveModels")
print("TRM repo present:", os.path.isdir(trm), "| has pretrain.py:", os.path.isfile(os.path.join(trm,"pretrain.py")))
print("SMOKE_OK")
