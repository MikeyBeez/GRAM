"""Pure-PyTorch AdamATan2 shim (eps-free Adam; update = -lr*a*atan2(mhat, b*sqrt(vhat))).
Drop-in for `from adam_atan2 import AdamATan2` so TRM trains without the CUDA-ext package
(pop has no nvcc). Decoupled (AdamW-style) weight decay. a=4/pi, b=1 per the adam-atan2 variant."""
import torch
from torch.optim.optimizer import Optimizer

class AdamATan2(Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.95), weight_decay=0.0,
                 a=1.2732395447351628, b=1.0):
        defaults = dict(lr=lr, betas=betas, weight_decay=weight_decay, a=a, b=b)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for g in self.param_groups:
            lr, (b1, b2), wd, a, b = g["lr"], g["betas"], g["weight_decay"], g["a"], g["b"]
            for p in g["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                st = self.state[p]
                if not st:
                    st["step"] = 0
                    st["m"] = torch.zeros_like(p)
                    st["v"] = torch.zeros_like(p)
                m, v = st["m"], st["v"]
                st["step"] += 1
                t = st["step"]
                if wd != 0:
                    p.mul_(1.0 - lr * wd)
                m.mul_(b1).add_(grad, alpha=1.0 - b1)
                v.mul_(b2).addcmul_(grad, grad, value=1.0 - b2)
                mhat = m / (1.0 - b1 ** t)
                vhat = v / (1.0 - b2 ** t)
                update = torch.atan2(mhat, b * vhat.sqrt())
                p.add_(update, alpha=-lr * a)
        return loss
