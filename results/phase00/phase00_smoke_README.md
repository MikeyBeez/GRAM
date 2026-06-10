# Phase 00 — Environment Smoke Test

**Result: PASS.** The GRAM env on pop-os (RTX 5070 Ti) runs torch+CUDA with a real forward/backward step.

| Check | Result |
|---|---|
| torch / CUDA | 2.13.0.dev20260603+cu130, CUDA available |
| device | RTX 5070 Ti, cap (12,0), 16.6 GB |
| matmul (1024^2) | ok, 0.105 s |
| MLP fwd/bwd/AdamW (30 steps) | loss 2.33 -> 0.25, grads finite |
| peak GPU mem | 76.3 MB |
| TRM repo | present, pretrain.py found |

## Notes / open issues
- Env: /home/bard/Code/GRAM/.venv (torch nightly cu130, einops, hydra, omegaconf, etc.).
- `adam-atan2` did NOT install (PyPI version-metadata mismatch + needs nvcc). P1 will use AdamW or a small pure-pytorch atan2 reimpl.
- Next time: reuse ~/Code/HRS/.venv instead of a fresh torch install (per gpu-project-env-setup protocol).

## Files
- experiments/phase00_smoke.py
- results/phase00/phase00_smoke_README.md

## Open questions / next
- P1: implement GRAM stochastic latent transition (h = u + eps, eps ~ N(mu_theta, sigma_theta)) + variational KL on the TRM baseline; Sudoku-Extreme smoke train to confirm loss + KL behave.
