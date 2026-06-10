# GRAM: recursive reasoning on a single consumer GPU

A from-scratch reproduction of **Tiny Recursive Models (TRM)** plus a **GRAM-style stochastic-guidance** extension, trained on one **NVIDIA RTX 5070 Ti (16 GB)**.

## Result (TRM baseline, Sudoku-Extreme)

- **Test exact-accuracy: 73.5%** (per-cell 90.2%) on 5,120 held-out puzzles
- Train exact ~75% -> train/test gap ~1.5 pts, so the model **generalizes** rather than memorizing the 1,000 base puzzles
- ~5M parameters, ~22.7 h on one 5070 Ti
- The paper reports ~87% for this config; the gap is from `global_batch_size=128` (reduced from the default to fit 16 GB)

## What is here

- `gram/trm_gram.py` - TRM + a stochastic-guidance head: after the high-level update `u`, sample `h = u + eps`, `eps ~ N(mu(state), sigma(state))`, trained with a KL term (the GRAM idea: explore multiple latent trajectories instead of one deterministic path)
- `gram/act_gram_loss_head.py` - loss head adding the KL term
- `gram/trm_gram.yaml` - arch config for the GRAM variant
- `gram/adam_atan2.py` - pure-PyTorch AdamATan2 shim (the original needs nvcc)
- `gram/eval_test.py` - offline test-set evaluation from a checkpoint
- `experiments/` - smoke tests and early toy experiments
- `notes/` - design notes for the in-progress "generate-the-experts" PEER project
- `results/` - baseline result writeup

## Upstream

Built on the TRM codebase (SamsungSAILMontreal/TinyRecursiveModels). Clone it into `code/`, drop the `gram/` files into place, build the Sudoku-Extreme dataset, and train with `arch=trm_gram`. See `train_*.sh`.

## Status

TRM baseline: done and generalizing (73.5%). GRAM variant: built and smoke-tested; head-to-head comparison vs the baseline is the next run.
