# GRAM reproduction — design notes

Paper: arXiv 2605.19376 "Generative Recursive Reasoning" (Baek, Jo, Kim, Ren, Bengio, Ahn, 2026)
Project: https://ahn-ml.github.io/gram-website/  | Official code: NOT YET RELEASED ("coming soon")
Foundation: TRM (SamsungSAILMontreal/TinyRecursiveModels) in code/ — GRAM is explicitly TRM + stochastic guidance.

## What GRAM changes vs TRM (the whole idea)
TRM/RRM = deterministic iterative latent refinement with a shared transition fn -> one trajectory, one prediction.
GRAM = make the latent transition STOCHASTIC, train with amortized variational inference, then scale at
inference along TWO axes: depth (recursion steps) and width (parallel trajectory samples).

Core transition (per recursion step t):
  - K low-level refinements of latent z via f_L (same as TRM)
  - high-level update f_H produces a DETERMINISTIC proposal u_t (same as TRM)
  - ADD learnable stochastic guidance: h_t = u_t + eps_t,  eps_t ~ N(mu_theta(state), sigma_theta(state))
        mu  = state-dependent direction (the "guidance")
        sigma = exploration amount
Ablations (paper): removing stochasticity -> 0% (total fail); removing guidance -> ok on Sudoku but
collapses on multi-solution N-Queens (50%). Both pieces are necessary. Naive randomness on TRM does NOT help
=> gains come from the variational framework, not mere noise.

## Training (amortized VI)
- ELBO: reconstruction (answer prediction loss, TRM-style deep supervision over steps) + KL term.
- Need an approximate posterior q(eps | x, y*, state) used during training; prior p(eps | state) at inference.
- Keep TRM deep-supervision + ACT/halting if present.

## Inference
- depth: vary number of recursive transitions (train 16, can push higher at test).
- width: sample N latent trajectories in parallel (batch them), select best.
- selection: Latent Process Reward Model (LPRM) predicts output correctness from latent state.
- headline: Sudoku-Extreme 97.0% with N=20 @16 iters vs TRM 90.5% @320 iters; 10.9M params.

## Implementation plan over the TRM repo
TRM files: models/ (the recursive net), pretrain.py (train loop), puzzle_dataset.py, config/, dataset/ builders.
- P0 (smoke): unmodified TRM model — forward+backward on GPU, Sudoku-Extreme small. Confirms env.
- P1: locate the high-level update in models/; add a guidance head (mu, logsigma) + h = u + eps.
- P2: add posterior net q + KL term to the loss; verify train loss + KL behave; stochasticity on.
- P3: parallel trajectory sampling at inference (N samples in batch dim); accuracy vs N curve.
- P4: LPRM trajectory selector; compare depth-scaling vs width-scaling at matched compute.
- Baseline to beat: TRM @ high iters. Headline metric: Sudoku-Extreme test accuracy.

## Hardware
pop-os, RTX 5070 Ti, 16GB. Sudoku-Extreme small (7-11M params) fits. ARC is tighter (watch batch size).
Env: ~/Code/GRAM/.venv, torch nightly cu130 (matches box). adam-atan2 may fail without nvcc -> fall back to AdamW.
