#!/bin/bash
# GRAM run — identical to the TRM baseline except arch=trm_gram, with native W&B (mikeybee).
cd ~/Code/GRAM/code/TinyRecursiveModels
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
~/Code/GRAM/.venv/bin/python -u pretrain.py \
  arch=trm_gram \
  data_paths="[data/sudoku-extreme-1k-aug-1000]" \
  evaluators="[]" \
  epochs=50000 eval_interval=5000 \
  global_batch_size=128 \
  lr=1e-4 puzzle_emb_lr=1e-4 weight_decay=1.0 puzzle_emb_weight_decay=1.0 \
  arch.mlp_t=True arch.pos_encodings=none \
  arch.L_layers=2 arch.H_cycles=3 arch.L_cycles=6 \
  arch.gram=True arch.loss.kl_weight=1e-4 \
  ema=True \
  +run_name=gram_sudoku
