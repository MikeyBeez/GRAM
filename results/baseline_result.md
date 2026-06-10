# TRM Sudoku-Extreme baseline - result

Run: arch=trm, mlp_t, pos_encodings=none, L_layers=2, H_cycles=3, L_cycles=6, batch=128, EMA, 390,625 steps, 10 evals, ~22.7 h on an RTX 5070 Ti.

Offline evaluation of the final checkpoint (step_390620) on 5,120 held-out test puzzles:

- test exact-accuracy: 0.7348
- test per-cell accuracy: 0.9022
- train exact-accuracy (final): ~0.75

Train/test gap ~1.5 points => the model generalizes; it learned to solve held-out Sudoku rather than memorize the 1,000 base puzzles. Paper target for this config is ~87%; the difference is attributed to the reduced batch size (128 vs the larger default) needed to fit a 16 GB card.
