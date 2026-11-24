# Imagination side by side: grid-P0, grid-P3

Runs: `experiments/2026-11-23-grid-wm-local0-per_position-K4-s0-2`, `experiments/2026-11-24-grid-wm-local0-vp-per_position-K4-s0`. Held-out evaluation episodes [0, 1, 2, 3, 4, 5] (key 778), 32 steps open loop from frame 0 with the true actions, decoded by the nearest training-maze patch.

Mean position error in these episodes at k = 8 / 16 / 32: grid-P0 0.031 / 0.048 / 0.132; grid-P3 0.050 / 0.087 / 0.105.

`imagination_compare.gif`.
