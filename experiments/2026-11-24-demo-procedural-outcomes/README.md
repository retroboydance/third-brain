# Planning in unseen procedural mazes: a success and a failure per model

World models `experiments/2026-11-23-m4-variants-stage2-procedural-reflect0.1-centred-4` (seed 0), distance heads `experiments/2026-11-23-distance-heads-stage2-procedural-reflect0.1-layout`, held-out mazes (maze_seed 1), CEM H = 16, replanning every step. 8 mazes with shortest routes 6–24 steps, taken in order; the GIF shows each model's first success and first failure.

| model | maze 1 (13) | maze 2 (16) | maze 3 (16) | maze 4 (6) | maze 5 (20) | maze 6 (6) | maze 7 (7) | maze 8 (12) |
|---|---|---|---|---|---|---|---|---|
| P0 (standard memory) | ✗ 100 | ✗ 100 | ✗ 100 | ✗ 100 | not run | ✓ 4 | ✓ 7 | not run |
| P3+ (Gaussian memory) | ✗ 100 | not run | not run | ✓ 5 | not run | ✓ 5 | ✓ 9 | not run |

`mazes.gif`, `final.png`.
