# Maze demo (for non-specialists)

World models from `experiments/2026-11-23-m4-variants-stage2-gate_key-reflect0.1` (seed 0), distance heads from `experiments/2026-11-23-distance-heads-stage2-gate_key-reflect0.1`. One episode, start (0.75, 0.5), goal (0.25, 0.5); shortest route 23 steps. Planner: CEM, H = 16, 256 samples, replanning every step. Visualisation run; no hypothesis tested. One hand-picked episode: see the planning experiments for success rates.

| panel | reached | steps |
|---|---|---|
| Standard memory (P0) · symmetric distance | yes | 26 |
| Gaussian-preserving memory (P3+) · symmetric distance | yes | 28 |
| Standard memory (P0) · asymmetric distance | yes | 33 |
| Gaussian-preserving memory (P3+) · asymmetric distance | yes | 28 |

GIFs: `maze_all.gif`, `maze_<model>.gif`.

P3 + innovation added: both distances reach the goal in 28 steps.
