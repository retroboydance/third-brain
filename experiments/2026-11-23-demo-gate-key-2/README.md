# Maze demo (for non-specialists)

World models from `experiments/2026-11-23-m4-variants-stage2-gate_key-reflect0.1` (seed 0), distance heads from `experiments/2026-11-23-distance-heads-stage2-gate_key-reflect0.1`. One episode, start (0.65, 0.78), goal (0.3, 0.78); shortest route 26 steps. Planner: CEM, H = 16, 256 samples, replanning every step. Visualisation run; no hypothesis tested. One hand-picked episode: see the planning experiments for success rates.

| panel | reached | steps |
|---|---|---|
| Standard memory (P0) · symmetric distance | no | 80 |
| Gaussian-preserving memory (P3+) · symmetric distance | no | 80 |
| Standard memory (P0) · asymmetric distance | yes | 35 |
| Gaussian-preserving memory (P3+) · asymmetric distance | yes | 31 |

GIFs: `maze_all.gif`, `maze_<model>.gif`.

P3 + innovation added: same pattern (symmetric: not reached in 80 steps, stuck at the gate; asymmetric: 31 steps).
