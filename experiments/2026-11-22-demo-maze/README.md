# Maze demo (for non-specialists)

World models from `experiments/2026-11-22-m4-variants-stage2-serpentine` (seed 0), distance heads from `experiments/2026-11-22-distance-heads-stage2-serpentine`. One episode, start (0.62, 0.5), goal (0.9, 0.1); shortest route 24 steps. Planner: CEM, H = 16, 256 samples, replanning every step. Visualisation run; no hypothesis tested. One hand-picked episode: see the planning experiments for success rates.

| panel | reached | steps |
|---|---|---|
| Standard memory (P0) | yes | 34 |
| Gaussian-preserving memory (P3+) | yes | 33 |
| No memory | yes | 41 |
| Old method: latent distance (P0) | no | 150 |

GIFs: `maze_all.gif`, `maze_<model>.gif`.

**How the episode was chosen.** Start (0.62, 0.5), goal (0.9, 0.1): up through the top opening of the right wall and down the last corridor (shortest route 24 steps). Tried first: (0.38, 0.8) → (0.9, 0.9), which P0 solved in 35 steps but P3 + innovation and memoryless did not; and corner to corner (0.1, 0.1) → (0.9, 0.1), which P0 did not solve. In every failure looked at, the imagined route (red) passes **through a wall**: the world model imagines moving where the real agent can't, the learned cost rewards that imagined progress, and the agent stays pressed against the wall. This is the model-error explanation of the planning gap; `true_distance` mode (true dynamics, learned cost) measures it.
