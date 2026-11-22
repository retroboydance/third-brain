# Maze demo (for non-specialists)

World models from `experiments/2026-11-22-m4-variants-stage2-serpentine-reflect0.1` (seed 0), distance heads from `experiments/2026-11-22-distance-heads-stage2-serpentine-2`. One episode, start (0.38, 0.8), goal (0.9, 0.9); shortest route 33 steps. Planner: CEM, H = 16, 256 samples, replanning every step. Visualisation run; no hypothesis tested. One hand-picked episode: see the planning experiments for success rates.

| panel | reached | steps |
|---|---|---|
| Standard memory (P0) · collision data | yes | 36 |
| Gaussian-preserving memory (P3+) · collision data | yes | 35 |
| Standard memory (P0) · old data | yes | 35 |
| Gaussian-preserving memory (P3+) · old data | no | 150 |

GIFs: `maze_all.gif`, `maze_<model>.gif`.

**What it shows.** Same start and goal for all panels (shortest route 33 steps: down the second corridor, under the middle wall, up the third and through the top opening). With the old (wall-reflecting) data, P3 + innovation's imagined route goes through the wall at the bottom right and the agent stays pinned there for 150 steps; trained with collisions (`reflect_prob = 0.1`), both models solve it in 35–36 steps. Hand-picked: P3 + innovation's old-data failure is one of the episodes that motivated the collision data. A harder corner-to-corner episode (64 steps, `experiments/2026-11-22-demo-maze-2`, incomplete) is still failed by P0 with either data: the agent stalls at the top of the first wall while its imagined route cuts through it.
