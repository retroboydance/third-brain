# Maze demo (for non-specialists)

World models from `experiments/2026-11-23-m4-variants-stage2-gate_key-reflect0.1` (seed 0), distance heads from `experiments/2026-11-23-distance-heads-stage2-gate_key-reflect0.1`. One episode, start (0.75, 0.5), goal (0.25, 0.5); shortest route 23 steps. Planner: CEM, H = 16, 256 samples, replanning every step. Visualisation run; no hypothesis tested. One hand-picked episode: see the planning experiments for success rates.

| panel | reached | steps |
|---|---|---|
| Standard memory (P0) · symmetric distance | yes | 26 |
| Standard memory (P0) · asymmetric distance | yes | 33 |

GIFs: `maze_all.gif`, `maze_<model>.gif`.

**What it shows (a typical episode).** Start in the middle of the right room without the key, goal in the middle of the left room. Both distances fetch the key and use the door (symmetric 26 steps, asymmetric 33): most right → left episodes are solved either way; the symmetric distance fails when the start is close to the gate (`experiments/2026-11-23-demo-gate-key-2`).
