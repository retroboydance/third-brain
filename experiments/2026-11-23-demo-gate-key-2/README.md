# Maze demo (for non-specialists)

World models from `experiments/2026-11-23-m4-variants-stage2-gate_key-reflect0.1` (seed 0), distance heads from `experiments/2026-11-23-distance-heads-stage2-gate_key-reflect0.1`. One episode, start (0.65, 0.78), goal (0.3, 0.78); shortest route 26 steps. Planner: CEM, H = 16, 256 samples, replanning every step. Visualisation run; no hypothesis tested. One hand-picked episode: see the planning experiments for success rates.

| panel | reached | steps |
|---|---|---|
| Standard memory (P0) · symmetric distance | no | 80 |
| Standard memory (P0) · asymmetric distance | yes | 35 |

GIFs: `maze_all.gif`, `maze_<model>.gif`.

**What it shows (chosen to show the failure mode §12 predicts).** Start just right of the one-way gate without the key, goal just left of it (shortest route 26 steps: up to the key, down to the door, through, back up). Symmetric distance: it fetches the key, comes back and presses against the gate for the rest of the episode, imagining it can pass right → left. Asymmetric distance: key, then the door, then up to the goal, in 35 steps. Planning success right → left over 128 episodes: symmetric 0.79–0.84, asymmetric 0.92–1.00 (`experiments/2026-11-23-m4-planning-stage2-gate_key`).
