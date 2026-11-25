# Planning on held-out mazes with the grid world model (§13 step 3)

World model: `experiments/2026-11-23-grid-wm-local0-per_position-K4-s0-2`. Head: from `experiments/2026-11-24-grid-planning-8`; held-out ρ(d, true steps) = 0.873 (480 pairs).

Episodes as `scripts/m4_planning.py`: 128 held-out mazes (maze_seed 1), seed 1, goals 'any', T = 100, CEM 256/32/5, replan every 4 steps.

**Hypothesis:** with walls in the latents and a step-distance cost on them, learned planning closes most of the gap to the true-dynamics oracle (earlier learned best 0.45–0.49 vs oracle 0.74–0.84).

| H | mode | success | final distance | true steps 0-16 | true steps 16-32 | true steps 32-48 | true steps 48-1000 |
|---|---|---|---|---|---|---|---|
| 32 | distance | 0.430 | 0.249 | 0.61 | 0.18 | 0.00 | – |
| 32 | true | 0.734 | 0.100 | 0.92 | 0.53 | 0.00 | – |

**Conclusion (grid-P0, H = 32):** 0.430, barely above its H = 16 (0.406); goals 16–32 steps away 0.18 (H 16: 0.16). Oracle climbs 0.66 → 0.73 with the longer horizon; the learned planner doesn't. Unpaired vs grid-P3 at H 32 (0.461): +0.03 to P3, well inside one standard error (≈ 0.06).

| same 128 episodes, replan every 4 | H = 16 | H = 32 | H = 64 |
|---|---|---|---|
| grid-P0 (head `grid-planning-8`) | 0.406 (`-9`) | 0.430 (`-12`) | 0.422 (`2026-11-25-grid-planning`) |
| grid-P3 (head `grid-planning-11`) | 0.477 (`-11`) | 0.461 (`-11`) | 0.414 (`2026-11-25-grid-planning-2`) |
| oracle (true dynamics, straight line) | 0.66 (`-9`) | 0.734 (`-12`) | 0.820 (`2026-11-25-grid-planning`) |
