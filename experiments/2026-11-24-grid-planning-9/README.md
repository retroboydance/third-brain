# Planning on held-out mazes with the grid world model (§13 step 3)

World model: `experiments/2026-11-23-grid-wm-local0-per_position-K4-s0-2`. Head: from `experiments/2026-11-24-grid-planning-8`; held-out ρ(d, true steps) = 0.873 (480 pairs).

Episodes as `scripts/m4_planning.py`: 128 held-out mazes (maze_seed 1), seed 1, goals 'any', T = 100, CEM 256/32/5, replan every 4 steps.

**Hypothesis:** with walls in the latents and a step-distance cost on them, learned planning closes most of the gap to the true-dynamics oracle (earlier learned best 0.45–0.49 vs oracle 0.74–0.84).

| H | mode | success | final distance | true steps 0-16 | true steps 16-32 | true steps 32-48 | true steps 48-1000 |
|---|---|---|---|---|---|---|---|
| 16 | distance | 0.406 | 0.235 | 0.59 | 0.16 | 0.00 | – |

**Conclusion:** with the long-range MLP head (`experiments/2026-11-24-grid-planning-8`: whole-maze ρ 0.81, greedy 0.19, imagined ρ 0.76), the grid world model reaches **0.41** at H = 16, replanning every 4 steps (same episodes: old grid heads 0.26; oracle 0.66). By true steps: 0–16 0.59 (old 0.43, oracle 0.85); **16–32 0.16 (old 0.00, oracle 0.44)**; 32–48 0 (oracle 0). Final distance 0.235 (old 0.438, oracle 0.124). About level with the best earlier learned planner (whole-frame P3+ 0.39–0.45 at H = 16, replanning every step), and the first learned planner on held-out mazes to reach goals 16+ steps away at a useful rate besides that. Gap to the oracle: the head's local dips (greedy below straight line) and the 16-step horizon.
