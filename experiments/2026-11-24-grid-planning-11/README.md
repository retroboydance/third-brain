# Planning on held-out mazes with the grid world model (§13 step 3)

World model: `experiments/2026-11-24-grid-wm-local0-vp-per_position-K4-s0`. Head: trained here; held-out ρ(d, true steps) = 0.866 (480 pairs).

Episodes as `scripts/m4_planning.py`: 128 held-out mazes (maze_seed 1), seed 1, goals 'any', T = 100, CEM 256/32/5, replan every 4 steps.

**Hypothesis:** with walls in the latents and a step-distance cost on them, learned planning closes most of the gap to the true-dynamics oracle (earlier learned best 0.45–0.49 vs oracle 0.74–0.84).

| H | mode | success | final distance | true steps 0-16 | true steps 16-32 | true steps 32-48 | true steps 48-1000 |
|---|---|---|---|---|---|---|---|
| 16 | distance | 0.477 | 0.199 | 0.64 | 0.27 | 0.00 | – |
| 32 | distance | 0.461 | 0.224 | 0.61 | 0.27 | 0.00 | – |

**Conclusion (grid-P3, seed 0, its own MLP head):** H = 16: **0.477** (grid-P0 with its head: 0.406, same 128 episodes); goals 16–32 steps away 0.27 (P0 0.16); final distance 0.199 (P0 0.235). H = 32: 0.461 (no gain from the longer horizon). Head: whole-maze ρ 0.82 (P0's 0.81), greedy 0.20 (0.19), imagined-trajectory ρ 0.67 (0.76). Difference +0.07 ≈ 1.1 standard errors unpaired: suggestive, not significant; per-episode outcomes weren't saved (now they are, for paired tests), and the comparison mixes world model and head (each model's own head).
