# Planning on held-out mazes with the grid world model (§13 step 3)

World model: `experiments/2026-11-24-grid-wm-local0-vp-per_position-K4-s0`. Head: from `experiments/2026-11-24-grid-planning-11`; held-out ρ(d, true steps) = 0.866 (480 pairs).

Episodes as `scripts/m4_planning.py`: 128 held-out mazes (maze_seed 1), seed 1, goals 'any', T = 100, CEM 256/32/5, replan every 4 step(s).

**Hypothesis:** with walls in the latents and a step-distance cost on them, learned planning closes most of the gap to the true-dynamics oracle (earlier learned best 0.45–0.49 vs oracle 0.74–0.84).

| H | mode | success | final distance | true steps 0-16 | true steps 16-32 | true steps 32-48 | true steps 48-1000 |
|---|---|---|---|---|---|---|---|
| 16 | distance | 0.477 | 0.199 | 0.64 | 0.27 | 0.00 | – |

**Conclusion (grid-P3, H = 16, paired rerun):** 0.477, identical to `2026-11-24-grid-planning-11` (planning is deterministic). Paired against grid-P0 at H 16 (`2026-11-25-grid-planning-3`, 0.406): only P0 5, only P3 14, exact McNemar p = 0.064: suggestive, not significant. At H 64 the two tie (p = 1.0).
