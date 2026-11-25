# Planning on held-out mazes with the grid world model (§13 step 3)

World model: `experiments/2026-11-23-grid-wm-local0-per_position-K4-s0-2`. Head: from `experiments/2026-11-24-grid-planning-8`; held-out ρ(d, true steps) = 0.873 (480 pairs).

Episodes as `scripts/m4_planning.py`: 128 held-out mazes (maze_seed 1), seed 1, goals 'any', T = 100, CEM 256/32/5, replan every 4 steps.

**Hypothesis:** with walls in the latents and a step-distance cost on them, learned planning closes most of the gap to the true-dynamics oracle (earlier learned best 0.45–0.49 vs oracle 0.74–0.84).

| H | mode | success | final distance | true steps 0-16 | true steps 16-32 | true steps 32-48 | true steps 48-1000 |
|---|---|---|---|---|---|---|---|
| 64 | distance | 0.422 | 0.270 | 0.61 | 0.16 | 0.00 | – |
| 64 | true | 0.820 | 0.088 | 0.96 | 0.69 | 0.00 | – |

**Conclusion (H = 64, grid-P0 vs grid-P3, the first paired comparison):** P0 0.422, P3 0.414. Per-episode outcomes, same 128 episodes:

| | P3 reached | P3 failed |
|---|---|---|
| P0 reached | 41 | 13 |
| P0 failed | 12 | 62 |

Exact McNemar p = 1.0 (13 vs 12 discordant). Goals 16–32 steps away: P0 0.16, P3 0.18. **No difference at H = 64.** The oracle keeps climbing (0.82) while both learned planners stay flat at ≈ 0.42 from H = 16 to 64: the limit is imagination/cost quality over long rollouts, not search.

| same 128 episodes, replan every 4 | H = 16 | H = 32 | H = 64 |
|---|---|---|---|
| grid-P0 (head `grid-planning-8`) | 0.406 (`-9`) | 0.430 (`-12`) | 0.422 (`2026-11-25-grid-planning`) |
| grid-P3 (head `grid-planning-11`) | 0.477 (`-11`) | 0.461 (`-11`) | 0.414 (`2026-11-25-grid-planning-2`) |
| oracle (true dynamics, straight line) | 0.66 (`-9`) | 0.734 (`-12`) | 0.820 (`2026-11-25-grid-planning`) |

P3's lead shrinks with the horizon (+0.07, +0.03, −0.01), the opposite of hypothesis H3 (which predicts an advantage that grows with rollout length). Same shape as the whole-frame serpentine mazes (P3 + innovation ahead at H 16–32, behind at 64; research-plan Avenue A). H 16 and 32 are unpaired and single-seed; paired H 16 reruns and seeds (Spark) still to come.
