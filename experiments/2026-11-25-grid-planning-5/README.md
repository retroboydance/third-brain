# Planning on held-out mazes with the grid world model (§13 step 3)

World model: `experiments/2026-11-23-grid-wm-local0-per_position-K4-s0-2`. Head: from `experiments/2026-11-24-grid-planning-8`; held-out ρ(d, true steps) = 0.873 (480 pairs).

Episodes as `scripts/m4_planning.py`: 128 held-out mazes (maze_seed 1), seed 1, goals 'any', T = 100, CEM 256/32/5, replan every 4 step(s).

**Hypothesis:** with walls in the latents and a step-distance cost on them, learned planning closes most of the gap to the true-dynamics oracle (earlier learned best 0.45–0.49 vs oracle 0.74–0.84).

| H | mode | success | final distance | true steps 0-16 | true steps 16-32 | true steps 32-48 | true steps 48-1000 |
|---|---|---|---|---|---|---|---|
| 32 | true_head | 0.758 | 0.124 | 0.92 | 0.58 | 0.17 | – |
| 32 | probe_steps | 0.531 | 0.211 | 0.75 | 0.24 | 0.00 | – |
| 64 | true_head | 0.805 | 0.115 | 0.93 | 0.67 | 0.17 | – |
| 64 | probe_steps | 0.555 | 0.203 | 0.75 | 0.31 | 0.00 | – |

Modes: distance = learned dynamics + learned head; true = true dynamics + straight line (oracle); true_head = true dynamics + learned head; probe_steps = learned dynamics + true step distance via a patch position probe.

Position probe (probe_steps, patch soft-argmax): held-out error 0.06 steps on real latents, 0.21 / 0.58 on imagined latents (k = 1 / 8).

**Conclusion (factorial diagnostic, docs/long-horizon-failures.md §2):**

| same 128 episodes, replan every 4 | H = 16 | H = 32 | H = 64 |
|---|---|---|---|
| learned dynamics + learned head (flat P0) | 0.406 | 0.430 | 0.422 |
| learned dynamics + **true** step distance (`probe_steps`) | 0.484 | 0.531 | 0.555 |
| **true** dynamics + learned head (`true_head`) | 0.680 | 0.758 | 0.805 |
| true dynamics + straight line (oracle) | 0.66 | 0.73 | 0.82 |

Paired (exact McNemar, only-first / only-second): flat vs probe_steps 3 / 13 (p = 0.021) at H 16, 3 / 20 (p = 0.0005) at H 64; flat vs true_head 3 / 38 (p = 1e-8) at H 16, 1 / 50 (p = 5e-14) at H 64; probe_steps vs true_head 5 / 30, 5 / 34, 6 / 38 (p ≤ 2e-5) at H 16 / 32 / 64. (Flat H 32, `2026-11-24-grid-planning-12`, predates per-episode outcomes.)

Reading: (1) **imagination is the main bottleneck**: perfect dynamics adds +0.27 / +0.33 / +0.38 and the gap grows with H; a perfect cost adds +0.08 / +0.10 / +0.13. (2) With the true cost, learned dynamics *does* gain from longer look-ahead (0.48 → 0.56), so the flat planner's flat line at ≈ 0.42 is partly the learned head too. (3) With true dynamics the head is about as good as a straight line (0.68 / 0.76 / 0.81 vs 0.66 / 0.73 / 0.82): it lets learned imagination plan, but adds little over straight-line distance when dynamics are perfect. Next: shorten imagined rollouts (hierarchy, theory-notes §15) and make imagination more accurate.

