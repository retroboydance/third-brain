# Two-level planning on held-out mazes (theory-notes §15)

Low level `experiments/2026-11-23-grid-wm-local0-per_position-K4-s0-2` + head `experiments/2026-11-24-grid-planning-8`; top level `experiments/2026-11-26-hier-top-free-d8-s0` (Δ = 8, free). Low-level CEM 256/32/5, H = 8, replan every 4; top level H = 6 jumps (48 steps), replanned every 2 low-level plans; w_goal = 0.1, code penalty α = 1.0, τ = 2.0; top level bypassed within 12.0 head steps of the goal.

**Hypothesis:** splitting the horizon across two levels lifts success above the flat planner (0.41 at every H), most for goals 16+ steps away.

| success | final distance | goals 0–16 | 16–32 | 32–48 |
|---|---|---|---|---|
| 0.430 | 0.217 | 0.5866666666666667 | 0.24444444444444444 | 0.0 |

Paired with the flat planner (`experiments/2026-11-25-grid-planning-3`, distance mode, H = 16): flat 0.406; only flat 3, only hierarchy 6, exact McNemar p = 0.508.

Subgoals (decoded by the patch probe, evaluation only): 7.8 steps from the agent on average, 39.1% inside a wall (52.1% of the more confident half, 25.9% of the less confident half; confidence weighting off, mean w_sub 1.00); top level bypassed (goal near) in 64% of top-level plans.

**Conclusion:** 0.430 with low level H = 8 and top level 6 jumps, identical with and without confidence weighting (paired vs flat 6 vs 3, p = 0.51). Subgoals 7.8–7.9 steps ahead, 36–39% decoded in walls, and the *confident* half twice as often in walls as the doubtful half: the top level is overconfident on codes the planner picks off the data. Diagnosed 2026-11-26 (theory-notes §15 results): code-space search leaves the codes' support; the top level now searches action chunks by default.
