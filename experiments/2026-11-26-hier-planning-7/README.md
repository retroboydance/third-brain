# Two-level planning on held-out mazes (theory-notes §15)

Low level `experiments/2026-11-23-grid-wm-local0-per_position-K4-s0-2` + head `experiments/2026-11-24-grid-planning-8`; top level `experiments/2026-11-26-hier-top-free-d8-s0` (Δ = 8, free). Low-level CEM 256/32/5, H = 8, replan every 4; top level H = 8 jumps (64 steps; search over actions), replanned every 2 low-level plans; w_goal = 0.1, code penalty α = 1.0, τ = 2.0; top level bypassed within 12.0 head steps of the goal.

**Hypothesis:** splitting the horizon across two levels lifts success above the flat planner (0.41 at every H), most for goals 16+ steps away.

| success | final distance | goals 0–16 | 16–32 | 32–48 |
|---|---|---|---|---|
| 0.000 | 0.393 | None | None | 0.0 |

Paired with the flat planner (`experiments/2026-11-26-grid-planning`, distance mode, H = 16): flat 0.000; only flat 0, only hierarchy 0, exact McNemar p = 1.

Subgoals (decoded by the patch probe, evaluation only): 2.9 steps from the agent on average, 71.2% inside a wall (69.2% of the more confident half, 73.3% of the less confident half; confidence weighting on, mean w_sub 1.02); top level bypassed (goal near) in 53% of top-level plans. Wall pushing (touching a wall, barely moving): 69.4% of steps before success. Tracking the top plan: warm start True, λ = 2.0, goal pull off while the top level is active.

**Conclusion:** (to fill in)
