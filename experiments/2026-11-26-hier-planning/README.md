# Two-level planning on held-out mazes (theory-notes §15)

Low level `experiments/2026-11-23-grid-wm-local0-per_position-K4-s0-2` + head `experiments/2026-11-24-grid-planning-8`; top level `experiments/2026-11-26-hier-top-free-d8-s0` (Δ = 8, free). Low-level CEM 256/32/5, H = 16, replan every 4; top level H = 4 jumps (32 steps), replanned every 2 low-level plans; w_goal = 0.1, code penalty α = 1.0, τ = 2.0; top level bypassed within 12.0 head steps of the goal.

**Hypothesis:** splitting the horizon across two levels lifts success above the flat planner (0.41 at every H), most for goals 16+ steps away.

| success | final distance | goals 0–16 | 16–32 | 32–48 |
|---|---|---|---|---|
| 0.422 | 0.213 | 0.56 | 0.26666666666666666 | 0.0 |

Paired with the flat planner (`experiments/2026-11-25-grid-planning-3`, distance mode, H = 16): flat 0.406; only flat 4, only hierarchy 6, exact McNemar p = 0.754.

Subgoals (decoded by the patch probe, evaluation only): 8.6 steps from the agent on average, 37.3% inside a wall; top level bypassed (goal near) in 67% of top-level plans.

**Conclusion (hierarchy v1, free top level):** no overall gain: 0.422 vs flat 0.406, paired 6 vs 4 episodes, p = 0.75. Goals 16–32 steps away: 12 / 45 vs flat 7 / 45 (the regime the hierarchy is for; too few episodes to call). The top level was bypassed in 67% of top-level plans (goal within 12 head steps), so most episodes were flat planning. Subgoals sat 8.6 steps ahead but 37% decoded inside a wall (partly perhaps the probe reading blurred predictions). Two weaknesses of v1: the low level imagined 16 steps to a subgoal 8 steps away (the cost asks it to *end* at the subgoal), and a doubtful subgoal steers as hard as a confident one. Next: `--lo-horizon 8 --hi-horizon 6 --conf-weight`.
