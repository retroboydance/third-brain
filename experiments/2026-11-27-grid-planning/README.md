# Planning on held-out mazes with the grid world model (§13 step 3)

World model: `experiments/2026-11-23-grid-wm-local0-per_position-K4-s0-2`. Head: from `experiments/2026-11-26-grid-planning-8`; held-out ρ(d, true steps) = 0.869 (480 pairs).

Episodes as `scripts/m4_planning.py`: 128 held-out mazes (maze_seed 1), seed 1, goals 'any', T = 150, CEM 256/32/5, replan every 4 step(s).

**Hypothesis:** with walls in the latents and a step-distance cost on them, learned planning closes most of the gap to the true-dynamics oracle (earlier learned best 0.45–0.49 vs oracle 0.74–0.84).

| H | mode | success | final distance | true steps 0-16 | true steps 16-32 | true steps 32-48 | true steps 48-1000 |
|---|---|---|---|---|---|---|---|
| 16 | true_head | 0.102 | 0.310 | – | – | 0.10 | – |

Modes: distance = learned dynamics + learned head; true = true dynamics + straight line (oracle); true_head = true dynamics + learned head; probe_steps = learned dynamics + true step distance via a patch position probe.

**Conclusion:** On the 128-episode 32–48-step stress set with **true** dynamics (`true_head`, H = 16, replan every 4), `GridPropagationHead` v2 (`--prop-all`, `2026-11-26-grid-planning-8`) lifts success 13× over the MLP head (`0.102` = 13/128 vs `0.008` = 1/128 in `2026-11-26-grid-planning`; straight-line `true` = `0.000`), but **still spends 78.4% of steps pushing into walls** and covers only 19.6% of the route at best (`steps_to_go_best_mean = 29.3` from `36.1`). Because wall hops are priced at ~5.2 (~3.6 open hops) rather than blocked (`head d` falls from `16.2` at 28–32 steps to `10.1` at 40–48 steps) and `greedy_head = 0.20 < 0.23`, even a perfect-physics planner follows wall-tunneling shortcuts on 32–48-step hairpins.
