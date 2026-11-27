# Planning on held-out mazes with the grid world model (§13 step 3)

World model: `experiments/2026-11-23-grid-wm-local0-per_position-K4-s0-2`. Head: from `experiments/2026-11-26-grid-planning-8`; held-out ρ(d, true steps) = 0.869 (480 pairs).

Episodes as `scripts/m4_planning.py`: 24 held-out mazes (maze_seed 1), seed 1, goals 'any', T = 80, CEM 128/16/4, replan every 4 step(s).

**Hypothesis:** with walls in the latents and a step-distance cost on them, learned planning closes most of the gap to the true-dynamics oracle (earlier learned best 0.45–0.49 vs oracle 0.74–0.84).

| H | mode | success | final distance | true steps 0-16 | true steps 16-32 | true steps 32-48 | true steps 48-1000 |
|---|---|---|---|---|---|---|---|
| 12 | probe_steps | 0.542 | 0.234 | 0.77 | 0.33 | 0.00 | – |

Modes: distance = learned dynamics + learned head; true = true dynamics + straight line (oracle); true_head = true dynamics + learned head; probe_steps = learned dynamics + true step distance via a patch position probe.

Position probe (probe_steps, patch soft-argmax): held-out error 0.06 steps on real latents, 0.21 / 0.58 on imagined latents (k = 1 / 8).

**Conclusion:** Paired baseline (`replan_every = 4`) against `2026-11-27-grid-planning-3` (`replan_every = 1`) on 24 held-out mazes with exact BFS cost (`probe_steps`, H = 12): `0.542` (13/24) vs `0.542` (13/24, exact McNemar 1 vs 1, p = 1.00; wall pushing 75.4% vs 58.5%). Replanning every step does not lift success — the bottleneck under exact BFS cost is `GridDynamics` imagination quality (32:1 static-patch gradient dilution, lack of translation equivariance, and open-loop wall drift), not 4-step open-loop execution.
