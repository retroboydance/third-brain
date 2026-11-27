# Planning on held-out mazes with the grid world model (§13 step 3)

World model: `experiments/2026-11-23-grid-wm-local0-per_position-K4-s0-2`. Head: trained here; held-out ρ(d, true steps) = 0.915 (480 pairs).

Episodes as `scripts/m4_planning.py`: 128 held-out mazes (maze_seed 1), seed 1, goals 'any', T = 150, CEM 256/32/5, replan every 4 step(s).

**Hypothesis:** with walls in the latents and a step-distance cost on them, learned planning closes most of the gap to the true-dynamics oracle (earlier learned best 0.45–0.49 vs oracle 0.74–0.84).

| H | mode | success | final distance | true steps 0-16 | true steps 16-32 | true steps 32-48 | true steps 48-1000 |
|---|---|---|---|---|---|---|---|
| 16 | true_head | 0.328 | 0.188 | – | – | 0.33 | – |

Modes: distance = learned dynamics + learned head; true = true dynamics + straight line (oracle); true_head = true dynamics + learned head; probe_steps = learned dynamics + true step distance via a patch position probe.

**Conclusion:** (to fill in)
