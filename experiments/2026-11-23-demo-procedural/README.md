# Planning in unseen procedural mazes (visualisation)

World models `experiments/2026-11-23-m4-variants-stage2-procedural-reflect0.1-centred-4` (seed 0), distance heads `experiments/2026-11-23-distance-heads-stage2-procedural-reflect0.1-layout`, held-out mazes (maze_seed 1), CEM H = 16, replanning every step. Mazes and start/goal pairs are the first that met the route-length range, not chosen by outcome.

| model | maze 1 (shortest 17) | maze 2 (shortest 16) | maze 3 (shortest 27) | maze 4 (shortest 20) |
|---|---|---|---|---|
| P0 (standard memory) | ✗ 100 | ✗ 100 | ✗ 100 | ✗ 100 |
| P3+ (Gaussian memory) | ✗ 100 | ✗ 100 | ✗ 100 | ✗ 100 |

`mazes.gif`, `final.png`.

**What it shows.** All 8 episodes fail (routes of 16–27 steps; over many episodes success at that range is 7–16%). The same picture in every maze: the agent heads in a straight line towards the goal and stops against the first wall in the way. P3+ imagines routes (red) that run **straight through walls** to the goal; P0 mostly imagines hardly moving at all (its red route is a short stub next to the agent). Neither world model has learned what the walls of a new maze do, and the cost rewards the imagined progress.
