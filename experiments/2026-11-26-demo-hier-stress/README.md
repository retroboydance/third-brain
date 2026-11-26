# Two-level planning: episode 24 of the 32–48-step stress set

`hier_episode24_exact.gif`. Shortest route 33 steps; reached in 57 steps. Low level H = 8, top level 8 jumps of 8 steps (searched as action chunks), confidence weighting on. Routes are decoded imagined latents (patch probe, evaluation only).

Two replays of the same episode: `hier_episode24_exact.gif` is the unchanged planner (reproduces the planning run's success: reached in 57 steps against a 33-step shortest route; it first goes *away* from the goal, round two walls and through the gap at the top, then down the right-hand corridor). `hier_episode24.gif` records the imagined routes, which changes the compiled program; the tiny rounding difference flips the outcome: the agent gets stuck pushing into the wall nearest the goal. Success at this range is marginal (1 / 128), and the failure looks like the low level turning towards the next subgoal too early (cutting the corner).
