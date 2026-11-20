# Watch MPPI on toy scenario 'trap'

Visualisation run, perfect model (true toy dynamics). No hypothesis tested.

**Outcome:** did not reach the goal in 60 steps; final distance 0.696.

Expected to fail: straight-line distance has a local minimum against the wall, and the gap is beyond the planning horizon. A better cost (learned value, or distance through free space) or a longer horizon is needed, not a better optimiser.
