# JAX Push-T vs the official gym-pusht

`scripts/pusht_compare.py --episodes 24 --steps 50` (contact-heavy: the agent starts 60–90 px from the
block and is driven at it for 50 steps; the same actions in both simulators, from the same exact states).
Final model: Chipmunk-style contacts (soft bias, slop 0.1, 10 iterations), damping 0 (quasi-static),
moment of inertia 3000 (read from the official body), solid walls.

| block error (median over episodes where it moved) | k = 1 | 5 | 10 | 25 | 50 |
|---|---|---|---|---|---|
| position [px] | 0.01 | 0.12 | 0.54 | 2.6 | 114 |
| angle [deg] | 0.04 | 0.08 | 0.24 | 1.2 | 27 |

Agent: 1e-4 px at every step (PD control is exact). Coverage vs the official shapely computation: max 0.6%, mean 0.08% (40 random poses).

**Conclusion:** close agreement in open space; divergence comes from wall pinning. 19 of 24 episodes diverge (> 10 px) by step 50, **all after a wall contact**, none in open space: the kinematic agent pins the T against a wall, the official T is forced 10–30 px into it, and the two solvers resolve that impossible situation differently. The official simulator isn't chaotic for fixed actions (a 0.001 px change moves the block ≈ 0.001 px after 50 steps), so this is modelling error. Thin 2-px walls (`thin_walls=True`) were worse (3.9 px at k = 25). Fixes found on the way: damping 0 means "keep 0% of velocity" in pymunk (quasi-static, not frictionless sliding); moment_for_poly is about the body origin (3000, not 2550); soft Chipmunk bias instead of positional projection (36 → 4.6 px at k = 25).

`compare.png`, `frames.png`, `summary.json`.
