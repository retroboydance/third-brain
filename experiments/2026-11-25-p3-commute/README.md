# Do P3's learned rotation generators commute? (the "angle lift" test)

Script: `scripts/checks/p3_commute.py` (CPU, ~25 s per run). 31 trained whole-frame P3 runs: stage 1 (P3 + innovation ×5, plain P3 ×5), stage 2 two rooms ×5, serpentine ×5, serpentine with collisions ×5, procedural mazes ×3, gate/key ×3.

**Hypothesis.** If R(a) = Cayley(a₁K₁ + a₂K₂) has commuting generators, the rotation is a set of per-plane angles θ(a) = a₁ω₁ + a₂ω₂: O(D) per step, and the net rotation of a plan is the rotation by the summed angles (closed form). If training already found this, we can impose it at no loss.

| set | n | ‖[K₁,K₂]‖ rel. (random: 0.175) | best commuting fit, residual (random: 0.48) | action-order effect | k = 32 error ÷ copy: trained / best commuting / no rotation |
|---|---|---|---|---|---|
| stage 1, P3 + innovation | 5 | 0.199 | 0.47 | 0.81 | 0.140 / 0.185 / 0.216 |
| stage 1, plain P3 | 5 | 0.156 | 0.43 | 0.81 | 0.668 / 0.976 / 1.977 |
| stage 2, two rooms | 5 | 0.211 | 0.48 | 0.82 | 0.139 / 0.189 / 0.212 |
| serpentine | 5 | 0.184 | 0.45 | 0.59 | 0.167 / 0.219 / 0.262 |
| serpentine, collisions | 5 | 0.21 | 0.47 | 0.82 | 0.199 / 0.252 / 0.320 |
| procedural mazes | 3 | 0.230 | 0.50 | 0.94 | 0.422 / 0.411 / 0.448 |
| gate / key | 3 | 0.206 | 0.48 | 0.89 | 0.176 / 0.246 / 0.323 |

(order effect: median over real 16-step action windows of ‖ΠR − Π_reversed‖₂ / ‖ΠR − I‖₂. Best commuting fit: shared 2-D planes found by gradient descent over the orthogonal basis; relative Frobenius residual, mean of K₁ and K₂.)

**Conclusion.** Not supported: training did **not** find the angle form. In every run the generators are as far from commuting as random skew matrices of the same size (commutator 0.15–0.23 vs 0.175; best commuting fit leaves 43–50% of each generator unexplained vs 48% for random pairs), and reversing the order of 16 actions changes the net rotation by 60–94% of its size. The rotation is used (removing it raises the k = 32 error 15–50%, 3× for plain P3), and the best post-hoc commuting projection keeps only about 30–60% of that benefit (procedural mazes: rotation barely matters either way). So imposing it after training is not free.

Caveat: a post-hoc projection is not the same as *training* with commuting generators; the encoder and innovation co-adapted to a non-commuting R. Whether a torus-constrained P3 trained from scratch matches is a retrain question. Expectation from the algebra: z′ = R(a)z with a state-independent R can only represent translation exactly if the encoder is a phase code, f(p + a) = R(a) f(p); without that pressure, R is used as generic action-dependent mixing, which has no reason to commute.
