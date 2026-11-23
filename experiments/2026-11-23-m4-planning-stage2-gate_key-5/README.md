# M4 B3: planning with belief-state models (H3)

Models from `experiments/2026-11-23-m4-variants-stage2-gate_key-reflect0.1`: P0 mlp × 3 seeds, P3 + innovation × 3 seeds. CEM: 256 samples, 32 elites, 5 iterations; 128 episodes (seed 1), T = 100, goals: auto, distance heads: experiments/2026-11-23-distance-heads-stage2-gate_key-reflect0.1 max with experiments/2026-11-23-distance-heads-stage2-gate_key-reflect0.1-asym. (auto = other room on stage 2), identical across models, H and k.

**Hypothesis (H3):** the model whose imagination stays on the N(0, I) manifold (P3 + innovation) plans better at long horizons and with open-loop execution (k > 1), where drift isn't corrected away; P0's better 16–32-step accuracy (H1) predicts the opposite.

## Success rate

| mode | k | H | P0 mlp | P3 + innovation | true (oracle) |
|---|---|---|---|---|---|
| distance | 1 | 8 | 0.90 ± 0.02 | 0.95 ± 0.01 | 0.55 |
| distance | 1 | 16 | 0.91 ± 0.03 | 0.93 ± 0.01 | 0.62 |

## Mean final distance to goal (lower is better)

| mode | k | H | P0 mlp | P3 + innovation | true (oracle) |
|---|---|---|---|---|---|
| distance | 1 | 8 | 0.06 ± 0.01 | 0.06 ± 0.00 | 0.15 |
| distance | 1 | 16 | 0.08 ± 0.00 | 0.09 ± 0.01 | 0.13 |

## Paired by seed: P3 + innovation minus P0 (final distance; negative = P3 + innovation better)

| mode | k | H | per seed | P3+innov better in |
|---|---|---|---|---|
| distance | 1 | 8 | -0.002, +0.006, -0.014 | 2/3 |
| distance | 1 | 16 | +0.014, +0.012, +0.023 | 0/3 |

Plots: `success.png`, `final_dist.png`, `success_vs_true_steps.png`.

**Conclusion (all three costs on the same episodes; goals off the key; P0 and P3 + innovation × 3 seeds; 6 pairs per cell):**

| success | right → left (needs key; gate is a false shortcut), H = 8 / 16 | left → right (gate is a real shortcut), H = 8 / 16 | overall, H = 8 / 16 |
|---|---|---|---|
| true dynamics + straight line | 0.44 / 0.49 | 0.64 / 0.73 | 0.55 / 0.62 |
| learned model + straight line (probe) | 0.37 / 0.46 | 0.60 / 0.63 | 0.49 / 0.55 |
| symmetric distance | 0.81 / 0.85 | **0.91 / 0.87** | 0.86 / 0.86 |
| asymmetric distance | 0.99 / **1.00** | 0.80 / 0.80 | 0.89 / 0.90 |
| **max(symmetric, asymmetric)** | **0.99 / 1.00** | 0.87 / 0.84 | **0.93 / 0.92** |

Paired, max vs symmetric: right → left +0.18 / +0.15 (6/6 at both H); left → right −0.04 / −0.03 (1/6, 3/6). Max vs asymmetric: right → left equal (ties), left → right +0.07 / +0.04 (6/6 at both H). Overall, max beats both single heads in 6/6 pairs at both horizons.

1. **The max keeps the asymmetric head's right → left** (≈ 1.00) and recovers most of what it lost left → right (0.80 → 0.84–0.87).
2. **It doesn't fully recover left → right:** still 0.03–0.04 below the symmetric head. Where the asymmetric head overestimates (it isn't exactly ≤ d_G: the constraint is a penalty, edges ≈ 1.2), the max takes the overestimate.
3. **Best overall cost on this task: 0.92–0.93,** against 0.55–0.62 for the true dynamics with a straight-line cost.

**§12, gate/key: supported.** A quasimetric is needed for the one-way direction; combining it with the symmetric distance by max (theory-backed: both are lower bounds on the true step count) gives the best of both, nearly.
