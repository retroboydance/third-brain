# M4 B3: planning with belief-state models (H3)

Models from `experiments/2026-11-23-m4-variants-stage2-gate_key-reflect0.1`: P0 mlp × 3 seeds, P3 + innovation × 3 seeds. CEM: 256 samples, 32 elites, 5 iterations; 128 episodes (seed 1), T = 100, goals: auto (auto = other room on stage 2), identical across models, H and k.

**Hypothesis (H3):** the model whose imagination stays on the N(0, I) manifold (P3 + innovation) plans better at long horizons and with open-loop execution (k > 1), where drift isn't corrected away; P0's better 16–32-step accuracy (H1) predicts the opposite.

## Success rate

| mode | k | H | P0 mlp | P3 + innovation | true (oracle) |
|---|---|---|---|---|---|
| distance | 1 | 8 | 0.84 ± 0.03 | 0.85 ± 0.01 | 0.55 |
| distance | 1 | 16 | 0.86 ± 0.03 | 0.83 ± 0.02 | 0.61 |
| distance | 1 | 32 | 0.80 ± 0.05 | 0.78 ± 0.02 | 0.66 |
| probe | 1 | 8 | 0.53 ± 0.02 | 0.48 ± 0.02 | 0.55 |
| probe | 1 | 16 | 0.58 ± 0.02 | 0.54 ± 0.04 | 0.61 |
| probe | 1 | 32 | 0.56 ± 0.02 | 0.54 ± 0.03 | 0.66 |

## Mean final distance to goal (lower is better)

| mode | k | H | P0 mlp | P3 + innovation | true (oracle) |
|---|---|---|---|---|---|
| distance | 1 | 8 | 0.08 ± 0.01 | 0.08 ± 0.00 | 0.14 |
| distance | 1 | 16 | 0.09 ± 0.01 | 0.11 ± 0.01 | 0.13 |
| distance | 1 | 32 | 0.13 ± 0.01 | 0.15 ± 0.01 | 0.12 |
| probe | 1 | 8 | 0.17 ± 0.00 | 0.19 ± 0.00 | 0.14 |
| probe | 1 | 16 | 0.17 ± 0.01 | 0.18 ± 0.01 | 0.13 |
| probe | 1 | 32 | 0.19 ± 0.01 | 0.20 ± 0.01 | 0.12 |

## Paired by seed: P3 + innovation minus P0 (final distance; negative = P3 + innovation better)

| mode | k | H | per seed | P3+innov better in |
|---|---|---|---|---|
| distance | 1 | 8 | +0.006, +0.002, -0.022 | 1/3 |
| distance | 1 | 16 | +0.035, +0.020, +0.020 | 0/3 |
| distance | 1 | 32 | +0.017, +0.028, +0.027 | 0/3 |
| probe | 1 | 8 | +0.015, +0.013, +0.028 | 0/3 |
| probe | 1 | 16 | +0.011, +0.015, +0.017 | 0/3 |
| probe | 1 | 32 | +0.013, -0.000, +0.005 | 1/3 |

Plots: `success.png`, `final_dist.png`, `success_vs_true_steps.png`.

**Conclusion (§12 on `gate_key`; P0 and P3 + innovation × 3 seeds; collision data; planning goals in the other room, replanning every step):**

| success | true dynamics + straight line | learned model + probe (straight line) | **symmetric distance** | **asymmetric distance** |
|---|---|---|---|---|
| right → left (needs key + door; gate is a false shortcut), H = 8 / 16 / 32 | 0.43 / 0.48 / 0.52 | 0.32–0.48 | 0.79–0.84 | **0.92–1.00** |
| left → right (gate is a real shortcut), H = 8 / 16 / 32 | 0.67 / 0.73 / 0.78 | 0.62–0.68 | **0.78–0.89** | 0.73–0.80 |

Paired (same world model, seed and H; 18 pairs): asymmetric − symmetric = **+0.17 right → left (18/18)**, **−0.09 left → right (2/18)**, +0.035 overall (14/18). Both learned distances beat the true dynamics with a straight-line cost by 0.2–0.5. The two world models behave alike.

1. **The asymmetric distance fixes the direction §12 predicts:** right → left success near 1.00, against 0.79–0.84 for the symmetric one, which takes the one-way gate for a way back.
2. **But it costs the other direction.** On the step lattice (corrected re-evaluation below) the asymmetric head ranks left → right routes worse (ρ 0.87 vs 0.97) and greedy descent succeeds less (0.79 vs 0.98).
3. **Caveat in this planning run:** about 7% of left → right goals sat on the key, an impossible goal state (touching the key takes it). The asymmetric head knows that and gets lost; the symmetric one doesn't. That inflates the left → right gap here; goal sampling now avoids the key. The lattice re-evaluation excludes those goals and still finds the trade-off.

**Re-evaluation of the heads (`…-reflect0.1-2`, `…-reflect0.1-asym-2`; goals on the key excluded):** greedy descent right → left / left → right: symmetric 0.69 / 0.98, asymmetric 0.98 / 0.79. **Best of both (one seed, P0 s0): d = max(d_sym, d_asym)**: 0.98 / 0.95. Principled: by §11–§12 every feasible distance is ≤ d_G, the symmetric one is feasible too (undirected steps ≤ directed steps), and the maximum of two feasible quasimetrics is a feasible quasimetric, so the max is a tighter lower bound. Next test.
