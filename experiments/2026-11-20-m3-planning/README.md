# M3: planning on stage 1

Model: `experiments/2026-11-20-sweep-K-D/2026-11-20-lam0.01-K8-D64-s0` (λ = 0.01, K = 8, D = 64). CEM: 256 samples, 32 elites, 5 iterations, correlated noise; MPC for 60 steps; 128 episodes (seed 1), same for all.

**Hypothesis:** the latent planner reaches nearby goals but fails beyond ≈ 0.3, where latent distance stops tracking physical distance (theory-notes §10); the oracles bound what model error vs cost geometry cost.

Success rate:

| H | latent | probe (oracle) | true (oracle) |
|---|---|---|---|
| 4 | 0.43 | 1.00 | 1.00 |
| 8 | 0.58 | 1.00 | 1.00 |
| 16 | 0.98 | 1.00 | 1.00 |
| 32 | 1.00 | 1.00 | 1.00 |

Plots: `success_vs_horizon.png`, `success_vs_distance.png`. Watch an episode: `uv run python scripts/viz/watch_latent_planner.py experiments/2026-11-20-sweep-K-D/2026-11-20-lam0.01-K8-D64-s0`.

**Conclusion (GPU, 128 episodes; confirms the CPU check in `experiments/2026-11-20-m3-planning-cpu`):**

1. **Planning is limited by the latent cost's geometry, not by model error.** Same model, decoded-position cost (probe-oracle): 100% at every H, equal to the true-dynamics oracle.
2. **Horizon compensates.** Latent success by start distance (bins 0–0.15, 0.15–0.3, 0.3–0.45, 0.45–0.6, 0.6–0.8, 0.8–1.3; n = 7, 26, 32, 26, 27, 10): H = 4: 1.0, 1.0, 0.56, 0.15, 0, 0. H = 8: 1.0, 1.0, 0.94, 0.38, 0.04, 0. H = 16: 1.0 up to 0.8, then 0.8. H = 32: 1.0 everywhere. The cut-off grows with the planner's reach.
3. **Longer horizons are less direct for every planner** (path efficiency, latent / true oracle: 0.99 / 0.99 at H = 4, 0.82 / 0.92 at H = 16, 0.64 / 0.77 at H = 32), so H ≈ 16–32 is the useful range; the latent planner pays an extra ≈ 0.1–0.15 in efficiency.
4. **Speed:** 128 episodes × 60 MPC steps in 4–14 s per planner on the GPU.

M3 done. For H3 (planning vs drift): test at H ≥ 16, where success depends on long rollouts rather than on cost geometry.

