# M3: planning on stage 1 (CPU check run)

Model: `experiments/2026-11-20-sweep-K-D/2026-11-20-lam0.01-K8-D64-s0` (λ = 0.01, K = 8, D = 64). CEM 128 samples, 16 elites, 5 iterations, correlated noise; MPC 60 steps; 64 episodes (seed 1), identical across planners. Run on the sandbox CPU; the full run (`uv run python scripts/eval_planning.py <run>`: 128 episodes, H up to 32, 256 samples) is for the GPU.

**Hypothesis:** the latent planner reaches nearby goals but fails beyond ≈ 0.3, where latent distance stops tracking physical distance (theory-notes §10).

| H (reach 0.05 H) | latent (method) | probe (oracle) | true (oracle) |
|---|---|---|---|
| 4 | 0.36 | 1.00 | 1.00 |
| 8 | 0.55 | 1.00 | 1.00 |
| 16 | 1.00 | 1.00 | 1.00 |

**Conclusion:**

1. **The failure is cost geometry, not the model.** With the same learned model, swapping the latent cost for decoded-position distance (probe-oracle) gives 100% at every H, matching the true-dynamics oracle. Model error is not what limits planning in stage 1.
2. **Horizon compensates for poor geometry.** The latent planner fails beyond a cut-off distance that grows with H (H = 4: success 0.41 at 0.3–0.45, 0 beyond 0.6; H = 8: 0.91 at 0.3–0.45, 0.23 at 0.45–0.6, 0 beyond 0.6), roughly reach + 0.28 (the range90 of this encoder). Once some imagined rollouts end inside the region where latent distance is informative, CEM finds them. H = 16: 100% on these 64 episodes.
3. **When it succeeds it is as fast as the oracles** (median steps on commonly solved episodes: 4 / 5 / 9 vs 4 / 5 / 8), slightly less direct at H = 16 (path efficiency 0.82 vs 0.93).
4. **H = 16 is not a guarantee.** A hand-picked far-corner goal (start 0.77, `--min-start-dist 0.7`, seed 0) failed at H = 16 after 40 steps of wandering, while the probe-oracle reached it in 15 steps and the latent planner with H = 32 in 17. CEM's correlated samples rarely move at full speed, so the effective reach is shorter than 0.05 H.

M3's 'done when' (success-vs-horizon curve) is met. Implications: H3 should be tested at horizons where planning *depends on* long rollouts (H ≥ 16), and a better cost (geometry) would let short horizons work.
