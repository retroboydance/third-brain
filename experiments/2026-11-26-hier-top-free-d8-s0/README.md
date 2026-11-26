# Top level of the two-level grid world model (theory-notes §15)

Low level (frozen): `experiments/2026-11-23-grid-wm-local0-per_position-K4-s0-2`. Δ = 8, 3 open-loop jumps in the loss, codes in ℝ^8 with SIGReg (λ = 0.05), free transition, 10000 steps × 16 episodes; data OU ρ = 0.97, σ = 1.0, reflect 0.1.

**Hypothesis:** one top-level jump predicts Δ steps ahead at least as well as Δ low-level steps (so long imagined rollouts get shorter), and the codes are N(0, I)-like.

Held-out mazes, open loop from t = 0, true actions:

| jumps | latent MSE, top | latent MSE, low level j·Δ steps | nothing moves | agent pos err (steps), top | low | agent moved (steps) |
|---|---|---|---|---|---|---|
| 1 (8 steps) | 0.1360 | 0.1345 | 0.4173 | 0.78 | 0.70 | 2.41 |
| 2 (16 steps) | 0.1557 | 0.2383 | 0.4826 | 0.85 | 1.03 | 3.19 |
| 3 (24 steps) | 0.1850 | 0.3533 | 0.5394 | 1.11 | 1.45 | 3.78 |
| 4 (32 steps) | 0.2090 | 0.4339 | 0.5266 | 1.24 | 1.94 | 4.10 |

Codes: SIGReg 2.876 (Gaussian with the same n: 1.130), std 1.04. Position probe error on real latents 0.06 steps.

**Conclusion:** supported. One 8-step jump is as accurate as 8 low-level steps (latent error 0.136 vs 0.135), and the advantage grows: 0.156 vs 0.238 at 16 steps, 0.209 vs 0.434 at 32 (half the error), agent position error at 32 steps 1.24 vs 1.94 steps. Holds at 4 jumps though trained with 3. Codes near-Gaussian (SIGReg 2.9 vs 1.1 for a Gaussian sample of the same size, std 1.0).
