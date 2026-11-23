# M4 variants: drift in imagination (H1)

**Hypothesis (H1):** an N(0, I)-preserving recurrence (P3) drifts less from N(0, I) over long open-loop imagination, and has lower long-horizon error, than an unconstrained MLP recurrence (P0). The innovation input should help P3 when latents are temporally correlated (theory-notes §5).

Caveat: P3's guarantee is for the belief b given N(0, I) inputs. In imagination its input is the predicted ẑ from a residual head, so ẑ can drift and pull b̃ with it; compare the ẑ and b̃ norm columns.

Stage 2, 0 dots, λ = 0.01, K = 4, training windows T = 16 × 32 episodes, 6000 steps, seeds [0, 1, 2]. Drift: 4 filtered frames, then 64 imagined steps. Real-latent SIGReg at the same N: 10.4. `drift.png`.

| model | seed | agent lin R² | 1-step ÷ copy | 16-step ÷ copy | 64-step ÷ copy | SIGReg @64 | ‖ẑ‖/√D @64 | ‖b̃‖/√D_b @64 | agent pos from b | learned β | learned ρ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mlp | 0 | -9.36 | nan | nan | nan | nan | nan | nan | nan | nan | nan |
| mlp | 1 | -9.42 | nan | 1.000 | nan | nan | nan | nan | nan | nan | nan |
| mlp | 2 | -12.49 | nan | 1.000 | nan | nan | nan | nan | nan | nan | nan |
| invariant-innov | 0 | -6.02 | 1.104 | 3.754 | 88.481 | 10.1 | 0.99 | 1.11 | -11.96 | 0.087 | 0.925 |
| invariant-innov | 1 | -8.54 | 1.099 | 4.616 | 94.109 | 9.6 | 0.99 | 1.09 | -10.00 | 0.088 | 0.923 |
| invariant-innov | 2 | -12.86 | 1.115 | 4.094 | 92.997 | 10.9 | 1.01 | 1.12 | -6.70 | 0.089 | 0.925 |

**Conclusion: training failed in an informative way.** Both models reach a tiny prediction loss (≈ 3e-4) and a normal SIGReg (≈ 19), but on the eval set agent position can't be read from the latent at all (linear R² ≈ −9, kNN R² ≈ −0.8 to −0.9; P0's eval prediction ratio is 0/0 because the latent doesn't change within an episode). The encoder has learned the **maze layout** and dropped the **agent**: 512 layouts give SIGReg all the spread it needs across a batch, and a latent that ignores the agent is perfectly predictable. A static-background shortcut, the mirror image of the H5 dots (there the encoder ignored what it couldn't predict; here it ignores what it doesn't need). Distance heads and planning on these encoders are meaningless (ρ ≈ 0). Fix under test: SIGReg on within-episode variation (`loss.sigreg_on = episode_centred`) and/or a larger λ.
