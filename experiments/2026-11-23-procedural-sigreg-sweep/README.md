# Procedural mazes: which SIGReg keeps the agent in the latent? (analysis of six runs)

Memoryless world model, seed 0, 3000 steps, stage 2 `procedural` (512 training layouts), collision data (`reflect_prob = 0.1`). Runs: `experiments/2026-11-23-m4-variants-stage2-procedural-reflect0.1-{2,3,4}` (SIGReg on frames, λ = 0.01 / 0.05 / 0.1) and `…-centred{,-2,-3}` (SIGReg on z minus its episode mean, λ = 0.01 / 0.05 / 0.1). Eval set: 64 episodes on training layouts.

**Hypothesis:** with SIGReg on frames, layout variety satisfies the regulariser and the encoder drops the agent (first run); centring removes that shortcut.

| SIGReg on | λ | agent position, linear R² | kNN R² | 1-step error ÷ copy |
|---|---|---|---|---|
| frames | 0.01 | −7.33 | −0.88 | 1.04 (no better than copying) |
| frames | 0.05 | 0.90 | 0.999 | 0.22 |
| frames | 0.1 | −0.19 | 0.997 | 0.39 |
| **episode-centred** | **0.01** | **0.998** | **0.999** | **0.115** |
| episode-centred | 0.05 | 0.994 | 0.999 | 0.29 |
| episode-centred | 0.1 | 0.36 | 0.56 | 1.00 |

**Conclusion.** Confirmed: at λ = 0.01 SIGReg on frames drops the agent; **episode-centred SIGReg at λ = 0.01 keeps it, best on every measure** (linear readout 0.998, prediction 0.115 × copy). A larger λ on frames also rescues the agent (0.05) but folds the position map (linear R² 0.90; at 0.1 it collapses to −0.19 while kNN stays 0.997: the stage 1 folding of theory-notes §10, again). Too much centred SIGReg (0.1) fails. (A 150-step CPU check of centred λ = 0.01 had looked collapsed: too short to judge.) The raw-latent SIGReg is large for the centred runs (≈ 10³): the episode means, which carry the layout, are unconstrained, as intended.

Next: P0 and P3 + innovation with `--sigreg-on episode_centred --lam 0.01`, then distance heads and held-out planning.
