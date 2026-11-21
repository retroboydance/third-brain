# Billiard ablation

**Question:** which difference between billiard and random dots makes the encoder drop the agent (experiments/2026-11-21-h5-billiards)?

4 dots, λ = 0.01, 1000 steps, eval every 100, seeds [0]. `curves.png`.

| variant | seed | agent linear R² | agent 5-NN R² | dots linear R² | predictor ÷ copy | SIGReg |
|---|---|---|---|---|---|---|
| random | 0 | 0.97 | 1.00 | -0.15 | 0.130 | 32.2 |
| billiard | 0 | -0.21 | -0.53 | 0.12 | 0.984 | 20.3 |
| billiard-nocollide | 0 | -0.18 | -0.49 | 0.11 | 0.985 | 21.5 |
| billiard-slow | 0 | -0.29 | -0.76 | 0.02 | 1.001 | 16.0 |
| random-apart | 0 | 0.97 | 1.00 | -0.16 | 0.136 | 31.3 |

**Conclusion (one seed):** the trigger is the **type of motion**, not collisions, speed or start placement.

- Random-motion dots (with uniform or billiard-style starts): agent learned (linear R² 0.97, 5-NN 1.00), predictor 0.13 × copy.
- Billiard motion (with collisions, without collisions, slower): all follow the same path, agent R² ≈ 0.5 at step 100, then lost from step ≈ 200 (final −0.18 to −0.29); predictor ≈ copy (0.98–1.00). Dots' linear readout rises slightly (0.02–0.12) instead of falling (−0.15).

**Hypothesis (untested):** straight-line dots are almost predictable, which pulls the encoder into tracking them, but their direction isn't visible in one frame (the cue apparently wasn't used), so they can't actually be predicted. The model settles in a trap: slowly varying latents that follow the dots, a predictor that does no better than "nothing changes", the agent crowded out. Random dots are plainly unpredictable and simply ignored. Test: give the model memory (M4 belief state); velocity then becomes inferable from consecutive frames.

Relevance: partly predictable nuisance can derail a JEPA; fully random nuisance doesn't. Stage 4's bouncing ball moves like these dots.

