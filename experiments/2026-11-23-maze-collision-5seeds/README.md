# Maze, collision data: P0 vs P3 + innovation over 5 seeds (analysis only)

Combines seeds 0–2 (`experiments/2026-11-22-m4-planning-stage2-serpentine-3`, models `experiments/2026-11-22-m4-variants-stage2-serpentine-reflect0.1`) and seeds 3–4 (`experiments/2026-11-22-m4-planning-stage2-serpentine-4`, models `…-reflect0.1-2`). Same settings: stage 2 serpentine, `reflect_prob = 0.1`, CEM 256 / 32 / 5, replanning every step, T = 120, 128 episodes (seed 1). No new runs.

**Hypothesis (H3, maze):** with a working cost (learned distance) and data that teaches walls, the N(0, I)-preserving recurrence (P3 + innovation) plans better than P0.

| learned-distance success, 5 seeds | H = 8 | 16 | 32 | 64 |
|---|---|---|---|---|
| P0 | 0.35 ± 0.03 | 0.44 ± 0.11 | 0.54 ± 0.11 | 0.57 ± 0.09 |
| P3 + innovation | **0.48 ± 0.14** | **0.49 ± 0.09** | **0.66 ± 0.07** | **0.63 ± 0.08** |
| paired difference per seed (0–4) | +.38 +.05 +.20 +.02 +.01 | +.11 +.08 +.09 −.09 +.07 | +.26 +.19 +.20 −.06 +.05 | −.11 +.18 .00 +.14 +.08 |
| P3 + innovation better | 5/5 | 4/5 | 4/5 | 3/5 |
| paired t (df 4; 2.78 for p = 0.05) | 1.86 | 1.44 | 2.20 | 1.12 |
| ceiling: true dynamics + learned cost (both models) | 0.99 | 0.97 | 0.93–0.94 | 0.93 |

World models (eval set, 5 seeds): 64-step error ÷ copy P0 1.33 (0.89–2.03), P3 + innovation 0.85 (0.65–1.02); ‖ẑ‖/√D at 64: 1.21 vs 1.07. Ghosting on seeds 3–4 (wrong corridor after 8 / 32 steps): P0 5% / 32%, P3 + innovation 5–6% / 27% (seeds 0–2: `experiments/2026-11-22-ghosting-2`).

**Conclusion.** P3 + innovation's mean success is higher at every horizon (+0.05 to +0.13) and it wins 16 of the 20 seed × horizon pairs, but no single horizon reaches significance at 5 seeds (largest t = 2.20 at H = 32), and seeds 3–4 show much smaller gaps than seeds 0–2 (H = 8: +0.02, +0.01 vs +0.38, +0.05, +0.20). **A consistent direction, a modest and seed-dependent size.** The two models' cost and search are identical (true-dynamics ceiling equal to ±0.02), so the difference is their imagination: P3 + innovation's long rollouts are more accurate (0.85 vs 1.33 × copy at 64 steps) and less inflated, but both still sit 0.3–0.6 below the ceiling.
