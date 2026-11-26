# Distance head check (held-out mazes)

Head: trained here; stitched: 16 walks per maze, cache refreshed every 2000 steps, data OU ρ 0.97, σ 1.0.

Whole maze ρ 0.825, greedy 0.24 (straight line 0.23).

| true steps | 0-4 | 4-8 | 8-12 | 12-16 | 16-20 | 20-24 | 24-28 | 28-32 | 32-40 | 40-48 | 48-64 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| head d | 1.4 | 4.0 | 7.1 | 9.4 | 11.7 | 13.2 | 16.6 | 16.1 | 16.2 | 10.2 | – |

Spearman ρ within 0–16 steps 0.90, 16+ steps 0.46.

**Conclusion:** partial. Against the within-episode head (`2026-11-26-grid-planning-2`, same check): ranking much better at every range (ρ 0.78 → 0.90 within 0–16 steps, 0.14 → 0.46 beyond; held-out pairs 0.873 → 0.906; greedy descent 0.19 → 0.24, now above straight line 0.23); the estimate keeps rising to about 28 steps instead of 20, at a compressed scale (≈ 0.6 per step). Still flat from about 28 steps and falling at 40–48. On *training* mazes it saturates too (ρ beyond 16 steps 0.34), so it is not a generalisation gap: the stitched pairs carried the signal (cross-walk pairs), but a fixed-depth MLP on the whole grid can't compute long route positions (mean pair distance in training stayed ≈ 9–10, as before). Next: a recurrent, propagating head on the patch grid (distance spreads one patch per iteration).
