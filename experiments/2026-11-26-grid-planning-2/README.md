# Distance head check (held-out mazes)

Head: from `experiments/2026-11-24-grid-planning-8`; pairs within one episode.

Whole maze ρ 0.810, greedy 0.19 (straight line 0.23).

| true steps | 0-4 | 4-8 | 8-12 | 12-16 | 16-20 | 20-24 | 24-28 | 28-32 | 32-40 | 40-48 | 48-64 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| head d | 2.1 | 6.2 | 11.7 | 14.9 | 19.5 | 20.1 | 23.6 | 22.8 | 21.2 | 14.4 | – |

Spearman ρ within 0–16 steps 0.78, 16+ steps 0.14.

**Conclusion (reference: the within-episode head of `2026-11-24-grid-planning-8`):** accurate up to about 20 steps (estimate ≈ true steps), flat from 20 to 32, then *falling* (14 at 40–48 steps): far goals look near. ρ 0.78 within 0–16, 0.14 beyond. Training pairs came from one 256-step random walk, whose frames are rarely more than about 20 maze steps apart (simulation: median 20, 90th percentile 28). This is the cost failure behind the stress-set results (no progress on 32–48-step routes).
