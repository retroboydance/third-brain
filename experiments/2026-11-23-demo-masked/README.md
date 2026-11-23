# Demo: what masked-patch models imagine under hidden patches

Runs: `experiments/2026-11-23-masked-patches-per_position-r0.25-0.6-sc1-s0` (global), `experiments/2026-11-23-masked-patches-per_position-local0-r0.25-0.6-sc1-s0` (local).

Imagined patch = the training-maze patch (same position) whose true latent is nearest the predicted μ. Accuracy = wall / no-wall right on hidden patches, held-out mazes.

| hidden | global | local | copy nearest visible | always no wall |
|---|---|---|---|---|
| 10% | 0.805 | 0.829 | 0.758 | 0.811 |
| 20% | 0.796 | 0.813 | 0.721 | 0.782 |
| 30% | 0.790 | 0.799 | 0.701 | 0.768 |
| 40% | 0.785 | 0.796 | 0.692 | 0.758 |
| 50% | 0.777 | 0.791 | 0.671 | 0.756 |
| 60% | 0.772 | 0.789 | 0.656 | 0.753 |
| 70% | 0.768 | 0.793 | 0.645 | 0.752 |
| 80% | 0.770 | 0.791 | 0.638 | 0.751 |
| 90% | 0.774 | 0.793 | 0.631 | 0.753 |

`imagination.gif`, `final.png`.

**Conclusion:** global fills hidden patches with agents (its latents are mostly a scrambled agent position). Local imagines generic maze fragments: 2–4 points over always-"no wall", which is the position prior, not this maze.
