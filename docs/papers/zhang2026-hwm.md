# HWM: Hierarchical Planning with Latent World Models

Zhang, Terver, Zholus, Chitnis, Sutaria, Assran, Balestriero, Bar, LeCun, Ballas (FAIR at Meta, NYU, Mila, Brown), 2026. arXiv:2604.03208 (v3). **PDF not saved**: arXiv is blocked from Claude's sandbox and the VM; download it here as `zhang2026-hwm.pdf`. Notes read 2026-11-25 from the arXiv HTML (the page was long; the limitations section was cut off); paraphrased, numbers as reported.

## Idea

Hierarchy added at inference time over existing latent world models, no hierarchical policies:

- Low-level model F⁽¹⁾: next latent from primitive actions. High-level F⁽²⁾: latent after a temporally extended segment, conditioned on a **latent macro-action** from a learned action encoder (transformer, CLS token) that compresses the variable-length chunk of primitive actions between waypoints. Same latent space for both levels.
- Training: waypoints sampled from trajectories (Franka: N = 3, segments up to 4 s); L1 latent loss, teacher-forced (Franka, Push-T) or autoregressive rollout (Diverse Maze). No rewards.
- Planning: high level optimises H macro-actions so the final latent matches the goal (L1); the **first** predicted subgoal goes to the low level, which plans h primitive steps, executes k, replans. CEM (Franka, Push-T) or MPPI (maze).

## Results

| Diverse Maze (PLDM; **20 held-out 10×10 layouts**) | D 5–8 | D 9–12 | D 13–16 |
|---|---|---|---|
| HIQL | 88% | 73% | 48% |
| PLDM flat | 100% | 84% | 44% |
| PLDM + hierarchy | 100% | 95% | 83% |

| Push-T (DINO-WM) | d = 25 | d = 50 | d = 75 |
|---|---|---|---|
| flat | 84% | 55% | 17% |
| hierarchy | 89% | 78% | 61% |

- Real Franka (VJEPA2-AC, image goals, 5 trials each): pick-and-place cup 0% → 70%, box 0% → 60%, drawer 30% → 70%.
- Up to 3× (Push-T) / 4× (maze) less planning compute.
- Ablations: learned macro-actions 95% / 83% vs concatenated primitive actions 52% / 37% (maze D 9–12 / 13–16). The high-level single-step prediction beats the rolled-out low level beyond about 1.5 s. Capacity-matched flat planners don't catch up.

## Assessment for third-brain

- **Closest published setting to ours**: held-out maze layouts, latent world model (PLDM is JEPA-style), random-ish offline data. Flat PLDM at 13–16 steps: 44%; ours at 16–32 steps: 16–18%. Hierarchy roughly doubles long-route success there.
- Macro-actions vs ID-WM's implicit noise: two ways to parameterise the high-level action. Hi-LeWM (`caselli2026-hi-lewm.md`) shows the macro-action search must be kept near the data.
- Their limitation: coarse subgoals can lose detail the low level needs.
