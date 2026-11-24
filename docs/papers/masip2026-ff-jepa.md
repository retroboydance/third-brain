# FF-JEPA: Long-Horizon Planning in World Models with Latent Planners

Masip, Swinnen, Hu, Detry, Tuytelaars (KU Leuven, 2026). arXiv:2606.09311 (5-page preliminary paper). PDF: `ff-jepa.pdf`. Notes read 2026-11-24; paraphrased.

## What they do

- Base: a pretrained LeWM (encoder E, action-conditioned predictor P) planning with CEM on ‖z_goal − P_AR(z₁, a₁:H)‖² (terminal latent distance).
- Add an **action-free latent planner G** that predicts the next subgoal latent H = 25 env steps ahead from the last W_G subgoals; CEM then reaches each subgoal; replan every 25 steps. Two versions: a deterministic transformer (MSE) and a diffusion model (DiT, predicts N = 3 subgoals).
- **G is trained on successful demonstrations only** (filtered Push-T expert data, subsampled at stride 25), with the frozen encoder. No goal image needed at inference, because the goal is implicit in the demonstrations: in Push-T the target pose is the same in every episode.

## Results (Push-T, success over 256 episodes, single numbers, no seeds or error bars)

| | last 25 steps | last 75 steps | random start |
|---|---|---|---|
| LeWM, flat CEM (needs a goal image) | 94.5% | **3.5%** | **0%** |
| FF-JEPA deterministic | 77.0% | 88.7% | 81.3% |
| FF-JEPA diffusion | 96.1% | 91.8% | 82.4% |

DINO-WM numbers are quoted from another paper under a different protocol (they say so). Success vs budget flattens after about 250 steps, so they attribute the remaining failures to subgoal errors, not planning. Inference: CEM 927 ms per 25-step cycle; deterministic planner +2 ms, diffusion +243 ms. 200 curated demonstrations work almost as well as 8,318 (76% vs 82%).

## Assessment for third-brain

- The claim is really about **flat CEM with a terminal goal-latent cost over long horizons**, not CEM as an optimiser: the cost is uninformative far from the goal and errors compound (the same flatness H-JEPA documents). Our own oracle (true dynamics + straight-line cost) gets 0.66 → 0.84 with CEM up to H = 96, so CEM is not our bottleneck; the model and the cost are. Their own budget ablation points the same way (failures come from subgoals, not search).
- **The fix is imitation, in latent space:** G is a policy over states, learned from expert demonstrations of a single fixed task. It doesn't apply to our setting (random-policy data, arbitrary goals, held-out mazes) without changes, and it conflicts with the owner's preference for generalisation without task-specific add-ons.
- Useful pieces: (1) more evidence that long-horizon latent planning needs a long-range signal: subgoals (theirs, H-JEPA's), or a learned step distance (ours); (2) a goal-conditioned subgoal model trained by **hindsight** (future states of the same episode as goals) would give the same decomposition self-supervised, with no demonstrations; that's a form of the hierarchy option; (3) CEM's cost (≈ 1 s per cycle) is the computational bottleneck, as in our grid planning.
- Evidence strength: preliminary; one task; no seeds; LeWM's random-start baseline is given a goal image from a random other episode, a weak baseline.
