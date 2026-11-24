# H-JEPA: End-to-End Learning of Hierarchical World Models for Visual Planning

Zhang, Terver, Rabbat, LeCun, Balestriero (2026). arXiv:2610.06805. https://arxiv.org/pdf/2610.06805
Notes read from the arXiv text on 2026-11-24 (the PDF itself couldn't be downloaded from Claude's sandbox; save it next to this file as `zhang2026-h-jepa.pdf`). Paraphrased; numbers as reported. Where the extraction was unclear it says so.

## The model in one paragraph

Up to four levels. Level 1 is LeWM: ViT-Tiny encoder ([CLS] token, MLP projector with BatchNorm), causal-transformer predictor (4 layers, 8 heads, width 192, FF 1024, AdaLN action conditioning). Each higher level: a 2-layer MLP encoder (hidden 384) on the lower level's latents (window w = 1, so pointwise, no temporal pooling), stride s = 2 (DROID: 3), a one-layer transformer that pools the 2 lower actions into a 4-D macro-action, and its own causal predictor (context c = 3). SIGReg at every level (M = 1024 projections), no EMA, no stop-gradient. End-to-end training.

## Training settings (single-scene environments)

- AdamW, weight decay 1e-3, 1% warm-up then cosine, grad clip 1.0, bfloat16; peak LR 5e-5 (level 1), 1e-5 (upper levels); batch 128 clips; seeds 42/43/44.
- Latent dim: FourRoom 192, AntMaze 384, Push-T 192, Cube 192. Frame/patch: 224/14 (AntMaze 64/4).
- SIGReg λ (LeWM / H-JEPA): FourRoom 0.72 / 0.18; AntMaze, Push-T, Cube 0.09 / 0.09.
- Frames per training clip at level 1: 4 (LeWM), 7 (2 levels), 13 (3), 25 (4).
- Data: FourRoom 1.0M transitions; AntMaze 10.05M (explore + stitch); Push-T 2.34M frames; Cube 9,800 episodes × 200 steps.
- DROID: ViT-S/16, predictor width 384 × 12 layers, SIGReg λ1 = 0.08, λ2 = 0.16, **IDM weight γ1 = 100, γ2 = 50** (without it "performance is zero"), macro-action 8-D, batch 256, LR 5e-4, 100 epochs.

## Planner

- **Gradient-based**, not CEM: AdamW through the latent rollout, ≤ 90 iterations, early stop when the best cost stalls; S candidates in parallel (LeWM: FourRoom 200, AntMaze 100, Push-T 800, Cube 800).
- Init: level 1 from a standard Gaussian (normalised actions); upper levels from a per-dimension Gaussian fitted to the last 4,000 training macro-actions, clipped to the 2nd–98th percentiles.
- **Costs are terminal:** last two predicted states at level 1, last state at upper levels. Top level matches the goal latent; each lower level matches the upper level's predicted subgoals (encoded into the upper latent space), intermediate-subgoal weight β (closed loop K = 1; open loop K = H with β = 0 or β > 0; DROID β = 0.5).
- **Frame skip:** one level-1 predicted step = 5 env steps. Two level-1 action blocks (10 env steps) are executed, then replan.
- Horizons (predicted steps per level), e.g. AntMaze: LeWM 23; 2 levels (4, 9); 3 levels (4, 2, 5); 4 levels (3, 2, 2, 3). FourRoom 3 levels (2, 2, 6).
- Episode budgets: FourRoom 210, AntMaze 350, Push-T 90, Cube 30 env steps. Settings chosen under a 100 TFLOP per episode budget.

## Environments

- **FourRoomDistractors** (theirs): four rooms, two walls each with one door; **each door closed with probability 0.5 at reset**, so the route changes per episode; ego agent 2.5 px/step; a distractor moving smoothly, teleporting at Poisson intervals (mean 35 steps). 3,750 episodes × 400 steps; noised shortest-path expert + smooth random exploration. Eval: 50 tasks, held-out expert frame pairs 75 steps apart, start and goal two rooms apart.
- **Visual AntMaze**: OGBench visual-antmaze-medium (fixed layout as far as the text says), 64 × 64, 8-D torque + 27-D proprio; explore + stitch data, 12,500 episodes × 400 steps each. Eval: 50 tasks between cells at grid distance 3 (≈ 82 steps), success within 1.0 of the goal xy within 350 steps.
- Push-T (DINO-WM data), OGBench Cube (single cube), DROID (real robot video, offline "Fréchet fidelity" only).

## Results (success %, mean ± SE over 3 seeds)

| | LeWM (flat) | H-JEPA 2 levels | 3 levels | 4 levels |
|---|---|---|---|---|
| AntMaze | 18.0 ± 3.5 | 39.3 ± 3.7 | **73.3 ± 3.5** | 63.3 ± 7.7 |
| FourRoom Distractors | 40.7 ± 6.8 | 81.3 ± 6.7 | **96.0 ± 1.1** | 80.0 ± 4.0 |
| OGBench Cube | 32.0 ± 6.1 | 47.3 ± 2.7 | **60.0 ± 5.0** | 55.3 ± 4.4 |
| Push-T | 40.0 ± 2.3 | **45.3 ± 1.3** | 17.3 ± 3.5 | 0.7 ± 0.7 |

- Push-T gets worse with depth: short episodes leave the 3- and 4-level models 58% and 14% of LeWM's training transitions.
- **Cost-space ablation:** planning flat at level 1 but scoring with an upper level's latent ("projection") helps on AntMaze and FourRoom, not on Cube or Push-T; the full hierarchical planner is best everywhere it works. Their stated conclusion: an upper-level cost need not by itself improve planning.
- **Monotonicity (Table 10, Spearman of cost along expert paths):** full-horizon goal cost at level 1 0.48–0.75; subgoal tracking 0.89–1.00 (H-JEPA). AntMaze: HWM L1 0.48, L2 0.52, H-JEPA L2 0.68, subgoal 0.94.
- Cost landscape (3-level AntMaze): level-1 distance to the goal is nearly constant away from it; higher-level costs rise smoothly along corridors.
- Probes (2-layer MLP): body state and distractor position become less recoverable at higher levels; agent position stays. Hierarchy helps where the "frequency gap" between fast and slow content is large (AntMaze 8.3×, FourRoom/Humanoid 3.1–12.7×), not where it's small (Push-T, Cube, DROID 1.2–1.6×).

## Theory appendix (the part most relevant to us)

Setup: latent state ξ_t = (b, x_t, y_t): background b (constant within an episode, varies across episodes), agent-controlled foreground x_t, action-independent distractors y_t.

- **Slow-feature collapse** (Def. 1): z_t depends only on b, i.e. constant within each episode. Degree χ = E_b[tr Var_t(z_t | b)] / tr Var(z_t): the within-episode share of latent variance (0 at collapse).
- **Theorem 1:** the best achievable prediction loss E(E) ≥ ν(E) (the embedding variance left after knowing the full state and action); E(E) = 0 iff z_{t+1} is a function of (z_t, a_t). Reading only b costs nothing (ν = 0, predictor = identity); reading x or y costs its unpredictable part.
- **Proposition 1:** any regularizer of the *marginal* law of z (SIGReg, VICReg-style variance–covariance, whitening, entropy) admits an encoder that encodes only the background with zero prediction loss: map b to Unif[0, 1], push that to the target law (e.g. N(0, I)), predict with the identity. With finitely many scenes law(b) is atomic, so the construction fails exactly only for a single scene. Excluding collapse needs a constraint on the joint law across time.
- **Proposition 2 ("SIGReg barrier"):** if SIGReg's sample axis pools several timesteps of the same sequence, a collapsed encoder repeats each value T times, so the statistic (prefactor n, but only n/T distinct values) is inflated to ≈ T·κ (κ = expected statistic on Gaussian samples): an excess Δ = λ(T − 1)κ. With (T, N, D) grouping (one test per timestep, across the N sequences) there is no repetition and Δ = 0. Measured: runs that pool time collapse anyway (χ 0.008–0.016); so the barrier doesn't save them.
- **Proposition 3 (IDM floor):** with an inverse-dynamics head predicting a_t from (z_t, z_{t+1}), a collapsed encoder pays at least (1/d_a)·mean_t[tr Var(a_t) − tr Var(E[a_t | b])], = 1 for unit-variance actions independent of the scene. This is the Ω(1) barrier they rely on.
- **Time repulsion** (λ_sim < 0 on ‖z_{t+1} − z_t‖²): prefers a feature f over the background iff θ(f) = (irreducible risk)/(temporal roughness) < |λ_sim|. In practice it didn't select usefully; measured θ̂ = 0.51 for their predictor.
- Implementation notes: SIGReg on [0, 3] with 17 trapezoid knots (as ours); distributed SIGReg must all-reduce the empirical characteristic functions before the quadrature (a per-shard version drifted 14%).

## What this means for third-brain

1. **Our two failures are the two halves of their Prop. 1 story.** Their DROID encoder kept the episode-constant background and dropped the agent; our whole-frame and global-patch encoders kept the agent and dropped the episode-constant maze. Both are allowed by a marginal regularizer: SIGReg checks the spread of z, not which factor provides it. Their fix (IDM) forces action-relevant content; our fix (local encoder + per-position SIGReg) forces each position's content. Neither is SIGReg's doing alone.
2. **We pool time into SIGReg's sample axis** (grid world model: B·(T+1) = 544 frames per position = 32 episodes × 17 timesteps). Static wall patches repeat 17 times per episode, which by Prop. 2 inflates the statistic. That fits our grid model's SIGReg sitting at ≈ 70 against a Gaussian value of 1.05. Here the "barrier" penalises exactly the content we want (static walls), though the walls survived (1-NN 0.99). Option: SIGReg grouped per (timestep, position) across episodes. Untested; per-test sample size would drop to 32.
3. **Planning cost.** Their full-horizon level-1 goal costs are poorly monotone (0.48–0.75), like our latent cost; subgoal/upper-level costs 0.89–1.00. Our grid step-distance head is 0.84–0.87 on real grids, 0.72 on imagined ones. Hierarchy is their way to get a monotone cost; a learned step distance is ours.
4. **Compute levers we don't use:** frame skip (1 predicted step = 5 env steps), terminal-only costs, and gradient planning with a fitted macro-action prior. Frame skip alone would cut our grid planning cost ≈ 5×.
5. **FourRoomDistractors is close to our procedural mazes** (random doors per episode = layout changes), and is where hierarchy helped most (40.7% → 96.0%). The hierarchy option noted earlier fits our setting.
