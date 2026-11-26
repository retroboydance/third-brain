# Why long-horizon planning fails: a taxonomy, with evidence, to choose what to try next

Written 2026-11-25, after the grid-P0 / grid-P3 horizon sweep (theory-notes §14). Purpose: name the separate mechanisms that make long-horizon planning hard, say what the literature and our own runs show for each, and turn that into candidate approaches ranked by how general they are (owner's rule: no task-specific adapters).

Sources are paraphrased; numbers are as reported by the paper. References with links are at the end.

---

## 0. Two pieces of arithmetic that frame everything

**(a) Per-step reliability compounds.** If each step of a plan or its execution succeeds independently with probability p, a task of H steps succeeds with p^H.

| p | H = 16 | H = 32 | H = 64 | H = 128 |
|---|---|---|---|---|
| 0.99 | 0.85 | 0.72 | 0.53 | 0.28 |
| 0.999 | 0.98 | 0.97 | 0.94 | 0.88 |

Intuition: a small gain in per-step accuracy buys a *large* gain in feasible horizon. Sinha et al. (2025) make exactly this point for LLM agents: marginal single-step gains compound into much longer completable tasks. And the assumption of independence is optimistic: they find per-step accuracy itself *falls* as the task proceeds, because the model conditions on its own earlier mistakes.

**(b) Model error compounds through the dynamics.** Let the learned transition f̂ have one-step error ε (‖f̂(z) − f(z)‖ ≤ ε on the data) and let f be L-Lipschitz. The error after H open-loop steps, e_H, obeys e_{k+1} ≤ L e_k + ε, so

  e_H ≤ ε (1 + L + … + L^{H−1}) = ε (L^H − 1)/(L − 1).

Derivation: unroll the recursion from e_0 = 0; it is a geometric series. Check, H = 64: L = 1.05 → 434 ε; L = 1 → 64 ε; L = 0.95 → 19 ε. Expanding (chaotic, contact-rich) dynamics blow up; contracting dynamics saturate — **but a contracting *learned* model is not a fix**, because contraction is itself an error (F2 below). The bound also assumes the model is only ever queried on the data; planning breaks that (F3).

So planning success ≈ P(imagination right) × P(cost ranks plans right) × P(search finds the best plan) × P(execution recovers from slips). Each factor decays with H for a different reason. The taxonomy below follows that split.

---

## 1. The failure modes

Each entry: mechanism · literature · our evidence · what would address it.

### F1. Compounding one-step error (the imagination drifts)

- **Mechanism.** A one-step model is trained on true inputs but rolled out on its own outputs; errors feed back (§0b).
- **Literature.** Lambert, Pister & Calandra (2022) study this directly and call for models beyond one-step. Diffuser (Janner et al. 2022) generates the whole trajectory at once and is trained for trajectory accuracy, so it sidesteps autoregressive compounding — at the cost of not planning beyond the lengths seen in training (Multiscale Diffusion, 2025). Multi-step losses with decaying weights improve long-horizon fit (Benechehab et al. 2023).
- **Ours.** We already train open-loop for K = 4 steps. Latent error grows with k (grid-P0 0.400 at k = 32), position error 0.031 → 0.090 from k = 8 to 32.
- **Approaches.** Longer self-fed training horizons (K = 8–16, with remat); a K-curriculum; whole-segment prediction (multi-step heads, diffusion over latent segments).

### F2. Regression to the mean: the imagination averages and shrinks

- **Mechanism.** The MSE optimum is the conditional mean E[z′ | z, a]. Where the future is uncertain, the mean is a blend of futures — "smeared", shorter than any real latent (theory-notes §14: E‖E[z′|z]‖² = E‖z′‖² − E tr Var(z′|z)). Iterated, rollouts contract onto an attracting set.
- **Literature.** LeHami (Yalovetzky et al. 2026) makes this argument and shows MLP/transformer predictors contract at long horizons. DreamerV2 (Hafner et al. 2021) switched to categorical latents, partly because a Gaussian latent cannot represent multimodal transitions. AD-WM (2026) notes a related trap: when steps are small, an action-*insensitive* predictor (z′ = z) already has low error, so low prediction loss does not mean the model can tell actions apart.
- **Ours.** First-step imagined motion is 0.67× (P0) / 0.70× (P3) the real motion. **Grid-P3 fixes the norm but not the averaging**: with β ≈ ½ it blends old and new latents at full length. Its planning edge shrinks with horizon (0.48/0.46/0.41 vs P0 0.41/0.43/0.42; paired H 64 McNemar p = 1.0). So norm preservation alone is not the lever.
- **Approaches.** Commit to one future: sample at temperature T (we have σ), discrete/codebook latents, or a diffusion/flow predictor; train with a loss that rewards sharp samples (e.g. energy/CRPS-type scores) instead of MSE.

### F3. Off-manifold imagination and planner exploitation

- **Mechanism.** The planner proposes action sequences no data-collecting policy produced. The model is unconstrained there, and the optimiser actively *searches for* the model's errors, because a mistaken "goal reached" is the cheapest outcome.
- **Literature.** Parthasarathy et al. (2025): planning drives world models into rarely seen latent regions where errors compound; they fine-tune on planner-generated trajectories (Online WM) and on perturbed actions (Adversarial WM). DeepMind (2021) report planners making a humanoid float and tunnelling a ball through a cup. "Imperfect World Models are Exploitable" (2026) argues exploitation is essentially unavoidable over large policy sets and derives a safe horizon. GRASP (Psenka et al. 2026) names the same brittleness for gradient planners: states can be fooled into looking as if they've reached the goal.
- **Ours.** The longest-maze GIF shows imagined routes cutting through walls between replans. Our data is random walks; long, purposeful routes are exactly what the model never saw. Wall-crossing rate in 32 steps is 1–3% per episode, but the planner selects for those 1–3%.
- **Approaches.** Penalise predicted uncertainty in the cost (we already output σ — zero new parts); ensembles/disagreement; fine-tune the model on the trajectories the planner actually chooses (Online WM — general, data-only); action priors that keep plans near the data.

### F4. The cost is uninformative or misleading far from the goal

- **Mechanism.** A terminal cost like ‖z_H − z_goal‖ is myopic: in a maze, straight-line closeness is anti-correlated with progress behind a wall. Far from the goal the landscape is flat or deceptive.
- **Literature.** TD-MPC / TD-MPC2 plan over a short horizon and bootstrap the rest with a learned terminal value. SoRB (Eysenbach et al. 2019): goal-conditioned RL reaches nearby goals but degrades quickly with distance; they search a graph of replay-buffer states with the value function as edge weights. HIQL: value estimates for distant goals are too noisy to rank actions (signal-to-noise), hence subgoals. QRL / quasimetric methods: the optimal goal-reaching value is a quasimetric (triangle inequality), a strong structural prior. FF-JEPA: flat CEM with a terminal goal-latent cost collapses on long Push-T tasks. Temporal straightening (Wang et al. 2026): with curved latent trajectories, Euclidean latent distance is a poor proxy for geodesic distance.
- **Ours.** This was the biggest lever so far: straight-line oracle 0.66, learned step-distance head lifted the learned planner from 0.26 to 0.41 (whole-maze ρ 0.16 → 0.81). But greedy descent on the head is 0.19, *below* straight line (0.23): the head ranks distant pairs well but has local dents.
- **Approaches.** Quasimetric head (enforce the triangle inequality architecturally — general, not a maze adapter); multistep/Monte-Carlo targets for the head; temporal straightening so latent distance itself approaches step distance.

### F5. Search: the space grows exponentially and the landscape gets rugged

- **Mechanism.** CEM over H × |A| dimensions with a fixed sample budget covers an ever-smaller fraction. Gradient planning instead suffers ill-conditioning (the Jacobian product over H steps) and local minima from detours.
- **Literature.** GRASP (2026) lists three pains: ill-conditioned gradients through repeated model application, non-greedy landscapes with many local minima (going around a wall), and adversarial sensitivity. Its lifted-state, noisy-state planner reaches 10.4% vs CEM 2.8% on Push-T at H = 80 — better, but still low.
- **Ours.** **Probably not our bottleneck yet**: the oracle (true dynamics, same CEM, same budget) *rises* with horizon, 0.66 → 0.73 → 0.82. If search were failing, the oracle would fall too.
- **Approaches.** Keep in reserve: collocation / lifted states, more samples at long H, warm-starting from a learned prior.

### F6. Learning signal degrades with horizon (value/distance learning)

- **Mechanism.** TD bootstrapping propagates errors over many backups; Monte-Carlo targets are high-variance. Either way, accuracy for far goals is worse than for near ones.
- **Literature.** Park et al. (2025): offline RL fails to scale with data, and the main cause is the horizon; horizon reduction (n-step returns, hierarchical policies) restores scaling.
- **Ours.** Our head failed until trained on 256-step episodes (33-frame clips → local distances only). Goals 16–32 steps away still succeed only 16–18% vs oracle 44–69%.
- **Approaches.** n-step / multistep quasimetric targets; hierarchy (F10).

### F7. Representation not organised for planning

- **Mechanism.** The latent space can be faithful (decodable) yet geometrically wrong for planning: curved trajectories, nuisance directions, slow-feature collapse, scrambled codes.
- **Literature.** Temporal straightening (2026) improves planning with a curvature regulariser on JEPA latents. H-JEPA's appendix: marginal SIGReg can't rule out slow-feature collapse. PLDM (Sobal et al. 2025): JEPA latent planning generalises best to new layouts from suboptimal data — representation and data quality interact.
- **Ours.** §13: global encoders stored a scrambled agent code that passed SIGReg and dropped walls; radius-0 locality fixed it. The step-distance head is a learned geometry bolted on afterwards.
- **Approaches.** Straightening or temporal-distance-aware regularisers in the encoder itself, so the planning geometry comes from representation learning rather than a separate head.

### F8. Data coverage

- **Mechanism.** Models and costs learn what the data shows. Random-walk data contains few long, directed traversals; diffusion planners can't plan longer than training segments.
- **Literature.** PLDM varies data quality systematically; Multiscale Diffusion on the training-length limit.
- **Ours.** All data are random-policy rollouts. Long routes are rare, which hurts F1, F3, F4 and F6 at once.
- **Approaches.** Exploration-driven or planner-in-the-loop data (Online WM is one form); stitching via graph search.

### F9. Open-loop execution, slips and self-conditioning

- **Mechanism.** A plan is executed while the world diverges from imagination; errors in execution compound (§0a) unless the agent re-observes and recovers.
- **Literature.** METR: AI agents' 50%-success task length has doubled about every 7 months, and progress came mainly from reliability and adapting to mistakes. Sinha et al. (2025): LLMs self-condition on their own errors; thinking models mitigate it. PlanBench: LLMs perform poorly at classical planning.
- **Ours.** MPC replanning every 4 steps is our closed loop. A planner analogue of self-conditioning: warm-starting CEM from the previous (wrong) plan.
- **Approaches.** Replan every step for the final evaluation; measure warm-start vs cold-start.

### F10. No temporal abstraction

- **Mechanism.** Flat planning in primitive actions makes every other factor scale with the full horizon. Subgoals cut the effective horizon: two problems of length H/2 instead of one of length H.
- **Literature.** Director (Hafner et al. 2022) picks latent goals inside a world model and solves sparse 3D mazes. HIQL: subgoal policies get clearer value signals. H-JEPA: multi-level JEPAs with gradient planning traverse mazes. FF-JEPA: subgoal latent planner, but trained by imitation. Park et al. 2025: horizon reduction is what scales.
- **Ours.** Kept in mind, not built (owner decision).
- **Approaches.** Graph search over latent states (SoRB-style, no new learned parts) as the cheapest form of abstraction; H-JEPA-style learned hierarchy later.

---

## 2. Where our bottleneck is: the evidence so far, and the missing cells

The cleanest diagnostic is a factorial: swap one component for the truth at a time.

| dynamics ↓ / cost → | straight line | learned head | true step distance (BFS) |
|---|---|---|---|
| **true** | 0.66 / 0.73 / 0.82 (have) | **missing** (serpentine stage: 0.94–1.00) | ceiling |
| **learned (P0)** | not run for the grid model | 0.41 / 0.43 / 0.42 (have) | **missing** |

(H = 16 / 32 / 64, same 128 held-out episodes.)

- *True dynamics + learned head* tells us how much of the gap is the head (F4/F6).
- *Learned dynamics + true BFS cost* (decode the agent position from imagined latents, look up the true step distance) tells us how much is imagination (F1–F3). Our decoder already exists.

Both cells are flags on `scripts/grid_planning.py`: `--modes true_head probe_steps` (true dynamics + learned head; learned dynamics + true step distance through a patch position probe, held-out error 0.07 steps).

**Result (2026-11-25, same 128 episodes):**

| same 128 episodes, replan every 4 | H = 16 | H = 32 | H = 64 |
|---|---|---|---|
| learned dynamics + learned head (flat P0) | 0.406 | 0.430 | 0.422 |
| learned dynamics + **true** step distance (`probe_steps`) | 0.484 | 0.531 | 0.555 |
| **true** dynamics + learned head (`true_head`) | 0.680 | 0.758 | 0.805 |
| true dynamics + straight line (oracle) | 0.66 | 0.73 | 0.82 |

Paired (exact McNemar, only-first / only-second): flat vs probe_steps 3 / 13 (p = 0.021) at H 16, 3 / 20 (p = 0.0005) at H 64; flat vs true_head 3 / 38 (p = 1e-8) at H 16, 1 / 50 (p = 5e-14) at H 64; probe_steps vs true_head 5 / 30, 5 / 34, 6 / 38 (p ≤ 2e-5) at H 16 / 32 / 64. (Flat H 32, `2026-11-24-grid-planning-12`, predates per-episode outcomes.)

Reading: (1) **imagination is the main bottleneck**: perfect dynamics adds +0.27 / +0.33 / +0.38 and the gap grows with H; a perfect cost adds +0.08 / +0.10 / +0.13. (2) With the true cost, learned dynamics *does* gain from longer look-ahead (0.48 → 0.56), so the flat planner's flat line at ≈ 0.42 is partly the learned head too. (3) With true dynamics the head is about as good as a straight line (0.68 / 0.76 / 0.81 vs 0.66 / 0.73 / 0.82): it lets learned imagination plan, but adds little over straight-line distance when dynamics are perfect. Next: shorten imagined rollouts (hierarchy, theory-notes §15) and make imagination more accurate.

What we can already say: search (F5) is not limiting at H ≤ 64 (the oracle rises). Representation (F7) and cost (F4) gave the gains so far. Norm-preserving transitions (P3, aimed at F2) didn't help at long H. The two missing cells will say whether imagination or cost is next.

---

## 3. Candidate approaches, ranked by generality (fewest add-ons first)

| # | approach | addresses | new parts | cost to try |
|---|---|---|---|---|
| 0 | **Factorial diagnostic** (two missing cells above) | tells us which of F1–F4 | none | 2 planning runs |
| 1 | **Uncertainty penalty in the cost**: cost + λ·Σ σ along the rollout | F3 | none (σ exists) | 1 flag, sweep λ |
| 2 | **Longer self-fed training** (K = 8–16, curriculum) | F1, F2 | none | WM retrain |
| 3 | **Planner-in-the-loop data** (Online WM: add executed plans to training) | F3, F8 | none (data only) | loop script |
| 4 | **Commit to one future**: temperature sampling (have σ) or discrete latent | F2 | small | sampling now; discrete = new model |
| 5 | **Quasimetric head / multistep targets** | F4, F6 | head architecture | head retrain |
| 6 | **Temporal straightening in the encoder** | F7, F4, F5 | one loss term | WM retrain |
| 7 | **Graph search over latent states** (SoRB-style, head as edge weights) | F4, F5, F10 | memory of states | moderate |
| 8 | **Learned hierarchy** (H-JEPA) | F10, F6, F5 | second level | large |
| 9 | Lifted-state / gradient planner (GRASP) | F5 | planner | only if F5 appears |

Suggested order: 0 → 1 → (2 or 5, whichever cell §2 implicates) → 4 → 6/7. Items 0–3 add no task-specific machinery; 5–6 change *what* is learned, not *how the task is solved*, so they also satisfy the owner's generality rule. P3 remains worth testing across seeds, but the evidence says it is not the main lever.

Things to test numerically before relying on them (CLAUDE.md research conventions): the §0b bound against measured error growth for P0/P3 (fit L from rollouts); whether σ actually rises on wall-crossing imagined steps (prerequisite for #1).

---

## References

- Lambert, Pister, Calandra (2022). Investigating Compounding Prediction Errors in Learned Dynamics Models. https://arxiv.org/abs/2203.09637
- Lambert, Amos, Yadan, Calandra (2020). Objective Mismatch in Model-based RL. https://arxiv.org/abs/2002.04523
- Benechehab et al. (2023). Multi-timestep models for MBRL. https://arxiv.org/abs/2310.05672
- Janner, Du, Tenenbaum, Levine (2022). Planning with Diffusion for Flexible Behavior Synthesis (Diffuser). https://arxiv.org/abs/2205.09991
- Extendable Planning via Multiscale Diffusion (2025). https://arxiv.org/abs/2503.20102
- Bachmann & Nagarajan (2024). The Pitfalls of Next-Token Prediction. https://arxiv.org/abs/2403.06963
- Yalovetzky, Balestriero, LeCun (2026). LeHami. arXiv:2610.15267 (notes: `docs/papers/yalovetzky2026-lehami.md`)
- Hafner et al. (2021). Mastering Atari with Discrete World Models (DreamerV2). https://arxiv.org/abs/2010.02193
- AD-WM: Action-Discriminative World Models (2026). https://arxiv.org/abs/2609.30264
- Parthasarathy et al. (2025). Closing the Train-Test Gap in World Models for Gradient-Based Planning. https://arxiv.org/abs/2512.09929
- Learning Dynamics Models for Model Predictive Agents (2021). https://arxiv.org/abs/2109.14311
- Imperfect World Models are Exploitable (NeurIPS 2026). https://neurips.cc/virtual/2026/poster/154874
- Psenka, Rabbat, Krishnapriyan, LeCun, Bar (2026). Parallel Stochastic Gradient-Based Planning for World Models (GRASP). https://arxiv.org/abs/2602.00475 · blog https://bair.berkeley.edu/blog/2026/04/20/grasp/
- Hansen, Wang, Su (2022). TD-MPC. https://arxiv.org/abs/2203.04955 · Hansen, Su, Wang (2024). TD-MPC2. https://arxiv.org/abs/2310.16828
- Eysenbach, Salakhutdinov, Levine (2019). Search on the Replay Buffer. https://arxiv.org/abs/1906.05253
- Park, Ghosh, Eysenbach, Levine (2023). HIQL. https://arxiv.org/abs/2307.11949
- Wang, Torralba, Isola, Zhang (2023). Quasimetric RL. https://arxiv.org/abs/2304.01203 · Zheng et al. (2025). Multistep Quasimetric Learning. https://arxiv.org/abs/2511.07730
- Park et al. (2025). Horizon Reduction Makes RL Scalable. https://arxiv.org/abs/2506.04168
- Wang et al. (2026). Temporal Straightening for Latent Planning. https://arxiv.org/abs/2603.12231
- Zhang et al. (2026). H-JEPA. arXiv:2610.06805 (notes: `docs/papers/zhang2026-h-jepa.md`)
- Masip et al. (2026). FF-JEPA. arXiv:2606.09311 (notes: `docs/papers/masip2026-ff-jepa.md`)
- Sobal, Zhang et al. (2025). Planning with Latent Dynamics Models (PLDM). https://arxiv.org/abs/2502.14819
- Zhou, Pan, LeCun, Pinto (2025). DINO-WM. https://arxiv.org/abs/2411.04983
- Hafner, Lee, Fischer, Abbeel (2022). Deep Hierarchical Planning from Pixels (Director). https://arxiv.org/abs/2206.04114
- Kwa, West et al. (METR, 2025). Measuring AI Ability to Complete Long Tasks. https://arxiv.org/abs/2503.14499
- Sinha, Arun, Goel, Staab, Geiping (2025). The Illusion of Diminishing Returns. https://arxiv.org/abs/2509.09677
- Valmeekam et al. (2023/2024). PlanBench; LLMs Still Can't Plan; Can LRMs? https://arxiv.org/abs/2206.10498 · https://arxiv.org/abs/2409.13373
