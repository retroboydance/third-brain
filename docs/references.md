# References

Verify details (venue, year, equations) against the source before citing in a write-up.

## Core
- Balestriero & LeCun (2025). *LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics.* arXiv:2511.08544. Code: github.com/rbalestr-lab/lejepa. SIGReg, why the isotropic Gaussian.
- Chen & Boche (2026). *Robust Joint Message and State Communication Under Arbitrarily Varying Jamming.* IEEE Trans. Inf. Theory 72(10). Symmetrizability, average vs maximal error.

## JEPA world models and latent planning
- Assran et al. (2025). *V-JEPA 2.* Action-conditioned JEPA, planning with CEM.
- Zhou et al. (2024). *DINO-WM.* Planning with pretrained visual features; PointMaze, Push-T, Wall environments.
- Sobal et al. (2025). Planning with latent dynamics models from reward-free offline data (JEPA-style, two-rooms navigation).

## Recurrences with rotation and decay
- Orvieto et al. (2023). *Resurrecting Recurrent Neural Networks for Long Sequences* (LRU).
- Gu & Dao (2023). *Mamba: Linear-Time Sequence Modeling with Selective State Spaces.*
- Arjovsky, Shah & Bengio (2016). *Unitary Evolution Recurrent Neural Networks.*

## Gaussian-invariant Markov kernels
- Cotter, Roberts, Stuart & White (2013). *MCMC Methods for Functions* (pCN).
- Ho, Jain & Abbeel (2020). *Denoising Diffusion Probabilistic Models* (variance-preserving forward process).

## Arbitrarily varying channels
- Csiszár & Narayan (1991). *Capacity of the Gaussian Arbitrarily Varying Channel.*
- Hughes & Narayan. *The Capacity of a Vector Gaussian Arbitrarily Varying Channel* (double water-filling).

## Group structure in representations
- Higgins et al. (2018). *Towards a Definition of Disentangled Representations.*

## Learning resources
- MacKay. *Information Theory, Inference, and Learning Algorithms* (free online).
- Cover & Thomas. *Elements of Information Theory.*
- Deisenroth, Faisal & Ong. *Mathematics for Machine Learning* (free online).
- MiniGrid (Farama Foundation): reference for gridworld memory tasks.

## Learned distances for planning (theory-notes §11)

- Wang, Torralba, Isola, Zhang (2023). *Optimal Goal-Reaching Reinforcement Learning via Quasimetric Learning* (QRL). ICML. The max-subject-to-local-constraint objective; quasimetrics for irreversible dynamics.
- Liu, Feng, Liu, Stone (2023). *Metric Residual Networks for Sample Efficient Goal-Conditioned Reinforcement Learning* (MRN). AAAI; arXiv:2208.08133. The symmetric + max-relu asymmetric distance (§12).
- Eysenbach, Salakhutdinov, Levine (2019). *Search on the Replay Buffer: Bridging Planning and Reinforcement Learning* (SoRB). NeurIPS. Graph search over replay states with a learned distance (avenue B).
- Zhang, Terver, Rabbat, LeCun, Balestriero (2026). *H-JEPA: End-to-End Learning of Hierarchical World Models for Visual Planning.* arXiv:2610.06805. SIGReg at every level; stride-2 levels; AntMaze 18.0% (LeWM) -> 73.3% (3 levels). Notes incl. the theory appendix (marginal regularizers can't exclude slow-feature collapse; SIGReg barrier when time is pooled; IDM floor): `docs/papers/zhang2026-h-jepa.md`.
- Zhang et al. (2026). *Hierarchical Planning with Latent World Models* (HWM). arXiv:2604.03208. Multi-scale predictors in one latent space; PLDM Diverse Maze 44% -> 83%.
- Yalovetzky, Balestriero, LeCun (2026). *LeHami: Symplectic Latent Dynamics Toward Long-Horizon Rollouts in World Models.* arXiv:2610.15267. Leapfrog step of a learned action-conditioned Hamiltonian as the JEPA predictor; volume-preserving rollouts; free predictors contract. Notes and the link to our P3 and to HMC: `docs/papers/yalovetzky2026-lehami.md`.
- Horowitz (1991). *A generalized guided Monte Carlo algorithm.* Phys. Lett. B 268. Partial momentum refresh p ← ρp + √(1 − ρ²)ξ, which preserves N(0, I) (same form as our VP update).
- Masip, Swinnen, Hu, Detry, Tuytelaars (2026). *FF-JEPA: Long-Horizon Planning in World Models with Latent Planners.* arXiv:2606.09311. Action-free subgoal predictor trained on expert demonstrations + CEM to each subgoal; Push-T long horizon 3.5% (flat LeWM) → 92%. Notes: `docs/papers/masip2026-ff-jepa.md`.

## Hierarchical latent planning (theory-notes §15)

- Zhou, Wu, Cui, Ballas, Assran, Pinto, LeCun (2026). *Hierarchical World Models with Implicit Dynamics* (ID-WM). arXiv:2610.42146. Diffusion high level searched through its N(0, I) noise ("implicit actions"), DINO-WM-style low level as inverse dynamics; state-based, single-layout mazes. Notes: `docs/papers/zhou2026-id-wm.md`.
- Caselli, Massafra, Punzo, Lo Sardo, Pantelidis, Bhethanabhotla (2026). *Mind the Gap: Promises and Pitfalls of Hierarchical Planning in LeWorldModel.* arXiv:2607.12547. Naive hierarchy hurts; constrain high-level search to the data. Notes: `docs/papers/caselli2026-hi-lewm.md`. (HWM, arXiv:2604.03208, is listed under §11 above; notes: `docs/papers/zhang2026-hwm.md`.)
- He, Zhao, Pan, et al. (2026). *cmHC: Balancing Stream Mixing in Hyper-Connections via Geometric Contraction.* arXiv:2611.27193. Under- vs over-mixing of residual streams in the Birkhoff polytope; our Gaussian-preserving counterpart is orthogonal mixing. Notes: `docs/papers/he2026-cmhc.md`.
