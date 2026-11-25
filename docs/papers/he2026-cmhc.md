# cmHC: Balancing Stream Mixing in Hyper-Connections via Geometric Contraction

He, Zhao, Pan, Lin, Yang, Wang, Liu, Yu, Gao, Li, Yang, Song, Li (China Telecom Xingchen AGI Lab, HKUST-GZ, HIT-Shenzhen, Huawei), 2026. arXiv:2611.27193v1 (20 Nov 2026). PDF: `he2026-cmhc.pdf` (this folder). Code: github.com/Newiz430/cmHC. Notes read 2026-11-25; paraphrased, numbers as reported.

## Setting

Hyper-connections carry n residual streams x_l ∈ ℝ^{n×d} and update x_{l+1} = H_l^res x_l + (H_l^post)ᵀ f(H_l^pre x_l). mHC constrains H^res to the **Birkhoff polytope** (doubly stochastic matrices: rows and columns sum to 1, spectral norm ≤ 1, so residual propagation is non-expansive); mHC-lite does it exactly as a softmax-weighted convex combination of the n! permutation matrices.

## Claims

- **Under-mixing:** trained H^res stays near the permutation vertex favoured at initialisation (identity, or whichever permutation the bias favours): streams get permuted, not mixed.
- **Fix (cmHC):** replace each permutation P by P′ = λP + (1−λ)/(n−1)·(11ᵀ − P), λ ∈ (1/n, 1). Equivalently H′ = λ′H + (1−λ′)J_n with J_n the uniform matrix and λ′ = (nλ − 1)/(n − 1). Still exactly doubly stochastic (Thm 2.1); every entry ≥ min(λ, (1−λ)/(n−1)) > 0 (Thm 2.2), so mixing is guaranteed. No new parameters.
- **Over-mixing:** the contraction is a Banach contraction towards J_n, so products across layers converge to uniform mixing; Dobrushin's ergodicity coefficient of the product is ≤ ∏ λ′_l (Thm 3.1). Streams become indistinguishable (cosine similarity → 1). A small contraction applied at every layer compounds ("butterfly effect").
- **Trade-off scheme:** moderate contraction (λ = 0.97) only in the first K shallow layers (K = 2 best on GPT-2).

## Results

- nanoGPT (OpenWebText, FineWeb-Edu; 12/24/48 layers; 4 streams): cmHC λ = 0.97, K = 2 has the best average loss rank, but **differences between hyper-connection variants are in the third decimal of the loss** (e.g. 12 layers, OpenWebText val loss 3.4686 vs mHC 3.4775, std about 0.003), and the authors note all methods are on par in one comparison.
- MoE 6B (λ = 0.97) and 300B (λ = 0.96): loss advantage about 0.002 over mHC at 6B, more stable gradient norms. Fused Ascend NPU kernels cut hyper-connection latency by up to 44.8%.

## Assessment for third-brain (theory-notes §15, status: analogy)

- **The principle transfers, the constraint set doesn't.** Convex (doubly stochastic) mixing shrinks Gaussian streams: Σα_i z_i has variance Σα_i² < 1, and repeated mixing collapses streams to their mean, which is our averaging failure (F2 in `docs/long-horizon-failures.md`). In an LLM the branch output and normalisation refresh the scale; in open-loop imagination nothing does. Check (`scripts/checks/s15_stream_mixing.py`): 4 N(0, I) streams, near-identity doubly stochastic mixing: variance 0.74 / 0.31 / 0.25 and |cos| 0.14 / 0.75 / 1.00 after 4 / 24 / 96 steps (cmHC λ = 0.97 collapses faster); orthogonal mixing: variance 1.00 and |cos| 0.10 at every depth.
- **Gaussian-preserving counterpart: orthogonal mixing.** The entrywise square of an orthogonal matrix is doubly stochastic (orthostochastic), so "mixing weights that sum to one" survive as squared weights. Our VP step √(1−β)z + √β ε̂ is the n = 2 case.
- **Mapping of the trade-off:** under-mixing = β → 0 (latent never updates; in a hierarchy, levels ignore each other); over-mixing = β → 1 or convex blending (forgets; subgoal blurred into the low level). "Contract only the shallow layers" ↔ selective β (mix at the agent's patches, near identity on walls) and top-down mixing only when a new subgoal arrives.
- Under orthogonal mixing variance can't collapse, but very large or fast rotations churn which stream carries what: the "moderate, and only where needed" rule still applies.
- Effect sizes in the paper are small; the value for us is a design rule for how hierarchy levels exchange information, not an expected gain.
