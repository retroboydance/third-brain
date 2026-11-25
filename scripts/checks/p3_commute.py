"""Do P3's learned rotation generators commute? (the "angle lift" test)

    $HOME/.venv-vm/bin/python scripts/checks/p3_commute.py experiments/2026-11-21-m4-variants-2/*invariant*
    ... --no-eval           # static metrics only (fast)

P3 (whole-frame) rotates the belief by R(a) = Cayley(a₁K₁ + a₂K₂), K_i skew. If K₁K₂ = K₂K₁,
both live in one set of 2-D planes, R(a) is a rotation by angles θ_j(a) = a₁ω₁ⱼ + a₂ω₂ⱼ per
plane, and an H-step rotation is a rotation by the summed angles: O(D) per step, closed form
over a plan. This script measures, per trained run:

  comm_rel     ‖[K₁, K₂]‖_F / (‖K₁‖_F ‖K₂‖_F)  (0 = commute)
  comm_null    same for random skew matrices with the same norms (what "not commuting" looks like)
  comm_init    same for the model's own initialisation (rot_scale 0.1 Gaussian): where training began
  proj_resid   ‖K_i − P(K_i)‖_F / ‖K_i‖_F, P = projection onto the commuting (shared-plane) family
               found from the real Schur basis of a generic combination K₁ + cK₂ (an upper bound
               on the distance to the nearest commuting pair)
  opt_resid    same, with the shared basis optimised by gradient descent (opt_resid_null: on random
               skew pairs); err_commuting_opt is the open-loop error with that projection
  order_rel    over real 16-step action windows: ‖Π R(a_t) − Π_reversed‖₂ / ‖Π R(a_t) − I‖₂
               (how much the order of actions changes the net rotation, relative to its size)
  rot_angle    largest rotation angle of R over the eval actions (radians): is the rotation used?

and, unless --no-eval, the open-loop error at k = 1..64 (drift_mse ÷ copy, as in m4_variants) for
the trained K, the commuting projection P(K), and K = 0 (no rotation: is the rotation used at all?).
Writes experiments/YYYY-MM-DD-p3-commute/ with summary.jsonl and README.md.
"""

from __future__ import annotations

import datetime
import json
import pathlib
import sys

import jax
import jax.numpy as jnp
import numpy as np
import scipy.linalg

from third_brain import train
from third_brain.data import default_policy, load_or_make_eval_set
from third_brain.probes.evaluate import DRIFT_AT, encode_all, filter_all, imagination_drift

cayley_np = lambda A: np.linalg.solve(np.eye(A.shape[-1]) - A, np.eye(A.shape[-1]) + A)  # noqa: E731


def rel_comm(A, B):
    return float(np.linalg.norm(A @ B - B @ A) / (np.linalg.norm(A) * np.linalg.norm(B)))


def rand_skew(rng, D, norm):
    S = rng.normal(size=(D, D))
    K = S - S.T
    return K * norm / np.linalg.norm(K)


def commuting_projection(K1, K2, cs=(0.37, 0.71, 1.31, -0.58, 2.2)):
    """Project both generators onto block-diagonal 2×2 skew blocks in one orthogonal basis Q.
    Block-diagonal matrices whose blocks are multiples of J = [[0, −1], [1, 0]] commute."""
    D = K1.shape[0]
    best = None
    for c in cs:
        _, Q = scipy.linalg.schur(K1 + c * K2, output="real")
        Qs = Q
        out = []
        for K in (K1, K2):
            T = Q.T @ K @ Q
            B = np.zeros_like(T)
            for j in range(0, D - 1, 2):
                w = 0.5 * (T[j + 1, j] - T[j, j + 1])
                B[j + 1, j], B[j, j + 1] = w, -w
            out.append(Q @ B @ Q.T)
        r = [float(np.linalg.norm(K - P) / np.linalg.norm(K)) for K, P in zip((K1, K2), out)]
        if best is None or sum(r) < sum(best[1]):
            best = (out, r, c, Qs)
    return best


def optimise_projection(K1, K2, Q0, steps=1500, lr=0.02):
    """Best commuting pair in a learned shared basis: min_Q Σ_i ‖K_i − Q B_i(Q) Qᵀ‖², where B_i(Q)
    keeps only the 2×2 skew blocks of QᵀK_iQ (the optimal blocks for that Q). Q = Q0 · expm(X − Xᵀ)."""
    import optax
    D = K1.shape[0]
    Ks = jnp.asarray(np.stack([K1, K2]), jnp.float32)
    Q0 = jnp.asarray(Q0, jnp.float32)
    idx = jnp.arange(0, D, 2)

    def proj(X):
        Q = Q0 @ jax.scipy.linalg.expm(X - X.T)
        T = jnp.einsum("ji,ajk,kl->ail", Q, Ks, Q)  # QᵀKQ
        w = 0.5 * (T[:, idx + 1, idx] - T[:, idx, idx + 1])  # (2, D/2)
        B = jnp.zeros_like(T).at[:, idx + 1, idx].set(w).at[:, idx, idx + 1].set(-w)
        return jnp.einsum("ij,ajk,lk->ail", Q, B, Q)

    loss = lambda X: jnp.sum((Ks - proj(X)) ** 2 / jnp.sum(Ks ** 2, axis=(1, 2), keepdims=True))  # noqa: E731
    opt = optax.adam(lr)
    X = jnp.zeros((D, D))
    st = opt.init(X)

    @jax.jit
    def step(X, st):
        l, g = jax.value_and_grad(loss)(X)
        u, st = opt.update(g, st)
        return X + u, st, l

    for _ in range(steps):
        X, st, _ = step(X, st)
    P = np.asarray(proj(X), np.float64)
    r = [float(np.linalg.norm(K - Pk) / np.linalg.norm(K)) for K, Pk in zip((K1, K2), P)]
    return P, r


def order_effect(K1, K2, actions, L=16, n=200, seed=0):
    rng = np.random.default_rng(seed)
    E, T, _ = actions.shape
    rel, ang = [], []
    for _ in range(n):
        e, t = rng.integers(E), rng.integers(T - L + 1)
        a = actions[e, t : t + L]
        Rs = [cayley_np(x[0] * K1 + x[1] * K2) for x in a]
        P, Pr = np.eye(len(K1)), np.eye(len(K1))
        for R in Rs:
            P = R @ P
        for R in Rs[::-1]:
            Pr = R @ Pr
        size = np.linalg.norm(P - np.eye(len(K1)), 2)
        rel.append(np.linalg.norm(P - Pr, 2) / max(size, 1e-12))
        ev = np.angle(np.linalg.eigvals(Rs[0]))
        ang.append(np.abs(ev).max())
    return float(np.median(rel)), float(np.max(ang))


def drift_with(model, K_skew, obs, actions, key):
    dyn = model.dynamics
    saved = dyn.K.value
    dyn.K.value = jnp.asarray(K_skew / 2, saved.dtype)  # skew(S) = S − Sᵀ, so S = K/2 gives K
    try:
        z = encode_all(model.encoder, obs)
        s = filter_all(dyn, z, actions)
        d = imagination_drift(z, actions, key, None, dyn, s)
    finally:
        dyn.K.value = saved
    return (np.array(d["drift_mse"]) / np.array(d["drift_copy"])).tolist()


def main(argv):
    do_eval = "--no-eval" not in argv
    runs = [pathlib.Path(a) for a in argv if not a.startswith("--")]
    out = pathlib.Path("experiments") / f"{datetime.date.today():%Y-%m-%d}-p3-commute"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    eval_cache, null_opt = {}, {}
    for run in runs:
        cfg = train.load_config(run)
        if not cfg.model.dynamics.startswith("invariant"):
            continue
        model = train.load_checkpoint(cfg, run / "checkpoint")
        K = np.asarray(model.dynamics.K.value, np.float64)
        K1, K2 = K[0] - K[0].T, K[1] - K[1].T
        D = K1.shape[0]
        null = np.mean([rel_comm(rand_skew(rng, D, np.linalg.norm(K1)), rand_skew(rng, D, np.linalg.norm(K2)))
                        for _ in range(20)])
        S0 = 0.1 * rng.normal(size=(2, D, D)) / np.sqrt(D)
        init = rel_comm(S0[0] - S0[0].T, S0[1] - S0[1].T)
        (P1, P2), resid, c, Q0 = commuting_projection(K1, K2)
        (O1, O2), resid_opt = optimise_projection(K1, K2, Q0)
        if D not in null_opt:  # same optimisation on a random skew pair: the "no structure" level
            R1, R2 = rand_skew(rng, D, 1.0), rand_skew(rng, D, 1.0)
            null_opt[D] = optimise_projection(R1, R2, commuting_projection(R1, R2)[3])[1]
        envp = train.env_params(cfg)
        ek = (cfg.data.stage, getattr(cfg.data, "layout", ""), cfg.data.eval_seed, cfg.data.eval_episodes)
        if ek not in eval_cache:
            policy = default_policy(envp)
            obs, actions, _ = load_or_make_eval_set(envp, policy, cfg.data.eval_seed, cfg.data.eval_episodes)
            eval_cache[ek] = (obs, np.asarray(actions))
        obs, actions = eval_cache[ek]
        order, ang = order_effect(K1, K2, actions)
        row = {"run": str(run), "stage": cfg.data.stage, "layout": getattr(cfg.data, "layout", None),
               "reflect": cfg.data.reflect_prob, "input": cfg.model.p3_input, "dynamics": cfg.model.dynamics,
               "normK": [float(np.linalg.norm(K1)), float(np.linalg.norm(K2))],
               "comm_rel": rel_comm(K1, K2), "comm_null": float(null), "comm_init": init,
               "proj_resid": resid, "proj_c": c, "opt_resid": resid_opt, "opt_resid_null": null_opt[D], "order_rel": order, "rot_angle": ang}
        if do_eval:
            key = jax.random.key(0)
            row["drift_k"] = list(DRIFT_AT)
            Kt = np.stack([K1, K2])
            row["err_trained"] = drift_with(model, Kt, obs, actions, key)
            row["err_commuting"] = drift_with(model, np.stack([P1, P2]), obs, actions, key)
            row["err_commuting_opt"] = drift_with(model, np.stack([O1, O2]), obs, actions, key)
            row["err_norot"] = drift_with(model, np.zeros_like(Kt), obs, actions, key)
        print(json.dumps({k: (np.round(v, 3).tolist() if isinstance(v, (list, float)) else v) for k, v in row.items()}))
        with (out / "summary.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
