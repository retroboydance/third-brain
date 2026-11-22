"""§12 Irreversible events need an asymmetric distance (a quasimetric).

    uv run python scripts/checks/s12_quasimetric.py

A key-and-door grid: two rooms, the doorway is locked until the agent has picked up
the key (in the left room); picking it up is permanent. State = (cell, has_key).
Steps are directed: (cell, no key) → (key cell, key) is possible, never the reverse.

Checks:
  1. §11's theorem holds unchanged on a directed graph: the directed shortest-path
     count d_G satisfies d ≤ 1 on edges and the triangle inequality, and every learned
     feasible quasimetric stays below (1 + ε) d_G on reachable pairs.
  2. The asymmetric form d(x, y) = ‖φ(x) − φ(y)‖ + max_i relu(ψ_i(x) − ψ_i(y)) is a
     quasimetric for any φ, ψ, and with ψ_k = d_G(·, a_k) it reproduces any finite d_G
     exactly (directed Fréchet embedding).
  3. Learned (symmetric ℓ2 vs asymmetric) from transitions and random pairs, with a
     saturating objective so unreachable pairs don't run away: rank agreement with d_G,
     how far unreachable pairs are placed, and greedy descent on the task that needs the
     detour: start in the left room without the key, goal in the right room with it.
"""

from __future__ import annotations

import collections

import matplotlib

matplotlib.use("Agg")
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import optax  # noqa: E402

try:
    from _common import Result, main  # noqa: E402
except ImportError:
    from ._common import Result, main  # noqa: E402

TITLE = "§12 Keys and doors: shortest directed paths need a quasimetric"
MOVES = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if (dx, dy) != (0, 0)]


def key_door_graph(n: int):
    """States (x, y, k). Wall column at n // 2 except a 3-cell doorway, open only with the key (k = 1).
    Key at (2, n − 3) in the left room; entering it sets k = 1."""
    c = n // 2
    lo = n // 2 - 1
    wall = np.zeros((n, n), bool)
    wall[c, :] = True
    door = np.zeros((n, n), bool)
    door[c, lo:lo + 3] = True
    key = (2, n - 3)

    def free(x, y, k):
        return 0 <= x < n and 0 <= y < n and (not wall[x, y] or (door[x, y] and k == 1))

    states = [(x, y, k) for k in (0, 1) for x in range(n) for y in range(n) if free(x, y, k)]
    index = {s: i for i, s in enumerate(states)}
    succ = []
    for x, y, k in states:
        out = []
        for dx, dy in MOVES:
            u, v = x + dx, y + dy
            if free(u, v, k) and free(u, y, k) and free(x, v, k):
                k2 = 1 if (u, v) == key else k
                out.append(index[(u, v, k2)])
        succ.append(out)
    return states, succ, key, c


def one_way_graph(n: int):
    """States (x, y, 0). Wall column at n // 2 with a two-way doorway near the bottom (cells 1–3) and a
    one-way gate near the top (cells n−4..n−2) that can only be crossed left → right (a ledge)."""
    c = n // 2
    wall = np.zeros((n, n), bool)
    wall[c, :] = True
    wall[c, 1:4] = False  # two-way doorway
    gate = np.zeros((n, n), bool)
    gate[c, n - 4:n - 1] = True

    def free(x, y):
        return 0 <= x < n and 0 <= y < n and (not wall[x, y] or gate[x, y])

    states = [(x, y, 0) for x in range(n) for y in range(n) if free(x, y)]
    index = {st: i for i, st in enumerate(states)}
    succ = []
    for x, y, _ in states:
        out = []
        for dx, dy in MOVES:
            u, v = x + dx, y + dy
            if not (free(u, v) and free(u, y) and free(x, v)):
                continue
            if (gate[u, v] or gate[x, y]) and dx < 0:  # the gate only lets you through rightwards
                continue
            out.append(index[(u, v, 0)])
        succ.append(out)
    return states, succ, c


def bfs_all(succ) -> np.ndarray:
    N = len(succ)
    dist = np.full((N, N), np.inf)
    for s in range(N):
        dist[s, s] = 0
        q = collections.deque([s])
        while q:
            u = q.popleft()
            for v in succ[u]:
                if dist[s, v] == np.inf:
                    dist[s, v] = dist[s, u] + 1
                    q.append(v)
    return dist


def quasi(phi, psi, a, b):
    """d(a, b) = ‖φa − φb‖₂ + max_i relu(ψa_i − ψb_i); ψ = None gives the symmetric ℓ2 part only."""
    sym = jnp.sqrt(jnp.sum((phi[a] - phi[b]) ** 2, -1) + 1e-12)
    if psi is None:
        return sym
    return sym + jnp.max(jax.nn.relu(psi[a] - psi[b]), -1)


def learn(succ, asym: bool, dim: int, steps: int, cap: float, seed: int):
    N = len(succ)
    edges = np.array([(u, v) for u, out in enumerate(succ) for v in out])
    k1, k2 = jax.random.split(jax.random.key(seed))
    params = {"phi": 0.1 * jax.random.normal(k1, (N, dim))}
    if asym:
        params["psi"] = 0.1 * jax.random.normal(k2, (N, dim))

    def loss(p, mu, pairs):
        psi = p.get("psi")
        d = quasi(p["phi"], psi, pairs[:, 0], pairs[:, 1])
        viol = jax.nn.relu(quasi(p["phi"], psi, edges[:, 0], edges[:, 1]) - 1.0)
        pen = jnp.mean(viol**2)
        return -jnp.mean(cap * jnp.tanh(d / cap)) + mu * pen, pen  # saturating: unreachable pairs plateau

    opt = optax.adam(optax.cosine_decay_schedule(3e-2, steps, alpha=0.01))
    state = opt.init(params)

    @jax.jit
    def step(p, state, mu, key):
        pairs = jax.random.randint(key, (2048, 2), 0, N)
        (_, pen), g = jax.value_and_grad(loss, has_aux=True)(p, mu, pairs)
        upd, state = opt.update(g, state)
        return optax.apply_updates(p, upd), state, jnp.maximum(mu + 2000.0 * (pen - 1e-4), 0.0)

    mu = jnp.array(10.0)
    key = jax.random.key(seed + 1)
    for i in range(steps):
        params, state, mu = step(params, state, mu, jax.random.fold_in(key, i))
    idx = jnp.arange(N)
    D = jax.vmap(lambda a: quasi(params["phi"], params.get("psi"), jnp.full(N, a), idx))(idx)
    return np.asarray(D)  # (N, N), D[a, b] = d(a → b)


def greedy(D_to_goal: np.ndarray, succ, start: int, goal: int, max_steps: int) -> bool:
    u = start
    for _ in range(max_steps):
        if u == goal:
            return True
        best = min(succ[u], key=lambda v: D_to_goal[v])
        if D_to_goal[best] >= D_to_goal[u]:
            return False
        u = best
    return u == goal


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def run(small: bool = False, seed: int = 0):
    n = 11 if small else 15
    steps = 2000 if small else 5000
    states, succ, key, c = key_door_graph(n)
    N = len(states)
    dG = bfs_all(succ)
    finite = np.isfinite(dG)
    cap = 4.0 * float(dG[finite].max())
    rng = np.random.default_rng(seed)
    S = np.array(states)

    # 1. theorem conditions on the directed graph
    edge_d = np.array([dG[u, v] for u, out in enumerate(succ) for v in out])
    tri = rng.integers(0, N, (20000, 3))
    a, b, cc = tri.T
    ok = finite[a, b] & finite[b, cc]
    tri_viol = np.maximum(dG[a, cc][ok] - dG[a, b][ok] - dG[b, cc][ok], 0).max()
    asym_pairs = float((finite & ~finite.T).sum() / finite.size)  # reachable one way only

    # 2. directed Fréchet embedding is exact (on reachable pairs; ψ_k = d_G(·, a_k), anchors = all states)
    big = 10 * float(dG[finite].max())
    dc = np.where(finite, dG, big)
    fre = np.zeros((N, N))  # max_k relu(d(x, a_k) − d(y, a_k)), one anchor at a time (memory)
    for k in range(N):
        fre = np.maximum(fre, np.maximum(dc[:, k][:, None] - dc[:, k][None, :], 0))
    fre_err = float(np.abs(fre[finite] - dG[finite]).max())

    # 3. learned symmetric vs asymmetric
    learned = {"symmetric ℓ2": learn(succ, False, 32, steps, cap, seed),
               "asymmetric (ℓ2 + max-relu)": learn(succ, True, 32, steps, cap, seed)}
    left0 = [i for i, (x, y, k) in enumerate(states) if x < c - 1 and k == 0]
    right1 = [i for i, (x, y, k) in enumerate(states) if x > c + 1 and k == 1]
    starts = rng.choice(left0, 40, replace=False)
    goals = rng.choice(right1, 10, replace=False)
    rows = {}
    for name, D in [("shortest directed path", np.where(finite, dG, cap))] + list(learned.items()):
        succ_rate = np.mean([greedy(D[:, g], succ, s, g, 6 * n) for g in goals for s in starts])
        rho = spearman(D[finite & (dG > 0)], dG[finite & (dG > 0)])
        unreach = ~finite
        far = float((D[unreach] > float(dG[finite].max())).mean()) if unreach.any() else np.nan
        slack = max(D[u, v] for u, out in enumerate(succ) for v in out) - 1
        excess = float(np.max(D[finite] - max(1 + slack, 1.0) * dG[finite]))
        rows[name] = {"success": float(succ_rate), "rho": rho, "far": far, "slack": float(slack), "excess": excess}

    # 4. one-way gate: here a symmetric distance must be wrong for the reverse direction
    gstates, gsucc, gc = one_way_graph(n)
    gG = bfs_all(gsucc)
    gfin = np.isfinite(gG)
    glearned = {"symmetric ℓ2": learn(gsucc, False, 32, steps, 4.0 * float(gG[gfin].max()), seed),
                "asymmetric (ℓ2 + max-relu)": learn(gsucc, True, 32, steps, 4.0 * float(gG[gfin].max()), seed)}
    GS = np.array(gstates)
    right_top = [i for i, (x, y, _) in enumerate(gstates) if x > gc + 1 and y > n - 6]
    left_top = [i for i, (x, y, _) in enumerate(gstates) if x < gc - 1 and y > n - 6]
    gstarts = rng.choice(right_top, min(30, len(right_top)), replace=False)
    ggoals = rng.choice(left_top, min(8, len(left_top)), replace=False)
    gate_rows = {}
    for name, D in [("shortest directed path", gG)] + list(glearned.items()):
        gate_rows[name] = {
            "success": float(np.mean([greedy(D[:, g], gsucc, s0, g, 8 * n) for g in ggoals for s0 in gstarts])),
            "rho": spearman(D[gfin & (gG > 0)], gG[gfin & (gG > 0)])}

    sym, asy = rows["symmetric ℓ2"], rows["asymmetric (ℓ2 + max-relu)"]
    gsym, gasy = gate_rows["symmetric ℓ2"], gate_rows["asymmetric (ℓ2 + max-relu)"]
    results = [
        Result("d_G on every directed edge (= 1)", float(edge_d.max()), 1.0, 0.0, absolute=True),
        Result("d_G triangle-inequality violation", float(tri_viol), 0.0, 0.0, absolute=True),
        Result("key/door: share of pairs reachable one way only (info)", asym_pairs, 0.0, 1.0, absolute=True,
               assert_it=False),
        Result("directed Fréchet embedding: max error", fre_err, 0.0, 1e-9, absolute=True),
        Result("key/door, greedy on d_G", rows["shortest directed path"]["success"], 1.0, 0.0, absolute=True),
        Result("key/door, asymmetric: max (d − (1 + ε) d_G), theorem ≤ 0", asy["excess"], 0.0, 1e-4, absolute=True),
        Result("key/door, asymmetric: edge slack ε", asy["slack"], 0.0, 0.25, absolute=True),
        Result("key/door, asymmetric: Spearman ρ, reachable pairs", asy["rho"], 1.0, 0.1, absolute=True),
        Result("key/door, asymmetric: unreachable pairs beyond the diameter", asy["far"], 1.0, 0.1, absolute=True),
        Result("key/door, asymmetric: greedy, no key → other room", asy["success"], 1.0, 0.1, absolute=True),
        Result("key/door, symmetric: Spearman ρ (info)", sym["rho"], 1.0, 1.0, absolute=True, assert_it=False),
        Result("key/door, symmetric: unreachable beyond diameter (info)", sym["far"], 1.0, 1.0, absolute=True,
               assert_it=False),
        Result("key/door, symmetric: greedy (info)", sym["success"], 0.0, 1.0, absolute=True, assert_it=False),
        Result("one-way gate, greedy on d_G (right → left)", gate_rows["shortest directed path"]["success"], 1.0, 0.0,
               absolute=True),
        Result("one-way gate, asymmetric: greedy right → left", gasy["success"], 1.0, 0.15, absolute=True),
        Result("one-way gate, symmetric: greedy right → left (info)", gsym["success"], 0.0, 1.0, absolute=True,
               assert_it=False),
        Result("one-way gate, asymmetric: Spearman ρ (info)", gasy["rho"], 1.0, 1.0, absolute=True, assert_it=False),
        Result("one-way gate, symmetric: Spearman ρ (info)", gsym["rho"], 1.0, 1.0, absolute=True, assert_it=False),
    ]
    data = {"states": S, "n": n, "c": c, "key": key, "dG": dG, "learned": learned, "goal": int(goals[0]), "rows": rows,
            "gate": {"states": GS, "dG": gG, "learned": glearned, "goal": int(ggoals[0]), "rows": gate_rows}}
    return results, data


def plot(data, path):
    S, n, g = data["states"], data["n"], data["goal"]
    maps = {"true steps": np.where(np.isfinite(data["dG"]), data["dG"], np.nan)[:, g], **{k: v[:, g] for k, v in data["learned"].items()}}
    fig, axes = plt.subplots(3, len(maps) + 1, figsize=(3.6 * (len(maps) + 1), 9.8))
    for j, (name, cost) in enumerate(maps.items()):
        for k in (0, 1):
            ax = axes[k, j]
            img = np.full((n, n), np.nan)
            sel = S[:, 2] == k
            img[S[sel, 0], S[sel, 1]] = cost[sel]
            ax.imshow(img.T, origin="lower", cmap="viridis")
            ax.plot(*S[g, :2], "r*", ms=12)
            ax.plot(*data["key"], "ws", ms=7, mec="k")
            ax.set_xticks([]), ax.set_yticks([])
            ax.set_title(f"{name}\n{'without' if k == 0 else 'with'} the key", fontsize=8)
    rows = data["rows"]
    ax = axes[0, -1]
    names = list(rows)
    ax.barh(names, [rows[k]["success"] for k in names], color="#1f5fa8")
    ax.set_xlim(0, 1.02)
    ax.invert_yaxis()
    ax.set_title("greedy: left room, no key → right room", fontsize=8)
    ax.tick_params(labelsize=7)
    axes[1, -1].axis("off")
    G = data["gate"]
    gmaps = {"true steps": G["dG"][:, G["goal"]], **{k: v[:, G["goal"]] for k, v in G["learned"].items()}}
    for j, (name, cost) in enumerate(gmaps.items()):
        ax = axes[2, j]
        img = np.full((n, n), np.nan)
        img[G["states"][:, 0], G["states"][:, 1]] = cost
        ax.imshow(img.T, origin="lower", cmap="viridis")
        ax.plot(*G["states"][G["goal"], :2], "r*", ms=12)
        ax.set_xticks([]), ax.set_yticks([])
        ax.set_title(f"{name}\none-way gate (top: left → right only)", fontsize=8)
    ax = axes[2, -1]
    names = list(G["rows"])
    ax.barh(names, [G["rows"][k]["success"] for k in names], color="#c8102e")
    ax.set_xlim(0, 1.02)
    ax.invert_yaxis()
    ax.set_title("greedy: right room → left room", fontsize=8)
    ax.tick_params(labelsize=7)
    fig.suptitle(TITLE + " (cost to ★; white square = key)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


if __name__ == "__main__":
    import sys

    main(sys.modules[__name__])
