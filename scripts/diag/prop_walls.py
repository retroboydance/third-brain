"""Prop head: are wall hops cheap, and does the locator leak across walls? (evaluation-only ground truth)
For held-out mazes: learned hop cost c(p→q) (maze-mean) for grid-neighbour patches that are OPEN (some one-step
move links them) vs BLOCKED (none does); locator mass on the agent's true patch, exp(entropy), and mass on
blocked neighbours of the true patch (cross-wall leak)."""
import dataclasses, json, pathlib, sys
sys.path.insert(0, "scripts")
import jax, jax.numpy as jnp, numpy as np, orbax.checkpoint as ocp
from flax import nnx
import grid_planning as gp
from third_brain.env import EnvState, render, reset
from third_brain.env.stages import stage2
from third_brain.models.propagation import DIRS
from third_brain.probes.distance import step_lattice

run, hdir = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
wm, wa = gp.load_wm(run)
params = stage2(layout="procedural", maze_layouts=wa.maze_layouts, maze_seed=1)
P, D = wm.encoder.n_patches, wm.encoder.latent_dim
hc = json.loads((hdir / "config.json").read_text())
head = gp.make_head("prop", P, D, hc["out_dim"], hc["head_width"], hc["head_depth"], 512, 0, hc.get("prop_feat", 16))
_, ab = nnx.split(head)
nnx.update(head, ocp.StandardCheckpointer().restore((hdir / "head").resolve(), ab))
emb = nnx.jit(lambda e, h, x: h(gp.FlatEncoder(e)(x.astype(jnp.float32) / 255.0)))
g = 8
res = {"open": [], "blocked": []}
loc = {k: [] for k in ("true_mass_xy", "true_mass_yx", "eff", "leak")}
for m in range(6):
    st, _ = reset(jax.random.key(7000 + m), params)
    act = tuple(tuple(map(float, r)) for r in np.asarray(st.walls) if r[0] > -5)
    lp = dataclasses.replace(params, walls=act, maze_segments=(), maze_masks=())
    xs, free, off, can = step_lattice(lp)
    cells = np.argwhere(free)
    blk = np.minimum((xs * 64 // 8).astype(int), 7)
    bx, by = blk[cells[:, 0]], blk[cells[:, 1]]
    pos = np.stack([xs[cells[:, 0]], xs[cells[:, 1]]], -1).astype(np.float32)
    frames = jax.vmap(lambda q: render(EnvState(agent_pos=q, agent_vel=jnp.zeros(2), goal_pos=jnp.zeros(2),
                                                t=jnp.array(0), walls=st.walls), params))(jnp.asarray(pos))
    E = jnp.concatenate([emb(wm.encoder, head, frames[i:i + 256]) for i in range(0, len(frames), 256)])
    pi = np.asarray(head.locate(E))  # (N, P)
    loc["true_mass_xy"].append(pi[np.arange(len(pi)), bx * 8 + by])
    loc["true_mass_yx"].append(pi[np.arange(len(pi)), (7 - by) * 8 + bx])  # image row 0 = top (y up)
    loc["eff"].append(np.exp(-(pi * np.log(pi + 1e-12)).sum(-1)))
    # open block adjacency, in both index orders; decide orientation below
    adj = {o: np.zeros((P, P), bool) for o in ("xy", "yx")}
    for o_i, (dx, dy) in enumerate(off):
        a, b = np.nonzero(can[o_i])
        for o, f in (("xy", lambda x, y: blk[x] * 8 + blk[y]), ("yx", lambda x, y: (7 - blk[y]) * 8 + blk[x])):
            adj[o][f(a, b), f(a + dx, b + dy)] = True
    loc.setdefault("adj", []).append(adj)
    C = np.asarray(head.step_costs(E)).mean(0)  # (4, g, g)
    loc.setdefault("C", []).append(C)
    loc.setdefault("pi", []).append(pi)
    loc.setdefault("cellblk", []).append((bx, by))
o = "xy" if np.concatenate(loc["true_mass_xy"]).mean() > np.concatenate(loc["true_mass_yx"]).mean() else "yx"
tm = np.concatenate(loc[f"true_mass_{o}"])
print(f"patch index order {o}: locator mass on the true patch: median {np.median(tm):.2f}, mean {tm.mean():.2f}; "
      f"effective patches exp(H): median {np.median(np.concatenate(loc['eff'])):.2f}")
leaks = []
for adj, C, pi, (bx, by) in zip(loc["adj"], loc["C"], loc["pi"], loc["cellblk"]):
    A = adj[o]
    for k, (dr, dc) in enumerate(DIRS):
        for r in range(g):
            for c in range(g):
                if 0 <= r + dr < g and 0 <= c + dc < g:
                    p, q = r * g + c, (r + dr) * g + c + dc
                    res["open" if A[p, q] else "blocked"].append(C[k, r, c])
    tp = (bx * 8 + by) if o == "xy" else ((7 - by) * 8 + bx)
    for i, p in enumerate(tp):
        r, c = divmod(p, g)
        nb = [(r + dr) * g + c + dc for dr, dc in DIRS if 0 <= r + dr < g and 0 <= c + dc < g]
        leaks.append(sum(pi[i, q] for q in nb if not A[p, q] and not A[q, p]))
for k in ("open", "blocked"):
    v = np.array(res[k])
    print(f"{k:8s} hops: n {len(v)}, cost median {np.median(v):.2f}, p90 {np.percentile(v, 90):.2f}, max {v.max():.2f}")
lk = np.array(leaks)
print(f"cross-wall leak (mass on blocked neighbour patches): median {np.median(lk):.3f}, p90 {np.percentile(lk, 90):.3f}, frac > 0.05: {(lk > 0.05).mean():.2f}")
