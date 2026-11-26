"""Why does the prop head's d fall beyond ~32 true steps? Whole-maze lattice (held-out mazes, real frames):
d by BFS bin with (i) the goal frame's metric (as planning uses it) and (ii) the maze-mean metric (as
training uses it), plus the straight-line distance per bin (does d track the straight line far out?)."""
import json, pathlib, sys
sys.path.insert(0, "scripts")
import jax, jax.numpy as jnp, numpy as np, orbax.checkpoint as ocp
from flax import nnx
from scipy.stats import spearmanr
import grid_planning as gp
from third_brain.env import EnvState, render, reset
from third_brain.probes.distance import bfs_steps, step_lattice
import dataclasses
from third_brain.env.stages import stage2

run, hdir = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
n_mazes, goals = int(sys.argv[3]), int(sys.argv[4])
wm, wa = gp.load_wm(run)
params = stage2(layout="procedural", maze_layouts=wa.maze_layouts, maze_seed=int(sys.argv[5]) if len(sys.argv) > 5 else 1)
P, D = wm.encoder.n_patches, wm.encoder.latent_dim
hc = json.loads((hdir / "config.json").read_text())
head = gp.make_head("prop", P, D, hc["out_dim"], hc["head_width"], hc["head_depth"], 512, 0, hc.get("prop_feat", 16))
_, abstract = nnx.split(head)
nnx.update(head, ocp.StandardCheckpointer().restore((hdir / "head").resolve(), abstract))
emb = nnx.jit(lambda e, h, x: h(gp.FlatEncoder(e)(x.astype(jnp.float32) / 255.0)))
costs = nnx.jit(lambda h, e: h.step_costs(e))
metric = nnx.jit(lambda h, c: h.metric(c))
dfm = nnx.jit(lambda h, m, a, b: h.distance_from_metric(m, a, b))
rows = []
for m in range(n_mazes):
    st, _ = reset(jax.random.key(7000 + m), params)
    act = tuple(tuple(map(float, r)) for r in np.asarray(st.walls) if r[0] > -5)
    lp = dataclasses.replace(params, walls=act, maze_segments=(), maze_masks=())
    xs, free, off, can = step_lattice(lp)
    cells = np.argwhere(free)
    pos = np.stack([xs[cells[:, 0]], xs[cells[:, 1]]], -1).astype(np.float32)
    frames = jax.vmap(lambda q: render(EnvState(agent_pos=q, agent_vel=jnp.zeros(2), goal_pos=jnp.zeros(2),
                                                t=jnp.array(0), walls=st.walls), params))(jnp.asarray(pos))
    E = jnp.concatenate([emb(wm.encoder, head, frames[i:i + 256]) for i in range(0, len(frames), 256)])
    C = costs(head, E)  # (N, 4, g, g)
    M_mean = metric(head, C.mean(0))
    step = float(xs[1] - xs[0])
    rng = np.random.default_rng(m)
    for _ in range(goals):
        gi = int(rng.integers(len(cells)))
        bfs = bfs_steps(free, off, can, tuple(cells[gi]))[tuple(cells.T)]
        d_goal = np.asarray(head.distance(E, E[gi]))
        d_mean = np.asarray(dfm(head, M_mean, E, E[gi]))
        eu = np.linalg.norm(pos - pos[gi], axis=-1) / step
        ok = np.isfinite(bfs)
        rows.append(np.stack([bfs[ok], d_goal[ok], d_mean[ok], eu[ok]], 1))
r = np.concatenate(rows)
edges = [0, 4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 64, 999]
print("bin      n     d(goal M)  d(mean M)  straight-line steps")
for lo, hi in zip(edges[:-1], edges[1:]):
    s = (r[:, 0] >= lo) & (r[:, 0] < hi)
    if s.sum():
        print(f"{lo:>3}-{hi:<4} {s.sum():5d}  {r[s,1].mean():8.1f}  {r[s,2].mean():8.1f}  {r[s,3].mean():8.1f}")
far = r[:, 0] >= 32
print(f"rho(d, bfs): goal M {spearmanr(r[:,1], r[:,0])[0]:.3f}, mean M {spearmanr(r[:,2], r[:,0])[0]:.3f}")
print(f"far (>=32): rho(d_goal, bfs) {spearmanr(r[far,1], r[far,0])[0]:.3f}, rho(d_goal, straight) {spearmanr(r[far,1], r[far,3])[0]:.3f}, rho(bfs, straight) {spearmanr(r[far,0], r[far,3])[0]:.3f}")
