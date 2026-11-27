"""Which training edges break "d ≤ 1" for the prop head, and do they cross walls?
Training mazes, random-walk episodes as in train_head: real one-step edges, imagined one-step edges, and
"imagined ≈ real" edges (k-step imagination vs the real frame at k). Per type: d quantiles, fraction > 1,
and the fraction whose argmax-locator patches are wall-blocked grid neighbours (ground truth for evaluation)."""
import dataclasses, json, pathlib, sys
sys.path.insert(0, "scripts")
import jax, jax.numpy as jnp, numpy as np, orbax.checkpoint as ocp
from flax import nnx
import grid_planning as gp
from third_brain.data.rollout import rollout_batch
from third_brain.env.stages import stage2
from third_brain.probes.distance import step_lattice

run, hdir = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
n, T, K = int(sys.argv[3]), int(sys.argv[4]), 8
wm, wa = gp.load_wm(run)
params = stage2(layout="procedural", maze_layouts=wa.maze_layouts, maze_seed=0)
P, D = wm.encoder.n_patches, wm.encoder.latent_dim
hc = json.loads((hdir / "config.json").read_text())
head = gp.make_head("prop", P, D, hc["out_dim"], hc["head_width"], hc["head_depth"], 512, 0, hc.get("prop_feat", 16))
_, ab = nnx.split(head)
nnx.update(head, ocp.StandardCheckpointer().restore((hdir / "head").resolve(), ab))
obs, act, gt = rollout_batch(jax.random.key(31), params, gp.default_policy(params), T, n)
enc = nnx.jit(lambda e, x: gp.FlatEncoder(e)(x.astype(jnp.float32) / 255.0))
z = jnp.stack([enc(wm.encoder, obs[i]) for i in range(n)])  # (n, T+1, P·D)
ad = gp.GridAdapter(wm)
pred = nnx.jit(lambda m, zz, aa: m.predictor(zz, aa))
H = nnx.jit(lambda h, x: h(x))
starts = np.arange(0, T - K, K)
zi = [z[:, starts]]
for k in range(K):
    zi.append(pred(ad, zi[-1].reshape(-1, z.shape[-1]), act[:, starts + k].reshape(-1, 2)).reshape(zi[-1].shape))
zi = jnp.stack(zi, 2)  # (n, S, K+1, P·D)
zr = jnp.stack([z[:, starts + k] for k in range(K + 1)], 2)
e_r, e_i, e_rr = H(head, z), H(head, zi), H(head, zr)
types = {"real": [], "imag step": [], "imag≈real": []}
blocked = {k: [] for k in types}
for ep in range(n):
    m = head.metric(head.step_costs(e_r[ep]).mean(0))
    w = np.asarray(gt.walls[ep, 0])
    lp = dataclasses.replace(params, walls=tuple(tuple(map(float, r)) for r in w if r[0] > -5), maze_segments=(), maze_masks=())
    xs, free, off, can = step_lattice(lp)
    blk = np.minimum((xs * 64 // 8).astype(int), 7)
    A = np.zeros((P, P), bool)
    for o, (dx, dy) in enumerate(off):
        a, b = np.nonzero(can[o])
        A[(7 - blk[b]) * 8 + blk[a], (7 - blk[b + dy]) * 8 + blk[a + dx]] = True
    pairs = {"real": (e_r[ep, :-1], e_r[ep, 1:]),
             "imag step": (e_i[ep, :, :-1].reshape(-1, e_r.shape[-1]), e_i[ep, :, 1:].reshape(-1, e_r.shape[-1])),
             "imag≈real": (e_i[ep, :, 1:].reshape(-1, e_r.shape[-1]), e_rr[ep, :, 1:].reshape(-1, e_r.shape[-1]))}
    for k, (a, b) in pairs.items():
        for x, y in ((a, b), (b, a)):  # both directions, as in training
            types[k].append(np.asarray(head.distance_from_metric(m, x, y)))
            pa, pb = np.asarray(head.locate(x)).argmax(-1), np.asarray(head.locate(y)).argmax(-1)
            ra, ca, rb, cb = pa // 8, pa % 8, pb // 8, pb % 8
            nbr = (np.abs(ra - rb) + np.abs(ca - cb)) == 1
            blocked[k].append(nbr & ~A[pa, pb] & ~A[pb, pa])
print(f"{'edge type':10s} {'n':>6s} {'q50':>6s} {'q99':>6s} {'max':>6s} {'frac>1':>7s} {'frac>2':>7s} {'wall-crossing':>13s} {'share of d>2 that cross walls':>30s}")
for k in types:
    d, bl = np.concatenate(types[k]), np.concatenate(blocked[k])
    big = d > 2
    print(f"{k:10s} {len(d):6d} {np.median(d):6.2f} {np.quantile(d, .99):6.2f} {d.max():6.2f} {(d > 1).mean():7.3f} {big.mean():7.3f} "
          f"{bl.mean():13.4f} {(bl[big].mean() if big.any() else float('nan')):30.2f}")
