"""§16 check: the best any patch-level route map can do (no learning involved).

The prop head's metric lives on a graph of image blocks (8×8 px patches). Under the training objective
(≤ 1 per observed step, push pairs apart) with a sharp locator, its optimum is the hop count on the
quotient graph: blocks p → q are linked if ANY one-step move takes a free cell of p to a free cell of q.
If a wall cuts through a block, the block touches both sides and the quotient graph has a shortcut.
This computes that optimum exactly on held-out mazes and compares it with the true route length, for
block sizes 8 px (the patch grid), 4 px and 2 px.
"""
import dataclasses, sys
import jax, numpy as np
from scipy.stats import spearmanr
from third_brain.env import reset
from third_brain.env.stages import stage2
from third_brain.probes.distance import bfs_steps, step_lattice


def quotient_hops(free, offsets, can, node, n_nodes):
    G = free.shape[0]
    adj = np.zeros((n_nodes, n_nodes), bool)
    for o, (dx, dy) in enumerate(offsets):
        xs_, ys_ = np.nonzero(can[o])
        adj[node[xs_, ys_], node[xs_ + dx, ys_ + dy]] = True
    np.fill_diagonal(adj, False)
    hops = np.full((n_nodes, n_nodes), np.inf)
    for s in range(n_nodes):  # BFS from each node
        hops[s, s] = 0
        front, k = np.zeros(n_nodes, bool), 0
        front[s] = True
        while front.any():
            k += 1
            new = adj[front].any(0) & np.isinf(hops[s])
            hops[s, new] = k
            front = new
    return hops


def main(n_mazes=6, pairs=4000, sizes=(8, 4, 2), maze_layouts=512):
    params = stage2(layout="procedural", maze_layouts=maze_layouts, maze_seed=1)
    res = {s: ([], []) for s in sizes}  # true steps, quotient hops
    for m in range(n_mazes):
        st, _ = reset(jax.random.key(7000 + m), params)
        act = tuple(tuple(map(float, r)) for r in np.asarray(st.walls) if r[0] > -5)
        lp = dataclasses.replace(params, walls=act, maze_segments=(), maze_masks=())
        xs, free, off, can = step_lattice(lp)
        cells = np.argwhere(free)
        rng = np.random.default_rng(m)
        graphs = {}
        for s in sizes:
            nb = 64 // s
            blk = np.minimum((xs * 64 // s).astype(int), nb - 1)
            node = blk[:, None] * nb + blk[None, :]  # (G, G) block of each lattice cell
            graphs[s] = (quotient_hops(free, off, can, node, nb * nb), node)
        for a in cells[rng.integers(len(cells), size=pairs // 50)]:
            bfs = bfs_steps(free, off, can, tuple(a))
            b = cells[rng.integers(len(cells), size=50)]
            t = bfs[b[:, 0], b[:, 1]]
            for s in sizes:
                hops, node = graphs[s]
                res[s][0].append(t)
                res[s][1].append(hops[node[b[:, 0], b[:, 1]], node[a[0], a[1]]])
    edges = [0, 8, 16, 24, 32, 40, 48, 64]
    for s in sizes:
        t, q = np.concatenate(res[s][0]), np.concatenate(res[s][1])
        ok = np.isfinite(t) & np.isfinite(q)
        t, q = t[ok], q[ok]
        far, mid = t >= 32, (t >= 16) & (t < 32)
        bins = "  ".join(f"{lo}-{hi}: {q[(t >= lo) & (t < hi)].mean():.1f}" for lo, hi in zip(edges[:-1], edges[1:])
                         if ((t >= lo) & (t < hi)).sum())
        print(f"{s} px blocks ({(64 // s) ** 2} nodes): rho all {spearmanr(q, t)[0]:.3f}, 16-32 "
              f"{spearmanr(q[mid], t[mid])[0]:.3f}, 32+ {spearmanr(q[far], t[far])[0]:.3f} (n far {far.sum()})"
              f" | mean hops by true steps: {bins}")


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:]))
