# Usage: uv run python scripts/patch_pred_probe.py <masked-patches run> [...]: per-position probe on PREDICTED latents vs the position prior and visible neighbours
import sys, pathlib
sys.path.insert(0, "scripts"); sys.path.insert(0, "scripts/viz")
import numpy as np, jax, jax.numpy as jnp
from flax import nnx
import masked_patches as mp, demo_masked as dm
from third_brain.data.masks import hidden_mask
from third_brain.probes import fit_ridge
def auc(s,y):
    y=y.astype(bool); r=np.argsort(np.argsort(s)); n1=y.sum(); n0=len(y)-n1
    return (r[y].sum()-n1*(n1-1)/2)/(n1*n0)
for run in sys.argv[1:]:
    m, a = dm.load(pathlib.Path(run)); print(pathlib.Path(run).name[:58])
    pred = nnx.jit(lambda m,x,v: m.predictor(m.encoder(x.astype(jnp.float32)/255, v), v))
    def data(params, seed, n):
        s = mp.sample_states(jax.random.key(seed), params, n); x = mp.render_batch(s, params); w,_ = mp.labels(s, params, 8); return x, w
    xtr, wtr = data(mp.maze_params(a,0), 31, 768); xte, wte = data(mp.maze_params(a,1), 32, 256)
    rr, cc = np.divmod(np.arange(64), 8); dist = np.maximum(np.abs(rr[:,None]-rr[None]), np.abs(cc[:,None]-cc[None]))
    for ratio in (0.25, 0.5, 0.75):
        def run_(x, seed):
            vis = ~np.asarray(jax.vmap(lambda k: hidden_mask(k, 8, ratio, a.mask_scale))(jax.random.split(jax.random.key(seed), len(x))))
            mu = np.concatenate([np.asarray(pred(m, x[i:i+128], jnp.asarray(vis[i:i+128]))[0]) for i in range(0,len(x),128)])
            return mu, vis
        mutr, vtr = run_(xtr, 41); mute, vte = run_(xte, 42)
        # per-position ridge on predicted mu (hidden patches only), trained on training mazes
        score = np.zeros(wte.shape)
        for p in range(64):
            h = ~vtr[:,p]
            if h.sum() < 10 or wtr[h,p].all() or (~wtr[h,p]).all(): score[:,p] = wtr[h,p].mean() if h.any() else 0; continue
            score[:,p] = fit_ridge(mutr[h,p], wtr[h,p,None].astype(float), alpha=1e-2).predict(mute[:,p])[:,0]
        hid = ~vte
        # position-only baseline: per-position wall frequency (training mazes)
        prior = np.broadcast_to(wtr.mean(0), wte.shape)
        near = (dist[None] <= 1) & vte[:,None,:]; nb = (near*wte[:,None,:]).sum(-1)/np.maximum(near.sum(-1),1)
        print(f"  {ratio:.0%} hidden | AUC: predicted latents {auc(score[hid], wte[hid]):.3f}, position prior {auc(prior[hid]+1e-9*np.random.rand(hid.sum()), wte[hid]):.3f}, visible neighbours {auc(nb[hid]+1e-9*np.random.rand(hid.sum()), wte[hid]):.3f}"
              f" | acc {((score[hid]>0.5)==wte[hid]).mean():.3f} vs prior {((prior[hid]>0.5)==wte[hid]).mean():.3f}, majority {1-wte[hid].mean():.3f}")
