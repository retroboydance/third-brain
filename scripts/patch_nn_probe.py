# Usage: uv run python scripts/patch_nn_probe.py <masked-patches run> [...]: 1-NN wall readout from true latents (kept?) and from predicted latents
import sys, json, pathlib, dataclasses
sys.path.insert(0, "scripts"); sys.path.insert(0, "scripts/viz")
import numpy as np, jax, jax.numpy as jnp
from flax import nnx
import masked_patches as mp, demo_masked as dm
for run in sys.argv[1:]:
    m, a = dm.load(pathlib.Path(run))
    p_tr, p_te = mp.maze_params(a,0), mp.maze_params(a,1)
    sb = mp.sample_states(jax.random.key(21), p_tr, 768); xb = mp.render_batch(sb,p_tr); wb,_ = mp.labels(sb,p_tr,8)
    st = mp.sample_states(jax.random.key(22), p_te, 256); xt = mp.render_batch(st,p_te); wt,agt = mp.labels(st,p_te,8)
    enc = nnx.jit(lambda m,x: m.encoder(x.astype(jnp.float32)/255))
    Z = lambda x: np.concatenate([np.asarray(enc(m,x[i:i+128])) for i in range(0,len(x),128)])
    zb, zt = Z(xb), Z(xt); zbT = zb.transpose(1,0,2)
    d = (zbT**2).sum(-1)[None] - 2*np.einsum("npd,pbd->npb", zt, zbT); nn = d.argmin(-1)
    wl = wb[nn, np.arange(64)[None]]
    # distinct atoms per position (rounded)
    print(pathlib.Path(run).name[:60], "| 1-NN wall from TRUE latents:", round(float((wl==wt).mean()),3), "majority", round(float(1-wt.mean()),3),
          "| on wall patches only:", round(float((wl==wt)[wt].mean()),3))
    from third_brain.data.masks import hidden_mask
    def auc(s,y):
        y=y.astype(bool); r=np.argsort(np.argsort(s)); n1=y.sum(); n0=len(y)-n1
        return (r[y].sum()-n1*(n1-1)/2)/(n1*n0)
    pred = nnx.jit(lambda m,x,v: m.predictor(m.encoder(x.astype(jnp.float32)/255, v), v))
    fields = jax.random.split(jax.random.key(23), 256)
    rr, cc = np.divmod(np.arange(64), 8); dist = np.maximum(np.abs(rr[:,None]-rr[None]), np.abs(cc[:,None]-cc[None]))
    for ratio in (0.25, 0.5, 0.75):
        vis = ~np.asarray(jax.vmap(lambda k: hidden_mask(k, 8, ratio, a.mask_scale))(fields)); hid = ~vis
        out = [pred(m, xt[i:i+128], jnp.asarray(vis[i:i+128])) for i in range(0,256,128)]
        mu = np.concatenate([np.asarray(o[0]) for o in out]); lv = np.concatenate([np.asarray(o[1]) for o in out])
        # score: log-likelihood ratio of nearest wall atom vs nearest empty atom under N(mu, sigma^2)
        iv = np.exp(-lv)  # (N,P,D)
        dW = np.full(mu.shape[:2], np.inf); dE = np.full(mu.shape[:2], np.inf)
        for p in range(64):
            atoms = zb[:,p]; lab = wb[:,p]
            dd = (((mu[:,p,None,:]-atoms[None])**2)*iv[:,p,None,:]).sum(-1)  # (N, Nb)
            if lab.any(): dW[:,p] = dd[:,lab].min(1)
            if (~lab).any(): dE[:,p] = dd[:,~lab].min(1)
        score = np.where(np.isfinite(dE-dW), dE-dW, 0.0)
        # baseline score: share of visible patches within 1 step that have walls
        near = (dist[None] <= 1) & vis[:,None,:]
        base = (near * wt[:,None,:]).sum(-1) / np.maximum(near.sum(-1), 1)
        print(f"   {ratio:.0%} hidden: AUC from predicted latents {auc(score[hid], wt[hid]):.3f} | AUC from visible neighbours' walls {auc(base[hid] + 1e-6*np.random.rand(hid.sum()), wt[hid]):.3f} | best-threshold acc {max(((score[hid]>t)==wt[hid]).mean() for t in np.quantile(score[hid], np.linspace(0.01,0.99,99))):.3f}")
