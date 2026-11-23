# Usage: uv run python scripts/patch_recon_probe.py <masked-patches run> <output dir>
"""What do the patch latents hold? Per-position ridge probes from z_p to (1) patch p's own pixels,
(2) wall labels of patches at each offset, (3) the layout's 40 wall bits; trained vs random init."""
import sys, json, pathlib
sys.path.insert(0, "scripts")
import numpy as np, jax, jax.numpy as jnp
from flax import nnx
import orbax.checkpoint as ocp
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import masked_patches as mp
from third_brain.models.patch import patchify
from third_brain.probes import fit_ridge
run = pathlib.Path(sys.argv[1]); out = pathlib.Path(sys.argv[2])
cfg = json.loads((run/"config.json").read_text())
import dataclasses; _d = {f.name: f.default for f in dataclasses.fields(mp.Args)}; a = mp.Args(**{k: cfg.get(k, _d[k]) for k in (*mp.MODEL_KEYS, "mask_scale", "maze_layouts")})
trained = mp.make_model(a); gd, ab = nnx.split(trained)
nnx.update(trained, ocp.StandardCheckpointer().restore((run/"checkpoint").resolve(), ab))
rand = mp.make_model(a)
p_tr, p_te = mp.maze_params(a,0), mp.maze_params(a,1)
s_tr = mp.sample_states(jax.random.key(5), p_tr, 512); s_te = mp.sample_states(jax.random.key(6), p_te, 192)
x_tr, x_te = mp.render_batch(s_tr,p_tr), mp.render_batch(s_te,p_te)
w_tr,_ = mp.labels(s_tr,p_tr,8); w_te,_ = mp.labels(s_te,p_te,8)
b_tr = np.asarray(s_tr.walls[:,:,0] > -5).astype(float); b_te = np.asarray(s_te.walls[:,:,0] > -5).astype(float)
px_tr = np.asarray(patchify(jnp.asarray(x_tr,jnp.float32)/255, 8)); px_te = np.asarray(patchify(jnp.asarray(x_te,jnp.float32)/255, 8))
enc = nnx.jit(lambda m,x: m.encoder(x.astype(jnp.float32)/255))
def Z(m, x): return np.concatenate([np.asarray(enc(m,x[i:i+64])) for i in range(0,len(x),64)])
def auc(s,y):
    y=y.astype(bool); r=np.argsort(np.argsort(s)); n1=y.sum(); n0=len(y)-n1
    return (r[y].sum()-n1*(n1-1)/2)/(n1*n0) if n1 and n0 else np.nan
res = {}; recon = {}
for name, m in (("trained", trained), ("random init", rand)):
    z_tr, z_te = Z(m,x_tr), Z(m,x_te)
    # (1) own pixels
    pred = np.zeros_like(px_te)
    for p in range(64):
        pred[:,p] = fit_ridge(z_tr[:,p], px_tr[:,p]).predict(z_te[:,p])
    ss_res = ((pred-px_te)**2).sum(); ss_tot = ((px_te-px_te.mean((0),keepdims=True))**2).sum()
    r2_pix = 1-ss_res/ss_tot
    recon[name] = pred
    # (2) wall label at offset (dr, dc) from z_p: AUC averaged over positions
    off = np.full((7,7), np.nan)
    for dr in range(-3,4):
        for dc in range(-3,4):
            scores, ys = [], []
            for p in range(64):
                r, c = divmod(p, 8); q = (r+dr)*8+(c+dc)
                if not (0<=r+dr<8 and 0<=c+dc<8): continue
                f = fit_ridge(z_tr[:,p], w_tr[:,q,None].astype(float)).predict(z_te[:,p])[:,0]
                a_ = auc(f, w_te[:,q])
                if not np.isnan(a_): scores.append(a_)
            off[dr+3,dc+3] = np.mean(scores)
    # (3) layout bits from one patch latent, and from all patches
    acc_one = np.mean([((fit_ridge(z_tr[:,p], b_tr).predict(z_te[:,p])>0.5)==b_te).mean() for p in range(64)])
    acc_all = ((fit_ridge(z_tr.reshape(len(z_tr),-1), b_tr, alpha=1e-1).predict(z_te.reshape(len(z_te),-1))>0.5)==b_te).mean()
    res[name] = dict(pixel_r2=float(r2_pix), own_wall_auc=float(off[3,3]), offset_auc=off.round(3).tolist(),
                     layout_bits_from_one_patch=float(acc_one), layout_bits_from_all_patches=float(acc_all))
    print(name, {k:v for k,v in res[name].items() if k!="offset_auc"}); print(off.round(2))
res["layout_majority"] = float(np.maximum(b_te.mean(0),1-b_te.mean(0)).mean())
print("layout majority", res["layout_majority"])
out.mkdir(parents=True, exist_ok=True)
(out/"recon_probe.json").write_text(json.dumps(res, indent=2))
def unpatch(p): return p.reshape(8,8,8,8,3).transpose(0,2,1,3,4).reshape(64,64,3)
fig, ax = plt.subplots(3, 6, figsize=(11, 6))
for j in range(6):
    ax[0,j].imshow(x_te[j]); ax[1,j].imshow(np.clip(unpatch(recon["trained"][j]),0,1)); ax[2,j].imshow(np.clip(unpatch(recon["random init"][j]),0,1))
    for i in range(3): ax[i,j].set_xticks([]); ax[i,j].set_yticks([])
for i,t in enumerate(["held-out frame", f"decoded from TRAINED latents\n(pixel R² {res['trained']['pixel_r2']:.2f})", f"decoded from RANDOM-INIT latents\n(pixel R² {res['random init']['pixel_r2']:.2f})"]):
    ax[i,0].set_ylabel(t, fontsize=8)
fig.suptitle("Linear decode of each patch's pixels from its own latent (one probe per position)", fontsize=9)
fig.tight_layout(); fig.savefig(out/"reconstruction.png", dpi=110)
