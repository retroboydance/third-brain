# Usage: uv run python scripts/patch_agent_probe.py <masked-patches run>
"""Are patch latents a nonlinear function of the agent's position? kNN regression agent (x,y) -> z_p."""
import sys, json, pathlib
sys.path.insert(0, "scripts")
import numpy as np, jax, jax.numpy as jnp
from flax import nnx
import orbax.checkpoint as ocp
import masked_patches as mp
run = pathlib.Path(sys.argv[1])
cfg = json.loads((run/"config.json").read_text())
import dataclasses; _d = {f.name: f.default for f in dataclasses.fields(mp.Args)}; a = mp.Args(**{k: cfg.get(k, _d[k]) for k in (*mp.MODEL_KEYS, "mask_scale", "maze_layouts")})
m = mp.make_model(a); gd, ab = nnx.split(m)
nnx.update(m, ocp.StandardCheckpointer().restore((run/"checkpoint").resolve(), ab))
p_te = mp.maze_params(a,1)
enc = nnx.jit(lambda m,x: m.encoder(x.astype(jnp.float32)/255))
def Z(x): return np.concatenate([np.asarray(enc(m,x[i:i+64])) for i in range(0,len(x),64)])
# A: different mazes, agent anywhere: kNN in agent position
s = mp.sample_states(jax.random.key(9), p_te, 1024); x = mp.render_batch(s,p_te); z = Z(x); pos = np.asarray(s.agent_pos)
tr, te = slice(0,768), slice(768,1024)
d = ((pos[te,None]-pos[None,tr])**2).sum(-1); nn = np.argsort(d,1)[:,:5]
zhat = z[tr][nn].mean(1)  # (256, P, D)
r2 = 1-((zhat-z[te])**2).sum()/((z[te]-z[te].mean(0))**2).sum()
print("z_p from agent (x,y) by 5-NN across different mazes: R²", round(float(r2),3))
# B: same agent position, different mazes vs same maze, different agent position
w = s.walls
s_fixpos = s.replace(agent_pos=jnp.tile(jnp.array([[0.5,0.5]]),(1024,1)))
z_fix = Z(mp.render_batch(s_fixpos,p_te))
s_fixmaze = s.replace(walls=jnp.tile(w[:1],(1024,1,1)))
z_fm = Z(mp.render_batch(s_fixmaze,p_te))
tot = z.var(0).mean()
print("variance across frames, per position (mean):", round(float(tot),3))
print("  maze varies, agent fixed at the centre:", round(float(z_fix.var(0).mean()),3))
print("  maze fixed, agent varies:            ", round(float(z_fm.var(0).mean()),3))
# C: within one maze, is z a smooth function of agent position? kNN R² with 1024 positions
from third_brain.env.core import sample_free_position
ks = jax.random.split(jax.random.key(11), 1024)
pos1 = jax.vmap(lambda k: sample_free_position(k, p_te, walls=w[0]))(ks)
s1 = s_fixmaze.replace(agent_pos=pos1); z1 = Z(mp.render_batch(s1,p_te)); p1=np.asarray(pos1)
for k in (1,5):
    d = ((p1[te,None]-p1[None,tr])**2).sum(-1); nn = np.argsort(d,1)[:,:k]
    zh = z1[tr][nn].mean(1)
    print(f"one maze, z_p from agent (x,y) by {k}-NN: R²", round(float(1-((zh-z1[te])**2).sum()/((z1[te]-z1[te].mean(0))**2).sum()),3),
          "| mean NN distance", round(float(np.sqrt(np.sort(d,1)[:,0]).mean()),4))
# far patches: does a patch 4+ patches away from the agent change when the agent moves?
g=8; col=np.clip((p1[:,0]*g).astype(int),0,7); row=np.clip(((1-p1[:,1])*g).astype(int),0,7)
rr, cc = np.divmod(np.arange(64), 8)
far = (np.abs(rr[None]-row[:,None])>=4) | (np.abs(cc[None]-col[:,None])>=4)  # (N, P)
dev = ((z1-z1.mean(0))**2).mean(-1)
print("one maze: mean squared deviation of patch latents FAR from the agent", round(float(dev[far].mean()),3), "near", round(float(dev[~far].mean()),3))
