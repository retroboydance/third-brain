# Environment spec: "key and door"

A continuous 2D arena, rendered to pixels, written in **pure JAX** so thousands of episodes can be `vmap`ped and `scan`ned on GPU with no dataset on disk.

## World

- Arena: unit square [0, 1]², rendered to **64 × 64 RGB**, uint8 → float32 in [0, 1] at the model boundary.
- **Agent:** disc of radius `r_agent`, position `p ∈ [0,1]²`.
- **Action:** `a ∈ [-1, 1]²` (continuous, clipped), velocity `v = v_max · a`. Position update `p' = p + v·dt`, then collision resolution against walls and arena bounds (axis-by-axis, so the agent slides along walls).
- **Episode length:** `T` steps (stage-dependent, default 100). No rewards. `success` is reported in `info` for evaluation only.

## Stages

Each stage adds one thing, so failures can be attributed.

| Stage | Adds | Tests |
|---|---|---|
| 1 | Agent only, empty room | SIGReg, probes, planning basics |
| 2 | Walls: two rooms with a doorway (layouts selectable) | Planning around obstacles, horizon |
| 3 | **Distractor** dot doing a random walk; **background flicker** | Forgetting nuisance (H4 in look-alike mode) |
| 4 | **Ball** with constant velocity bouncing off walls; **occluder** rectangle drawn on top | Tracking hidden objects (object permanence) |
| 5 | **Memory cue:** key of colour k ∈ {0,1,2} shown for `cue_steps`, then hidden; three coloured doors appear after `delay` steps; success = reach door k | Selective memory (H2) |

## Nuisance knobs (the "jammer" J)

- `distractor_speed`, `distractor_size`, `distractor_contrast`
- `distractor_lookalike: bool` — renders the distractor with exactly the agent's colour and size. Its motion statistics should match the agent's motion under the data-collection policy, so frames alone can't tell them apart.
- `flicker_amplitude` — per-frame global brightness noise
- `colour_jitter` — per-episode background colour shift

## Memory knobs

- `cue_steps` — how long the key is visible
- `delay` — steps between cue disappearing and doors appearing
- Occluder size/position (stage 4)

## Ground truth (logged every step, in `info["gt"]`)

`agent_pos (2,)`, `agent_vel (2,)`, `ball_pos (2,)`, `ball_vel (2,)`, `ball_visible ()`, `distractor_pos (2,)`, `key_colour ()`, `key_visible ()`, `doors_visible ()`, `t ()`.

For evaluation and probes only, never for training losses.

## API

```python
@struct.dataclass
class EnvParams: ...        # static config (pass as static arg / closure)

@struct.dataclass
class EnvState: ...         # pytree: positions, velocities, key colour, t, ...

def reset(key, params) -> tuple[EnvState, Obs]
def step(key, state, action, params) -> tuple[EnvState, Obs, Info]
def render(state, params) -> jax.Array   # (64, 64, 3) uint8
```

- `step` takes a key because distractor motion and flicker are stochastic.
- Rendering is analytic: compute each pixel centre's distance to each disc/rectangle and composite in fixed draw order (background → walls → doors → key → ball → agent → distractor → occluder). Optional soft edges (sigmoid of signed distance) to anti-alias.

## Data collection

- `rollout(key, params, policy, T) -> (obs (T+1,64,64,3), actions (T,2), gt)` using `lax.scan`; `vmap` over N episodes.
- Default policy: **temporally correlated random actions** (Ornstein–Uhlenbeck process on actions, clipped). This covers the arena better than i.i.d. noise. Mix in i.i.d. actions with probability `p_iid`.
- Generate on the fly from a seed; cache a fixed held-out evaluation set (seeded) under `experiments/eval-sets/`.

## Required tests

- Shapes and dtypes for `reset`/`step`/`render`
- Determinism: same key → identical trajectory
- Agent never inside a wall; stays in arena
- `ball_visible` agrees with occluder geometry
- Look-alike mode: agent and distractor sprites identical pixel-for-pixel when placed at the same position
- Memory stage: key visible exactly for `cue_steps`; doors appear after `delay`
