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

## Implementation notes (M1)

- Code: `src/third_brain/env/` (`state.py`, `dynamics.py`, `render.py`, `stages.py`, `core.py`) and `src/third_brain/data/`.
- **Coordinates:** y points up; image row 0 is the top. `plt.imshow(frame, extent=(0, 1, 0, 1))` lines up with plotted positions.
- **Defaults (stage 1):** r_agent = 0.05 (≈ 3.2 px), v_max · dt = 0.05 per step (crossing the arena takes ≥ 18 steps), T = 100.
- **Soft edges:** coverage = sigmoid(−signed distance / s), s = 0.5 px, so sub-pixel moves change the image. The rendered disc's area is πr² + π³s²/3 (a Sommerfeld expansion), 8% above πr² at these settings; tested.
- **Walls** (collision and rendering) are implemented generically; stage 1 has none, stage 2 has the dividing wall (below).
- **Ground truth** has every field for every stage; absent objects are zeros / False / −1, so all stages share one shape.
- **`success`** = agent within `goal_radius` (0.08) of a goal sampled at reset. `goal_observation(state, params)` renders the goal image for planning (M3).
- **Memory:** one episode = 1.24 MB of frames, so 10k episodes = 12.4 GB. `data.generate` yields chunks (default 1000 = 1.24 GB).
- **Eval set:** `load_or_make_eval_set(params, policy, seed=12345, n=256)` caches to `experiments/eval-sets/` with a JSON sidecar, and refuses if the parameters differ.

## Stage 2: two rooms (B4)

`make_params(2, door_center=0.5, door_width=0.25)`: a vertical wall at x = 0.5 (thickness 0.04) with one doorway; the default leaves the doorway at y ∈ [0.375, 0.625], 2.5 agent diameters wide. Layouts: move or resize the doorway (`DataConfig.door_center`, `door_width`); a non-default layout gets its own eval-set cache (`stage2-walls<hash>-…`).

- **Contact:** a move that would overlap a wall now stops at contact (bisection, ≈ 5e-5), instead of being undone (which left the agent up to a step short). Stage 1 has no walls and keeps the old code path: same seeds, identical episodes (tested).
- **Policy:** `default_policy(params)` reflects the OU push off interior walls as well as arena edges. Measured (1000 episodes, T = 100): frames pinned against the wall 2% (vs 14% reflecting at arena edges only); but the doorway is found less often: 33% of episodes cross rooms (0.50 crossings each) vs 54% (0.82). Pinned agents slide along the wall into the doorway; reflected ones bounce away. Coverage stays near-uniform (KL 0.085). `experiments/2026-11-21-view-stage2`.
- **Goals:** `goal_mode="other_room"` samples the goal on the opposite side of x = 0.5 from the agent, so every planning episode needs the doorway (used by `scripts/m4_planning.py` on stage 2). Goals are not part of eval sets.

### Maze layout: `make_params(2, layout="serpentine")`

Three vertical walls at x = 0.25, 0.5, 0.75 (thickness 0.04), openings of 0.2 alternating top, bottom, top: one long route through four corridors 0.21 wide. Measured on the step lattice: (0.1, 0.1) → (0.9, 0.1) takes 64 steps (straight line 16); for start/goal pairs on opposite sides of x = 0.5, the true route is ≈ 3× the straight line (median 3.0; > 1.5× for 90% of pairs). The data policy changes corridor in 64% of episodes (1.4 changes each); corridors are visited evenly. `experiments/2026-11-22-view-stage2-serpentine`. Select with `DataConfig.layout = "serpentine"`.

### Gate and key layout: `make_params(2, layout="gate_key")` (theory-notes §12)

The dividing wall at x = 0.5 has a **one-way gate** high up (y ∈ [0.65, 0.9], green; a turnstile: any x-move into or within it must be rightward) and a **locked door** low down (y ∈ [0.1, 0.35], brown; solid until the key is taken). The **key** (cyan square, (0.88, 0.88), top right) is picked up by touching it and never dropped; the door then disappears for good. So left → right is quick (the gate), and right → left means fetching the key and using the door: the gate is a one-way shortcut, which a symmetric distance gets wrong. State adds `has_key` (in `GroundTruth`); episodes start with the key already taken with probability `p_start_key` = 0.5, so both key states are well covered. The frame shows the key state (key and door visible or not), so it stays Markov. `goal_mode="gate_test"`: start in the right room without the key, goal in the left room; the goal image shows the key state the shortest route ends in. Random data (1000 episodes): 0.27 left → right and 0.14 right → left crossings per episode, key picked up in 16% of episodes. Ground truth: `probes.distance.transition_lattice` builds the directed step graph over (position, has_key) from the environment's own `move`. `experiments/2026-11-23-view-stage2-gate_key`.

### Procedural mazes: `make_params(2, layout="procedural")`

A bank of random mazes on a 5 × 5 cell grid (40 candidate wall segments, thickness 0.04, corridors 0.16 wide): each is a random spanning-tree maze (randomised Kruskal: every cell reachable) with one extra wall removed for loops, stored as a bitmask (`maze_masks`). Every episode draws a layout from the bank (`state.walls`: active segments, inactive ones parked off the arena, so all shapes stay static and the whole thing jits). The frame shows the walls, so the task stays Markov; `GroundTruth.walls` logs the layout. `maze_seed = 0` is the training bank (512 layouts by default); any other seed gives a **held-out** bank with every training layout excluded. Measured on random start/goal pairs: true route median 15 steps (max ≈ 40), 1.44× the straight line; the data policy covers ≈ 17% of the arena per episode. Ground truth for a layout: `step_lattice` with that layout's walls. `experiments/2026-11-23-view-stage2-procedural`.

## Free dots (H5 test, stage 1 add-on)

`make_params(1, n_dots=k)` adds k independently moving discs (radius 0.04, six distinct colours, none yellow), drawn under the agent. Velocity is AR(1) per component (ρ = 0.9, stationary std 0.6, so about the agent's speed); positions reflect elastically at the arena edges. They ignore the agent and the actions; their randomness comes from `step`'s key. Ground truth: `gt.dots_pos (k, 2)`, shape (0, 2) when k = 0.

**Billiard dots** (`dot_motion="billiard"`): straight motion at speed `dot_speed` (0.6, i.e. 0.03 per step), elastic reflection at the edges, elastic collisions between equal-mass dots (velocity components along the line of centres exchanged). Pairs are resolved one at a time, which keeps total kinetic energy exact (to 1e-6 over 100 steps); resolving them simultaneously drifted by up to 62% when several touched. Individual speeds change in angled collisions; only the total energy is conserved. Start positions are non-overlapping. Deterministic given the start. **Direction cue** (`dot_cue=True`): a dim tail (45% brightness, radius 0.65 r) 1.5 r behind each dot, so a single frame shows its direction of motion; without it, velocity is invisible in one frame. Ground truth adds `dots_vel`.

With `n_dots = 0`, everything is bit-identical to before the dots existed (checked: old and new code on the same CPU give identical eval sets), and cached eval sets stay valid. Eval sets with dots are cached as `stage1-dots<k>-seed…`.

Note: the same seed on GPU and CPU differs in the last float32 bit (positions ≲ 3e-7, ~0.0002% of pixels by one grey level). Cached eval sets are the reference; don't compare a GPU-made set bit-for-bit with a CPU regeneration.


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
- Default policy: **temporally correlated random actions** (Ornstein–Uhlenbeck process on actions, clipped), **reflecting at the arena edges**. Mix in i.i.d. actions with probability `p_iid`.
  - *Measured (M1, 1000 episodes, T = 100):* plain OU does explore more per episode than i.i.d. (21% vs 14% of a 10×10 grid), but its sustained pushes pin the agent to an edge in **48%** of frames. Reflecting OU (flip the outward component of the OU state at an edge) covers **29%** per episode with 8% of frames at the edge and near-uniform visits (KL to uniform 0.04, same as i.i.d.). `scripts/viz/view_episodes.py`; test `test_reflecting_ou_explores_more_without_pinning_to_edges`.
  - Stage 2's interior walls will need the same reflection, or the agent will pin itself against them.
- Generate on the fly from a seed; cache a fixed held-out evaluation set (seeded) under `experiments/eval-sets/`.

## Required tests

- Shapes and dtypes for `reset`/`step`/`render`
- Determinism: same key → identical trajectory
- Agent never inside a wall; stays in arena
- `ball_visible` agrees with occluder geometry
- Look-alike mode: agent and distractor sprites identical pixel-for-pixel when placed at the same position
- Memory stage: key visible exactly for `cue_steps`; doors appear after `delay`

## Push-T (benchmark; `env/pusht_official.py`, `env/pusht.py`)

The common manipulation benchmark (Diffusion Policy, DINO-WM, LeWM, H-JEPA, FF-JEPA): a disk pushes a T-shaped block onto a fixed goal pose. Two versions:

- **Official** (`OfficialPushT`): gym-pusht's pymunk environment behind our conventions. Optional dependencies, `uv sync --group pusht`. For evaluation against published numbers; CPU, ≈ 6 ms per step at 64 px.
- **JAX** (`pusht.reset / step / rollout`): jit- and vmap-able, our rendering. For fast training data.

**Shared definition (official units, arena [0, 512]², image rows = y):**
- **agent:** a kinematic disk, radius 15, driven by PD control (k_p 100, k_v 20) to a target.
- **block:** a T made of a 120 × 30 bar and a 30 × 90 stem; mass 1, moment of inertia 3000, centre of gravity (0, 45) in body coordinates. No friction, no restitution.
- **damping:** pymunk's 0, meaning the block keeps none of its velocity, so it moves only while being pushed (quasi-static).
- **walls and timing:** walls at 5 and 506; 10 substeps of 0.01 s per control step.
- **goal and success:** goal pose (256, 256, π/4); success when the block covers more than 95% of the goal.
- **actions:** a ∈ [−1, 1]². "relative" (default): target = agent + 64·a. "absolute": target = 256 + 256·a, the official action space rescaled.
- **ground truth (evaluation only):** agent position, block pose (body origin, angle), coverage, success.

**Placement convention:** the official `reset_to_state` sets the block's position and *then* its angle, rotating about the offset centre of gravity. So the block lands displaced: (256, 256, π/4) → (287.8, 269.2). Both versions reproduce this by default (datasets share it); `exact=True` / `official=False` places the block exactly.

**Agreement** (`experiments/2026-11-24-pusht-compare`):
- **agent:** exact.
- **block in contact-heavy pushes:** 0.5 px / 0.24° after 10 steps, 2.6 px / 1.2° after 25.
- **divergence:** only after the T is pinned against a wall by the agent, which is where the official T is forced into the wall.
- **coverage:** within 0.6%.
