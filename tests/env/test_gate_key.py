"""Stage 2 layout "gate_key": one-way gate, locked door, key (theory-notes §12)."""

import jax
import jax.numpy as jnp
import numpy as np

from third_brain.data import default_policy, rollout_batch
from third_brain.env import goal_observation, make_params, render, reset, step

P = make_params(2, layout="gate_key")


def push(state, action, n=12):
    for _ in range(n):
        state, _, _ = step(jax.random.key(0), state, jnp.asarray(action, jnp.float32), P)
    return state


def at(x, y, has_key=False):
    st, _ = reset(jax.random.key(1), P)
    return st.replace(agent_pos=jnp.array([x, y], jnp.float32), has_key=jnp.array(has_key))


def test_gate_is_one_way():
    assert float(push(at(0.3, 0.775), [1, 0]).agent_pos[0]) > 0.6  # left → right through the gate
    assert float(push(at(0.7, 0.775), [-1, 0]).agent_pos[0]) > 0.5  # right → left: blocked


def test_door_opens_only_with_key():
    assert float(push(at(0.7, 0.225), [-1, 0]).agent_pos[0]) > 0.5  # locked
    assert float(push(at(0.7, 0.225, has_key=True), [-1, 0]).agent_pos[0]) < 0.4  # open


def test_key_pickup_is_permanent_and_rendered():
    st = at(0.88, 0.75)
    img0 = np.asarray(render(st, P))
    st = push(st, [0, 1], 4)
    assert bool(st.has_key)
    st = push(st, [0, -1], 6)
    assert bool(st.has_key)  # never dropped
    assert not np.array_equal(img0, np.asarray(render(st.replace(agent_pos=jnp.array([0.88, 0.75])), P)))


def test_gate_test_goals_and_goal_image():
    p = P.__class__(**{**P.__dict__, "goal_mode": "gate_test"})
    states = jax.vmap(lambda k: reset(k, p)[0])(jax.random.split(jax.random.key(2), 64))
    assert (np.asarray(states.agent_pos)[:, 0] > 0.5).all() and (np.asarray(states.goal_pos)[:, 0] < 0.5).all()
    assert not np.asarray(states.has_key).any() and np.asarray(states.goal_has_key).all()
    st = jax.tree.map(lambda x: x[0], states)
    g = np.asarray(goal_observation(st, p))
    assert not np.array_equal(g, np.asarray(render(st.replace(agent_pos=st.goal_pos), p)))  # key gone, door open


def test_random_data_uses_gate_door_and_key():
    _, _, gt = rollout_batch(jax.random.key(3), P, default_policy(P), None, 256)
    x = np.asarray(gt.agent_pos)[..., 0]
    k = np.asarray(gt.has_key)
    side = x > 0.5
    l2r = ((~side[:, :-1]) & side[:, 1:]).sum()
    r2l = (side[:, :-1] & (~side[:, 1:])).sum()
    picked = (~k[:, 0] & k[:, -1]).mean()
    assert l2r > 0 and r2l > 0 and picked > 0.02, (l2r, r2l, picked)
    # crossing right → left only ever happens with the key (through the door)
    assert k[:, 1:][side[:, :-1] & (~side[:, 1:])].all()


def test_other_layouts_unchanged():
    p = make_params(2)
    a = rollout_batch(jax.random.key(4), p, default_policy(p), None, 4)
    assert not np.asarray(a[2].has_key).any()
