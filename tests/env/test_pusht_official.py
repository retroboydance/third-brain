"""Official Push-T wrapper (skipped unless the optional group is installed: `uv sync --group pusht`)."""

import numpy as np
import pytest

pytest.importorskip("gym_pusht")
pytest.importorskip("cv2")

from third_brain.env.pusht_official import OfficialPushT, PushTConfig, collect, normalise, to_target  # noqa: E402


def test_reset_step_shapes_and_determinism():
    env = OfficialPushT(PushTConfig(image_size=64))
    f0, gt0 = env.reset(seed=3)
    assert f0.shape == (64, 64, 3) and f0.dtype == np.uint8
    assert gt0["block_pose"].shape == (3,) and np.allclose(gt0["goal_pose"], [256, 256, np.pi / 4])
    f1, gt1 = env.step(np.array([0.5, -0.5]))
    env2 = OfficialPushT(PushTConfig(image_size=64))
    g0, _ = env2.reset(seed=3)
    g1, hg1 = env2.step(np.array([0.5, -0.5]))
    np.testing.assert_array_equal(f0, g0)
    np.testing.assert_array_equal(f1, g1)
    np.testing.assert_allclose(gt1["agent_pos"], hg1["agent_pos"])


def test_action_mapping():
    rel, ab = PushTConfig(action_mode="relative", max_delta=64), PushTConfig(action_mode="absolute")
    np.testing.assert_allclose(to_target([100, 100], [1, -1], rel), [164, 36])
    np.testing.assert_allclose(to_target([100, 100], [1, -1], ab), [512, 0])
    np.testing.assert_allclose(to_target([500, 5], [1, -1], rel), [512, 0])  # clipped to the arena
    np.testing.assert_allclose(normalise([256, 512]), [0.5, 1.0])


def test_relative_action_moves_the_agent_that_way():
    env = OfficialPushT(PushTConfig())
    _, gt = env.reset(seed=0, state=[100, 100, 400, 400, 0.0])
    p0 = gt["agent_pos"].copy()
    for _ in range(3):
        _, gt = env.step(np.array([1.0, 0.0]))
    d = gt["agent_pos"] - p0
    assert d[0] > 30 and abs(d[1]) < 5


def test_success_at_the_goal_pose():
    env = OfficialPushT(PushTConfig())
    _, gt = env.reset(seed=0, state=[50, 50, 256, 256, np.pi / 4], exact=True)
    assert float(gt["coverage"]) > 0.99 and bool(gt["success"])
    np.testing.assert_allclose(gt["block_pose"], [256, 256, np.pi / 4], atol=1e-6)
    _, gt = env.reset(seed=0, state=[50, 50, 256, 256, np.pi / 4])  # official convention: displaced
    assert float(gt["coverage"]) < 0.5


def test_collect_shapes():
    d = collect(2, 5, seed=1)
    assert d["obs"].shape == (2, 6, 64, 64, 3) and d["actions"].shape == (2, 5, 2)
    assert d["block_pose"].shape == (2, 6, 3) and d["success"].shape == (2, 6)
