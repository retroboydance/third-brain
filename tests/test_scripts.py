"""Run the plotting scripts end to end on a tiny trained model, with and without free dots.
(The H5 sweep crashed in inspect_encoder with dots; this would have caught it.)"""

import pathlib
import sys

import pytest

import third_brain.data.eval_set as eval_set
from third_brain import train
from third_brain.configs import DataConfig, LossConfig, ModelConfig, OptimConfig, TrainConfig

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "viz"))
import inspect_encoder  # noqa: E402


@pytest.mark.parametrize("n_dots", [0, 2])
def test_train_then_inspect(tmp_path, monkeypatch, n_dots):
    monkeypatch.setattr(eval_set, "EVAL_DIR", tmp_path / "eval-sets")
    cfg = TrainConfig(
        name=f"tiny-dots{n_dots}", out_root=tmp_path, eval_every=10_000, log_every=1,
        model=ModelConfig(latent_dim=8, channels=(4, 4, 8, 8), pred_hidden=16),
        loss=LossConfig(num_slices=8, pred_horizon=2),
        data=DataConfig(n_dots=n_dots, batch_episodes=2, seq_len=4, eval_episodes=4),
        optim=OptimConfig(steps=2, warmup_steps=1),
    )
    run = train.main(cfg)
    inspect_encoder.main(run)
    for f in ("training.png", "latent_map.png", "neurons.png", "distance.png", "README.md"):
        assert (run / f).exists(), f
    assert not (ROOT / "experiments" / "eval-sets" / f"stage1-dots{n_dots}-seed12345-n4-T100.npz").exists()


def test_m4_planning_script(tmp_path, monkeypatch):
    """Train two tiny belief models (two seeds), then run the B3 planning comparison on them."""
    monkeypatch.setattr(eval_set, "EVAL_DIR", tmp_path / "eval-sets")
    sys.path.insert(0, str(ROOT / "scripts"))
    import m4_planning

    variants = tmp_path / "variants"
    for seed in (0, 1):
        cfg = TrainConfig(
            name=f"mlp-s{seed}", seed=seed, out_root=variants, eval_every=10_000, log_every=1,
            model=ModelConfig(latent_dim=8, channels=(4, 4, 8, 8), pred_hidden=16, dynamics="mlp", belief_dim=8),
            loss=LossConfig(num_slices=8, pred_horizon=2),
            data=DataConfig(batch_episodes=2, seq_len=4, eval_episodes=4),
            optim=OptimConfig(steps=2, warmup_steps=1),
        )
        train.main(cfg)
    m4_planning.main(m4_planning.Args(variants=variants, models=("mlp",), horizons=(4,), replan=(1, 4), episodes=4,
                                      chunk=4, episode_len=8, n_samples=16, n_elites=4, n_iters=2,
                                      out_root=tmp_path / "out"))
    out = next((tmp_path / "out").iterdir())
    for f in ("success.png", "final_dist.png", "README.md", "metrics.jsonl"):
        assert (out / f).exists(), f
    lines = (out / "metrics.jsonl").read_text().splitlines()
    assert len(lines) == 2 * (1 + 2 * 2)  # per k: true + 2 seeds × 2 modes
    # --resume reuses every finished cell, so a second run computes nothing new
    again = m4_planning.Args(variants=variants, models=("mlp",), horizons=(4,), replan=(1, 4), episodes=4, chunk=4,
                             episode_len=8, n_samples=16, n_elites=4, n_iters=2, out_root=tmp_path / "out2", resume=out)
    m4_planning.main(again)
    rows = (next((tmp_path / "out2").iterdir()) / "metrics.jsonl").read_text().splitlines()
    assert len(rows) == len(lines) and all("reused_from" in r for r in rows)


def test_stage2_train_inspect_and_plan(tmp_path, monkeypatch):
    """Stage 2 end to end on a tiny model: training, encoder plots (walls in the grid), planning
    with goals in the other room."""
    monkeypatch.setattr(eval_set, "EVAL_DIR", tmp_path / "eval-sets")
    sys.path.insert(0, str(ROOT / "scripts"))
    import m4_planning

    variants = tmp_path / "variants"
    cfg = TrainConfig(
        name="mlp-s0", out_root=variants, eval_every=10_000, log_every=1,
        model=ModelConfig(latent_dim=8, channels=(4, 4, 8, 8), pred_hidden=16, dynamics="mlp", belief_dim=8),
        loss=LossConfig(num_slices=8, pred_horizon=2),
        data=DataConfig(stage=2, batch_episodes=2, seq_len=4, eval_episodes=4),
        optim=OptimConfig(steps=2, warmup_steps=1),
    )
    run = train.main(cfg)
    inspect_encoder.main(run)
    assert (run / "latent_map.png").exists()
    m4_planning.main(m4_planning.Args(variants=variants, models=("mlp",), horizons=(4,), replan=(1,), episodes=4,
                                      chunk=4, episode_len=6, n_samples=16, n_elites=4, n_iters=2,
                                      out_root=tmp_path / "out"))
    out = next((tmp_path / "out").iterdir())
    assert out.name.endswith("m4-planning-stage2")
    assert list((tmp_path / "eval-sets").glob("stage2-seed*.npz"))


def test_train_distance_then_plan(tmp_path, monkeypatch):
    """Avenue A end to end on a tiny stage-2 model: train a distance head, then plan with mode 'distance'."""
    monkeypatch.setattr(eval_set, "EVAL_DIR", tmp_path / "eval-sets")
    sys.path.insert(0, str(ROOT / "scripts"))
    import m4_planning
    import train_distance

    variants = tmp_path / "variants"
    cfg = TrainConfig(
        name="mlp-s0", out_root=variants, eval_every=10_000, log_every=1,
        model=ModelConfig(latent_dim=8, channels=(4, 4, 8, 8), pred_hidden=16, dynamics="mlp", belief_dim=8),
        loss=LossConfig(num_slices=8, pred_horizon=2),
        data=DataConfig(stage=2, batch_episodes=2, seq_len=4, eval_episodes=4),
        optim=OptimConfig(steps=2, warmup_steps=1),
    )
    train.main(cfg)
    heads = train_distance.main(train_distance.Args(variants=variants, models=("mlp",), steps=3, batch_episodes=2,
                                                    seq_len=4, n_pairs=16, hidden=16, out_dim=4, n_goals=2,
                                                    n_starts=2, out_root=tmp_path / "heads"))
    for f in ("README.md", "cost_maps.png", "summary.jsonl"):
        assert (heads / f).exists(), f
    m4_planning.main(m4_planning.Args(variants=variants, models=("mlp",), horizons=(4,), replan=(1,), episodes=2,
                                      chunk=2, episode_len=4, n_samples=16, n_elites=4, n_iters=2,
                                      modes=("latent", "distance"), distance_heads=heads, out_root=tmp_path / "out"))
    rows = (next((tmp_path / "out").iterdir()) / "metrics.jsonl").read_text()
    assert '"mode": "distance"' in rows


def test_gate_key_pipeline(tmp_path, monkeypatch):
    """§12 end to end on a tiny gate/key model: train, asymmetric distance head, plan (gate test)."""
    monkeypatch.setattr(eval_set, "EVAL_DIR", tmp_path / "eval-sets")
    sys.path.insert(0, str(ROOT / "scripts"))
    import m4_planning
    import train_distance

    variants = tmp_path / "variants"
    cfg = TrainConfig(
        name="mlp-s0", out_root=variants, eval_every=10_000, log_every=1,
        model=ModelConfig(latent_dim=8, channels=(4, 4, 8, 8), pred_hidden=16, dynamics="mlp", belief_dim=8),
        loss=LossConfig(num_slices=8, pred_horizon=2),
        data=DataConfig(stage=2, layout="gate_key", batch_episodes=2, seq_len=4, eval_episodes=4),
        optim=OptimConfig(steps=2, warmup_steps=1),
    )
    train.main(cfg)
    heads = train_distance.main(train_distance.Args(variants=variants, models=("mlp",), steps=3, batch_episodes=2,
                                                    seq_len=4, n_pairs=16, hidden=16, out_dim=4, n_goals=2,
                                                    n_starts=2, asym=True, cap=50.0, out_root=tmp_path / "heads"))
    assert heads.name.endswith("-asym") and "right → left" in (heads / "README.md").read_text()
    m4_planning.main(m4_planning.Args(variants=variants, models=("mlp",), horizons=(4,), replan=(1,), episodes=2,
                                      chunk=2, episode_len=4, n_samples=16, n_elites=4, n_iters=2, goal_mode="gate_test",
                                      modes=("distance", "probe"), distance_heads=heads, out_root=tmp_path / "out"))
    rows = (next((tmp_path / "out").iterdir()) / "metrics.jsonl").read_text()
    assert '"success_r2l"' in rows


def test_procedural_pipeline(tmp_path, monkeypatch):
    """Procedural mazes end to end: train, distance head (evaluated on training and held-out layouts),
    plan on held-out layouts."""
    monkeypatch.setattr(eval_set, "EVAL_DIR", tmp_path / "eval-sets")
    sys.path.insert(0, str(ROOT / "scripts"))
    import m4_planning
    import train_distance

    variants = tmp_path / "variants"
    cfg = TrainConfig(
        name="mlp-s0", out_root=variants, eval_every=10_000, log_every=1,
        model=ModelConfig(latent_dim=8, channels=(4, 4, 8, 8), pred_hidden=16, dynamics="mlp", belief_dim=8),
        loss=LossConfig(num_slices=8, pred_horizon=2),
        data=DataConfig(stage=2, layout="procedural", maze_layouts=16, batch_episodes=2, seq_len=4, eval_episodes=4),
        optim=OptimConfig(steps=2, warmup_steps=1),
    )
    train.main(cfg)
    heads = train_distance.main(train_distance.Args(variants=variants, models=("mlp",), steps=3, batch_episodes=2,
                                                    seq_len=4, n_pairs=16, hidden=16, out_dim=4, n_goals=4,
                                                    n_starts=2, eval_layouts=2, out_root=tmp_path / "heads"))
    assert "held-out" in (heads / "README.md").read_text()
    lheads = train_distance.main(train_distance.Args(variants=variants, models=("mlp",), steps=3, batch_episodes=2,
                                                     seq_len=4, n_pairs=16, hidden=16, out_dim=4, n_goals=4, layout=True,
                                                     n_starts=2, eval_layouts=2, out_root=tmp_path / "lheads"))
    assert lheads.name.endswith("-layout")
    m4_planning.main(m4_planning.Args(variants=variants, models=("mlp",), horizons=(4,), replan=(1,), episodes=2,
                                      chunk=2, episode_len=4, n_samples=16, n_elites=4, n_iters=2, maze_seed=1,
                                      modes=("distance", "probe"), distance_heads=lheads, out_root=tmp_path / "out"))
    rows = (next((tmp_path / "out").iterdir()) / "metrics.jsonl").read_text()
    assert '"mean_true_steps"' in rows
