"""Tests for Step 2 residual RL: zero-init parity, rollout parity, rewards, PPO and evaluation."""

from __future__ import annotations

from dataclasses import asdict

import numpy as np
import pytest
import torch

from src.env.quarry_env import QuarryLoaderEnv
from src.eval.evaluate_vla import BasePolicyRunner
from src.eval.multi_cycle_eval import OracleSystem2Supervisor, run_multi_cycle_episode
from src.rl.residual_policy import (
    ResidualActor,
    ResidualConfig,
    ResidualPolicyHook,
    build_actor_obs,
    compose_action,
    load_actor,
    numpy_mean,
    save_actor,
)
from src.rl.rollout import (
    CRITIC_OBS_DIM,
    BatchedSmolVLA,
    EpisodeSpec,
    RewardConfig,
    RolloutPool,
    SurrogateBase,
    WorkerConfig,
    scene_potential,
)
from src.rl.train_residual_ppo import (
    build_parser,
    compute_gae,
    main,
    test_specs as benchmark_specs,
    train_specs,
    val_specs,
)


class _SurrogateRunner(BasePolicyRunner):
    """The surrogate base driven through the ordinary single-process runner interface."""

    name = "surrogate"

    def __init__(self) -> None:
        self.base = SurrogateBase()

    def reset(self, env, seed):
        self.base.reset(env, seed)

    def predict(self, obs):
        return self.base.chunk(1)[0], 0.0

    def is_finished(self):
        return self.base.expert.is_done()


def test_zero_init_actor_is_exactly_the_baseline(tmp_path) -> None:
    actor = ResidualActor(ResidualConfig())
    rng = np.random.default_rng(0)
    obs = rng.normal(size=actor.config.obs_dim).astype(np.float32)
    base = rng.uniform(-1, 1, 5).astype(np.float32)
    u = numpy_mean(actor.export_numpy(), obs)
    assert np.all(u == 0.0)
    assert np.array_equal(compose_action(base, u, actor.config), base)

    # A trained actor must survive saving, and NumPy and torch must agree.
    torch.nn.init.normal_(actor.head.weight, std=0.3)
    save_actor(tmp_path / "a.pt", actor)
    loaded = load_actor(tmp_path / "a.pt")
    assert loaded.config == actor.config
    expected = actor(torch.from_numpy(obs)).detach().numpy()
    np.testing.assert_allclose(numpy_mean(loaded.export_numpy(), obs), expected, atol=1e-5)
    # The residual can never exceed its per-joint limit.
    big = compose_action(np.zeros(5), np.full(5, 50.0), actor.config)
    np.testing.assert_allclose(big, actor.config.scale, atol=1e-6)


def test_actor_obs_layout_and_no_hidden_inputs() -> None:
    env = QuarryLoaderEnv(render_cameras=False)
    try:
        env.reset(seed=3, options={"task": 1})
        base = np.array([0.1, -0.2, 0.3, -0.4, 0.5])
        obs = build_actor_obs(env, (1.2, 0.4), base, ResidualConfig())
        assert obs.shape == (17,)
        np.testing.assert_allclose(obs[10:12], np.array([1.2, 0.4]) - env.get_bucket_center_pos()[:2], atol=1e-6)
        np.testing.assert_allclose(obs[12:17], base, atol=1e-6)
        assert np.all(build_actor_obs(env, None, base, ResidualConfig())[10:12] == 0.0)
        with_hopper = build_actor_obs(env, None, base, ResidualConfig(hopper_input=True))
        assert with_hopper.shape == (18,) and with_hopper[-1] == -1.0  # task 1 = right hopper

        # Moving the rocks must not change what the actor sees.
        env.data.qpos[env._grey_qpos_addrs[0]] += 0.5
        np.testing.assert_array_equal(obs, build_actor_obs(env, (1.2, 0.4), base, ResidualConfig()))
    finally:
        env.close()


def test_scene_potential_terms() -> None:
    import mujoco

    env = QuarryLoaderEnv(render_cameras=False)
    cfg = RewardConfig()
    try:
        env.reset(seed=3, options={"task": 0})

        def place(material_addrs, idx, xyz):
            addr = material_addrs[idx]
            env.data.qpos[addr : addr + 3] = xyz
            mujoco.mj_forward(env.model, env.data)

        left, right = env.HOPPER_CENTERS["left_hopper"], env.HOPPER_CENTERS["right_hopper"]
        assert scene_potential(env, cfg) == 0.0
        place(env._grey_qpos_addrs, 0, [1.46, 0.4, 0.04])
        assert scene_potential(env, cfg) == pytest.approx(-cfg.scatter)
        for i in range(4):
            place(env._grey_qpos_addrs, i, [left[0], left[1], 0.10])
        assert scene_potential(env, cfg) == pytest.approx(4 * cfg.rock + cfg.clear_bonus)
        # One wrong-material rock cancels the bonus and costs the contamination penalty.
        place(env._red_qpos_addrs, 0, [right[0], right[1], 0.10])
        assert scene_potential(env, cfg) == pytest.approx(4 * cfg.rock - cfg.contamination)
    finally:
        env.close()


def test_gae_matches_hand_computation() -> None:
    adv, ret = compute_gae(
        rewards=np.array([1.0, 0.0, 2.0]),
        dones=np.array([0.0, 1.0, 0.0]),
        values=np.array([0.5, 0.2, 0.1]),
        last_value=1.0,
        gamma=0.9,
        lam=0.5,
    )
    d0, d1, d2 = 1.0 + 0.9 * 0.2 - 0.5, 0.0 - 0.2, 2.0 + 0.9 * 1.0 - 0.1
    np.testing.assert_allclose(adv, [d0 + 0.45 * d1, d1, d2])
    np.testing.assert_allclose(ret, adv + np.array([0.5, 0.2, 0.1]))


def test_seed_splits_are_disjoint_and_match_the_benchmark() -> None:
    bench = benchmark_specs(["clean"], 20)
    assert [s.seed for s in bench][:2] == [5000, 5031] and bench[-1].seed == 5589
    assert [s.task_id for s in bench[:5]] == [0, 1, 2, 3, 0]
    gen = train_specs(["clean", "low_light", "dense_dust"])
    train = [next(gen) for _ in range(5000)]
    seeds = [{s.seed for s in part} for part in (bench, val_specs(["clean"], 200), train)]
    assert not (seeds[0] & seeds[1] or seeds[0] & seeds[2] or seeds[1] & seeds[2])
    assert len({(s.weather, s.task_id) for s in train[:12]}) == 12


def test_pool_matches_single_process_benchmark_and_collects() -> None:
    """Parallel rollouts must reproduce the published harness step for step."""
    cfg = WorkerConfig(base="surrogate", supervisor="oracle")
    zero = ResidualActor(cfg.residual)
    torch.manual_seed(0)
    active = ResidualActor(cfg.residual)
    torch.nn.init.normal_(active.head.weight, std=0.05)
    specs = [EpisodeSpec(5000, 0, "clean"), EpisodeSpec(5031, 1, "dense_dust")]

    env = QuarryLoaderEnv(render_cameras=False, max_steps=10**9)
    try:
        with RolloutPool(cfg, num_workers=2, vla=None) as pool:
            for actor, hook in (
                (zero, None),  # zero residual == harness with no residual policy at all
                (active, ResidualPolicyHook(active.config, active.export_numpy())),
            ):
                for spec, (got, _) in zip(specs, pool.evaluate(actor.export_numpy(), specs)):
                    want = run_multi_cycle_episode(
                        env, _SurrogateRunner(), OracleSystem2Supervisor(), spec.seed, spec.task_id,
                        weather_mode=spec.weather, use_s2_residual=True, residual_hook=hook,
                    )
                    for key in ("final_target_rocks", "cleared_all_4", "total_env_steps", "failure_category"):
                        assert getattr(got, key) == getattr(want, key), key
                    assert [asdict(c)["bucket_travel_m"] for c in got.cycles] == [
                        asdict(c)["bucket_travel_m"] for c in want.cycles
                    ]

            gen = train_specs(["clean", "dense_dust"])
            trajs, episodes = pool.collect(zero.export_numpy(), 150, lambda: next(gen))
            steps = [s for t, _ in trajs for s in t]
            assert len(steps) >= 150
            assert steps[0]["critic_obs"].shape == (CRITIC_OBS_DIM,) and steps[0]["obs"].shape == (17,)
            assert sum(s["done"] for s in steps) == len(episodes)
            assert any(np.any(s["u"] != 0) for s in steps)
            # Collecting leaves episodes unfinished; evaluation must still start cleanly.
            again = pool.evaluate(zero.export_numpy(), specs[:1])
            assert again[0][0].seed == 5000
    finally:
        env.close()


def test_rewards_sum_to_change_in_potential() -> None:
    cfg = WorkerConfig(base="surrogate", supervisor="oracle")
    with RolloutPool(cfg, num_workers=1, vla=None) as pool:
        gen = train_specs(["clean"])
        trajs, episodes = pool.collect(ResidualActor(cfg.residual).export_numpy(), 60, lambda: next(gen))
        steps = trajs[0][0]
        if not episodes:
            pytest.skip("first episode did not finish within the sample")
        first = steps[: next(i for i, s in enumerate(steps) if s["done"]) + 1]
        assert sum(s["reward"] for s in first) == pytest.approx(episodes[0][1], abs=1e-6)


class _FakePolicy:
    """Predicts from the batch so ordering or noise mix-ups change the output."""

    class config:  # noqa: D106 - mimics the LeRobot config attributes in use
        chunk_size, max_action_dim, n_action_steps = 50, 32, 15

    def predict_action_chunk(self, batch, noise=None):
        n = batch["observation.state"].shape[0]
        out = noise[:, :, :5] * 0.1 + batch["observation.state"][:, None, :5]
        out = out + batch["cam"].mean(dim=(1, 2, 3))[:, None, None]
        assert len(batch["task"]) == n
        return out


def _fake_vla() -> BatchedSmolVLA:
    class Runner:
        policy, device, preprocessor = _FakePolicy(), torch.device("cpu"), None

        @staticmethod
        def postprocessor(x):
            return x * 2.0

        @staticmethod
        def _obs_to_batch(o):
            return {
                "cam": torch.full((1, 3, 4, 4), float(o["v"])),
                "observation.state": torch.from_numpy(o["state"])[None],
                "task": [o["task"]],
            }

    vla = BatchedSmolVLA.__new__(BatchedSmolVLA)
    vla.runner, vla.n = Runner(), 15
    return vla


def test_batched_vla_equals_one_at_a_time() -> None:
    rng = np.random.default_rng(0)
    obs = [
        {"v": 0.01 * i, "state": rng.normal(size=10).astype(np.float32) * 0.1, "task": f"t{i}"}
        for i in range(3)
    ]
    keys = [(5000, 0), (5000, 1), (5031, 0)]
    vla = _fake_vla()
    batched = vla.chunks(obs, keys)
    assert batched[0].shape == (15, 5)
    for o, k, chunk in zip(obs, keys, batched):
        np.testing.assert_allclose(vla.chunks([o], [k])[0], chunk, atol=1e-6)


def test_train_resume_and_eval_cli(tmp_path) -> None:
    common = [
        "--base", "surrogate", "--supervisor", "oracle", "--num-workers", "2",
        "--output-dir", str(tmp_path), "--max-cycles", "1",
    ]
    train = ["train", *common, "--rollout-decisions", "100", "--critic-warmup", "0", "--val-every", "1",
             "--val-episodes", "1", "--train-weathers", "clean", "--epochs", "2"]
    main([*train, "--total-decisions", "100"])
    state = torch.load(tmp_path / "latest.pt", weights_only=True)
    assert state["iteration"] == 1
    assert (tmp_path / "best.pt").exists()
    main([*train, "--total-decisions", "200", "--resume"])
    assert torch.load(tmp_path / "latest.pt", weights_only=True)["iteration"] == 2

    main(["eval", *common, "--residual-checkpoint", str(tmp_path / "best.pt"),
          "--eval-weathers", "clean", "--num-episodes", "2"])
    report = (tmp_path / "residual_eval.md").read_text()
    assert "v2.2 baseline (clean)" in report and "v2.2 + RL residual (clean)" in report


def test_hold_must_divide_the_action_chunk(tmp_path) -> None:
    args = build_parser().parse_args(
        ["train", "--base", "surrogate", "--hold-steps", "4", "--output-dir", str(tmp_path)]
    )
    from src.rl.train_residual_ppo import run_train

    with pytest.raises(SystemExit):
        run_train(args)


def test_new_machine_restores_backed_up_run(tmp_path, monkeypatch) -> None:
    import huggingface_hub

    from src.rl.fetch_checkpoints import restore_run

    def fake_download(repo_id, allow_patterns, local_dir):
        for pattern in allow_patterns:
            path = tmp_path / "hub" / pattern
            if path.exists():
                dst = tmp_path / "scratch" / pattern
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(path.read_bytes())

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_download)
    run, scratch = tmp_path / "run", tmp_path / "scratch"
    assert restore_run("r", "runs/a", run, scratch) is False  # nothing backed up yet
    (tmp_path / "hub/runs/a").mkdir(parents=True)
    for name in ("latest.pt", "best.pt"):
        (tmp_path / "hub/runs/a" / name).write_bytes(b"hub")
    assert restore_run("r", "runs/a", run, scratch) is True
    assert (run / "latest.pt").read_bytes() == (run / "best.pt").read_bytes() == b"hub"
    (run / "latest.pt").write_bytes(b"newer local")
    assert restore_run("r", "runs/a", run, scratch) is False  # never overwrite local progress
    assert (run / "latest.pt").read_bytes() == b"newer local"
