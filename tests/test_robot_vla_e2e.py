"""End-to-end with MockVLAPolicy, the A* expert, demo generation and evaluation (CPU only)."""

import json

import numpy as np

import apps.robot_grid.policies  # noqa: F401
from apps.robot_grid.env import RobotGridEnv
from apps.robot_grid.eval_vla import evaluate
from apps.robot_grid.expert import plan
from apps.robot_grid.role import RobotRole
from apps.robot_grid.vla.demos import generate, load_split
from apps.robot_grid.vla.rlds_convert import convert
from apps.robot_grid.vla.splits import split_seeds
from core.embodied import make_policy, registered_backends
from core.hci.controller import HCIController
from core.interfaces.env_api import EVAL_SEED_START, SCENARIO_SEED_KEY, TRAIN_SEED_RANGE

CFG = {
    "seed": 0,
    "env": {},
    "render": {"image_size": 224},
    "instructions": {"randomize": False},
    "demos": {
        "experts": ["astar"],
        "splits": {"train": 3, "val": 2, "test": 2},
        "only_successful": True,
        "shard_size": 8,
    },
    "eval": {
        "episodes": 4,
        "recovery_episodes": 2,
        "intervention_step": 2,
        "qa_samples": 3,
        "agents": [
            {"name": "mock", "backend": "mock"},
            {"name": "astar", "backend": "astar"},
            {
                "name": "openvla_ft",
                "backend": "openvla",
                "action_mode": "tokens",
                "adapter_path": "does/not/exist",
            },
        ],
    },
    "openvla": {"model_path": "openvla/openvla-7b"},
    "qa": {"backend": "mock"},
}


def test_backends_registered():
    assert {"mock", "astar", "masked_ppo", "openvla"} <= set(registered_backends())


def test_mock_policy_episode_end_to_end():
    role = RobotRole()
    ctl = HCIController(role, make_policy({"backend": "mock"}, role=role))
    wins = 0
    for i in range(20):
        ctl.reset(EVAL_SEED_START + i)
        ctl.run()
        assert ctl.done and all(r.source == "policy" for r in ctl.records)
        wins += ctl.success
    assert wins >= 15


def test_astar_plans_are_executable():
    env = RobotGridEnv()
    for i in range(20):
        env.reset(options={SCENARIO_SEED_KEY: EVAL_SEED_START + i})
        for a in plan(env):
            _, _, terminated, _, info = env.step(a)
        assert env.pos == env.goal and info["is_success"]


def test_splits_are_disjoint():
    train, val, test = (set(split_seeds(s, 100)) for s in ("train", "val", "test"))
    assert not (train & val or train & test or val & test)
    assert all(s in TRAIN_SEED_RANGE for s in train)
    assert all(s not in TRAIN_SEED_RANGE for s in val | test)


def test_demo_generation_and_rlds_conversion(tmp_path):
    cfg = {**CFG, "demos": {**CFG["demos"], "out_dir": str(tmp_path / "demos")}}
    meta = generate(cfg)
    train = load_split(tmp_path / "demos", "train")
    n = len(train["actions"])
    assert n == meta["splits"]["train"]["steps"] > 0
    assert train["images"].shape == (n, 224, 224, 3) and train["legal_masks"].shape == (n, 17)
    assert train["legal_masks"][np.arange(n), train["actions"]].all()  # expert acts legally
    assert set(train["scenario_seed"]) <= set(split_seeds("train", 3))
    test = load_split(tmp_path / "demos", "test")
    assert set(test["scenario_seed"]) <= set(split_seeds("test", 2))
    n_eps = convert(tmp_path / "demos", tmp_path / "rlds")
    assert n_eps == meta["splits"]["train"]["episodes"] + meta["splits"]["val"]["episodes"]
    ep = np.load(next((tmp_path / "rlds" / "train").glob("*.npy")), allow_pickle=True)
    assert ep[0]["is_first"] and ep[-1]["is_last"] and ep[0]["action"].shape == (1,)


def test_eval_writes_results_and_skips_unavailable_openvla(tmp_path):
    out = evaluate(CFG, out_dir=tmp_path / "eval")
    results = json.loads((out / "results.json").read_text(encoding="utf-8"))
    assert results["results"]["astar"]["standard"]["success_rate"] == 1.0
    assert "openvla_ft" in results["skipped"]  # no weights download in tests
    assert {"goal_change", "instruction_change"} & set(results["results"]["mock"])
    assert (out / "episodes.csv").exists() and (out / "summary.md").exists()
    assert len((out / "qa_samples.jsonl").read_text(encoding="utf-8").splitlines()) == 3
