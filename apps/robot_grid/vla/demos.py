"""Roll out experts on many seeds and save (image, instruction, action, legal_mask, status).

``python -m apps.robot_grid.vla.demos --config configs/robot_vla.yaml``
(override sizes with e.g. ``--set demos.splits.train=50``)

Output: ``<out_dir>/<split>/shard_XXXX.npz`` with arrays

    images (N, 224, 224, 3) uint8   instructions (N,) str   actions (N,) int16
    legal_masks (N, 17) int8        status (N, S) float32   status_keys (S,) str
    episode (N,) int32              scenario_seed (N,) int64  expert (N,) str   step (N,) int16

plus ``<out_dir>/meta.json``. Train-split instructions use randomized templates for variety.
``rlds_convert.py`` turns these shards into the RLDS builder's per-episode format.
"""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

import apps.robot_grid.policies  # noqa: F401  (registers backends)
from apps.robot_grid.role import make_role
from apps.robot_grid.rules import ACTION_NAMES, N_ACTIONS
from apps.robot_grid.vla.splits import split_seeds
from core.embodied.agent_policy import make_policy
from core.utils.config import load_config

STATUS_KEYS = ("energy", "health", "goal_drow", "goal_dcol", "goal_distance", "steps")


def rollout(role, policy, scenario_seed: int) -> tuple[list[dict[str, Any]], bool]:
    obs = role.reset(scenario_seed)
    policy.reset()
    steps, done, success = [], False, False
    while not done:
        mask = role.legal_mask().copy()
        decision = policy.act(obs, mask)
        steps.append(
            {
                "image": obs.image,
                "instruction": obs.instruction,
                "action": decision.action,
                "legal_mask": mask,
                "status": [float(obs.status[k]) for k in STATUS_KEYS],
            }
        )
        result = role.step(decision.action)
        obs, done, success = result.obs, result.done, result.success
    return steps, success


class ShardWriter:
    def __init__(self, out_dir: Path, shard_size: int) -> None:
        self.out_dir, self.shard_size = out_dir, shard_size
        out_dir.mkdir(parents=True, exist_ok=True)
        self.buf: dict[str, list] = {}
        self.n_shards = self.n_steps = 0

    def add(self, step: dict[str, Any]) -> None:
        for k, v in step.items():
            self.buf.setdefault(k, []).append(v)
        self.n_steps += 1
        if len(self.buf["actions"]) >= self.shard_size:
            self.flush()

    def flush(self) -> None:
        if not self.buf:
            return
        arrays = {
            "images": np.stack(self.buf["images"]).astype(np.uint8),
            "instructions": np.array(self.buf["instructions"]),
            "actions": np.array(self.buf["actions"], dtype=np.int16),
            "legal_masks": np.stack(self.buf["legal_masks"]).astype(np.int8),
            "status": np.array(self.buf["status"], dtype=np.float32),
            "status_keys": np.array(STATUS_KEYS),
            "episode": np.array(self.buf["episode"], dtype=np.int32),
            "scenario_seed": np.array(self.buf["scenario_seed"], dtype=np.int64),
            "expert": np.array(self.buf["expert"]),
            "step": np.array(self.buf["step"], dtype=np.int16),
        }
        np.savez_compressed(self.out_dir / f"shard_{self.n_shards:04d}.npz", **arrays)
        self.n_shards += 1
        self.buf = {}


def generate(cfg: dict[str, Any]) -> dict[str, Any]:
    dcfg = cfg["demos"]
    out_root = Path(dcfg["out_dir"])
    meta: dict[str, Any] = {
        "action_names": list(ACTION_NAMES),
        "n_actions": N_ACTIONS,
        "status_keys": list(STATUS_KEYS),
        "experts": dcfg["experts"],
        "splits": {},
    }
    for split, n in dcfg["splits"].items():
        split_cfg = {
            **cfg,
            "instructions": {**cfg.get("instructions", {}), "randomize": split == "train"},
        }
        role = make_role(split_cfg)
        policies = {}
        for name in dcfg["experts"]:
            pcfg = {"backend": name}
            if name == "masked_ppo":
                pcfg["checkpoint"] = dcfg.get("ppo_checkpoint", "latest")
            policies[name] = make_policy(pcfg, role=role)
        writer = ShardWriter(out_root / split, dcfg.get("shard_size", 2000))
        stats = {name: {"episodes": 0, "successes": 0} for name in policies}
        episode = 0
        for seed in split_seeds(split, n):
            for name, policy in policies.items():
                steps, success = rollout(role, policy, seed)
                stats[name]["episodes"] += 1
                stats[name]["successes"] += int(success)
                if dcfg.get("only_successful", True) and not success:
                    continue
                for t, s in enumerate(steps):
                    writer.add(
                        {
                            "images": s["image"],
                            "instructions": s["instruction"],
                            "actions": s["action"],
                            "legal_masks": s["legal_mask"],
                            "status": s["status"],
                            "episode": episode,
                            "scenario_seed": seed,
                            "expert": name,
                            "step": t,
                        }
                    )
                episode += 1
        writer.flush()
        meta["splits"][split] = {
            "seeds": [split_seeds(split, n)[0], split_seeds(split, n)[-1]],
            "steps": writer.n_steps,
            "episodes": episode,
            "expert_stats": stats,
        }
        print(f"{split}: {episode} episodes, {writer.n_steps} steps, experts {stats}")
    with open(out_root / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return meta


def load_split(data_dir: str | Path, split: str) -> dict[str, np.ndarray]:
    """Concatenate all shards of one split into one dict of arrays."""
    shards = sorted(Path(data_dir, split).glob("shard_*.npz"))
    if not shards:
        raise FileNotFoundError(f"no shards in {Path(data_dir, split)}; run demos.py first")
    parts = [dict(np.load(p)) for p in shards]
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0] if k != "status_keys"}
    out["status_keys"] = parts[0]["status_keys"]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", nargs="*", default=[])
    args = parser.parse_args()
    generate(load_config(args.config, args.set))


if __name__ == "__main__":
    main()
