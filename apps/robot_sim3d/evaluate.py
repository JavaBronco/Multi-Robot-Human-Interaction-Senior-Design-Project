"""Evaluate Phase 2 (one rover) and Phase 3 (team) agents on held-out 3D maps.

    python -m apps.robot_sim3d.evaluate                       # physics on, 200 + 100 seeds
    python -m apps.robot_sim3d.evaluate --episodes 50 --no-physics

Agents (all chosen through ``core.embodied.make_policy``):
  astar      full-map planner; on a team it replans every step with teammates as obstacles
  log_rules  text only: reads nothing but the action log
  masked_ppo PPO trained on one robot (configs/robot_sim3d.yaml); on a team every robot runs
             the same weights (decentralized execution)
  random     uniform over legal actions
"""

import argparse
import json
import time
from collections import deque
from typing import Any

import numpy as np

import apps.robot_grid.policies  # noqa: F401  (registers backends)
from apps.robot_grid.rules import ACTION_NAMES
from apps.robot_sim3d.multi import MultiRobotSim3DEnv, agent_observation
from apps.robot_sim3d.role import Sim3DRole
from core.embodied.agent_policy import check_decision, make_policy
from core.embodied.types import Decision
from core.interfaces.env_api import EVAL_SEED_START
from core.run_logger import RUNS_ROOT


class RandomLegal:
    name = "random"

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)

    def reset(self) -> None:
        pass

    def act(self, obs, legal_mask) -> Decision:
        return Decision(int(self.rng.choice(np.flatnonzero(legal_mask))))


def make_agent(name: str, role_or_env: Any = None, robot: int | None = None):
    if name == "random":
        return RandomLegal()
    if name == "masked_ppo":
        return make_policy({"backend": "masked_ppo", "run_prefix": "robot_sim3d"})
    if name == "astar" and robot is not None:  # team: plan on this robot's view each step
        return None
    return make_policy({"backend": name}, role=role_or_env)


def eval_single(agent_name: str, episodes: int, physics: bool) -> dict[str, Any]:
    role = Sim3DRole(env_cfg={"physics": physics})
    policy = make_agent(agent_name, role)
    rows = []
    for s in range(episodes):
        obs = role.reset(scenario_seed=EVAL_SEED_START + s)
        policy.reset()
        energy = damage = 0.0
        mismatch = illegal_attempts = 0
        while True:
            mask = role.legal_mask()
            d = policy.act(obs, mask)
            check_decision(d, mask)
            illegal_attempts += d.illegal_attempt
            res = role.step(d.action)
            obs = res.obs
            energy += res.info["energy_used"]
            damage += res.info["damage"]
            mismatch += res.info.get("physics_mismatch", False)
            if res.done:
                break
        rows.append(
            dict(
                success=res.success,
                steps=role.env.steps,
                energy=energy,
                damage=damage,
                mismatch=mismatch,
                illegal_attempts=illegal_attempts,
            )
        )
    return summarize(rows)


def eval_team(agent_name: str, episodes: int, physics: bool, n_robots: int) -> dict[str, Any]:
    from apps.robot_grid.expert import AStarExpert

    env = MultiRobotSim3DEnv(n_robots=n_robots, physics=physics)
    policy = None if agent_name == "astar" else make_agent(agent_name)
    rows = []
    for s in range(episodes):
        obs, _ = env.reset(options={"scenario_seed": EVAL_SEED_START + s})
        hist = {a: deque(maxlen=3) for a in env.agents}
        blocked = mismatch = 0
        while env.agents:
            acts = {}
            for a in env.agents:
                i = env.idx(a)
                if policy is None:
                    acts[a] = AStarExpert(env.view(i)).next_action()
                else:
                    o = agent_observation(env, i, obs[a], tuple(hist[a]))
                    d = policy.act(o, obs[a]["action_mask"])
                    check_decision(d, obs[a]["action_mask"])
                    acts[a] = d.action
                hist[a].append(f"{ACTION_NAMES[acts[a]]} (ok)")
            obs, _, _, _, infos = env.step(acts)
            blocked += sum(i.get("blocked", False) for i in infos.values())
            mismatch += sum(i.get("physics_mismatch", False) for i in infos.values())
        rows.append(
            dict(
                team_success=all(r.success for r in env.robots),
                robot_success=float(np.mean([r.success for r in env.robots])),
                steps=env.steps,
                energy=float(sum(env.max_energy - r.energy for r in env.robots)),
                blocked=blocked,
                mismatch=mismatch,
            )
        )
    return summarize(rows)


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]} | {"episodes": len(rows)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--team-episodes", type=int, default=100)
    ap.add_argument("--robots", type=int, default=3)
    ap.add_argument("--no-physics", action="store_true")
    ap.add_argument("--agents", nargs="+", default=["astar", "log_rules", "masked_ppo", "random"])
    args = ap.parse_args()
    physics = not args.no_physics
    out = RUNS_ROOT / f"sim3d_eval_{time.strftime('%Y%m%d-%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {"single": {}, "team": {}}
    for a in args.agents:
        try:
            results["single"][a] = eval_single(a, args.episodes, physics)
            results["team"][a] = eval_team(a, args.team_episodes, physics, args.robots)
        except FileNotFoundError as e:
            print(f"skipping {a}: {e}")
        print(a, results["single"].get(a), results["team"].get(a))
    (out / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    lines = [
        f"# 3D sim evaluation (physics {'on' if physics else 'off'}, held-out seeds)",
        "",
        f"## Phase 2: one rover, {args.episodes} maps (10x10)",
        "",
        "| agent | success | steps | energy | damage | physics mismatches / ep |",
        "|---|---|---|---|---|---|",
    ]
    for a, r in results["single"].items():
        lines.append(
            f"| {a} | {r['success']:.3f} | {r['steps']:.1f} | {r['energy']:.1f} | "
            f"{r['damage']:.2f} | {r['mismatch']:.2f} |"
        )
    lines += [
        "",
        f"## Phase 3: team of {args.robots}, {args.team_episodes} maps (12x12)",
        "",
        "| agent | team success | robots at goal | steps | team energy | blocked moves / ep |",
        "|---|---|---|---|---|---|",
    ]
    for a, r in results["team"].items():
        lines.append(
            f"| {a} | {r['team_success']:.3f} | {r['robot_success']:.3f} | {r['steps']:.1f} | "
            f"{r['energy']:.1f} | {r['blocked']:.2f} |"
        )
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
