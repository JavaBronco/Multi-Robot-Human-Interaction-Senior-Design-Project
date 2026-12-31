"""Evaluate rover teams on human-given missions (held-out maps).

Every mission is given as the *text* a human would type, so the command parser, task
allocation, the per-rover policies and the team controller are all exercised together.

Missions:
    survey      visit 5 random sites (the rovers split them)
    spread      every rover to its own sector
    regroup     everyone gathers near a random cell
    retask      survey, then after 4 steps the human says "regroup at X" (recovery)
    breakdown   survey, and rover 0 breaks down after 3 steps (teammates take over its sites)

``--allocation everyone`` is the no-coordination baseline (every rover heads to every site).

    python -m apps.robot_sim3d.eval_missions --agents astar masked_ppo log_rules --episodes 100
"""

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from apps.robot_grid.rules import BIG_ROCK
from apps.robot_sim3d.env import shortest_cost_path_exists
from apps.robot_sim3d.mission import RoverTeamRole, make_agent_policy
from core.hci.team import TeamHCIController
from core.interfaces.env_api import EVAL_SEED_START
from core.run_logger import RUNS_ROOT

MISSIONS = ("survey", "spread", "regroup", "retask", "breakdown")


def random_cells(role: RoverTeamRole, rng: np.random.Generator, k: int) -> list[tuple[int, int]]:
    """k distinct free cells, not under a rover, reachable by at least one rover."""
    env = role.env
    taken = {r.pos for r in env.robots}
    free = [tuple(map(int, c)) for c in np.argwhere(env.terrain.types != BIG_ROCK)]
    out: list[tuple[int, int]] = []
    for idx in rng.permutation(len(free)):
        c = free[idx]
        if c in taken or c in out:
            continue
        if any(shortest_cost_path_exists(env.rules, env.terrain, r.pos, c) for r in env.robots):
            out.append(c)
        if len(out) == k:
            break
    return out


def as_text(cells: list[tuple[int, int]]) -> str:
    return ", ".join(f"{r} {c}" for r, c in cells)


def run_episode(ctl: TeamHCIController, mission: str, seed: int, sites: int = 5) -> dict[str, Any]:
    role: RoverTeamRole = ctl.role  # type: ignore[assignment]
    ctl.reset(seed)
    rng = np.random.default_rng(seed)
    if mission in ("survey", "retask", "breakdown"):
        cmd = "survey " + as_text(random_cells(role, rng, sites))
    elif mission == "spread":
        cmd = "spread out"
    else:
        cmd = "regroup at " + as_text(random_cells(role, rng, 1))
    resp = ctl.command(cmd)
    if not resp.ok:
        return {"mission": mission, "seed": seed, "ok": False, "error": resp.message}

    retask_at = 4 if mission == "retask" else None
    breakdown_at = 3 if mission == "breakdown" else None
    retask_step, illegal, steps_after = None, 0, None
    energy0 = sum(r.energy for r in role.env.robots)
    t0 = time.perf_counter()
    while not ctl.episode_over and not ctl.mission_complete:
        n = len(ctl.records)
        if retask_at is not None and n == retask_at:
            cell = random_cells(role, rng, 1)
            ctl.command("regroup at " + as_text(cell))
            retask_step = n
        if breakdown_at is not None and n == breakdown_at:
            energy0 -= max(role.env.robots[0].energy, 0)  # not "used": it broke down
            role.env.robots[0].energy = 0.0  # it stops at the end of the next step
        if not any(not role.is_idle(i) for i in role.active_agents()):
            break
        rec = ctl.tick()
        if rec is None:
            break
        illegal += rec.illegal_attempts
    steps = len(ctl.records)
    if retask_step is not None:
        steps_after = steps - retask_step
    visits = [i for _, i in role.visited]
    per_robot = [visits.count(i) for i in range(role.n_agents)]
    return {
        "mission": mission,
        "seed": seed,
        "ok": True,
        "success": bool(ctl.mission_complete),
        "team_steps": steps,
        "steps_after_retask": steps_after,
        "energy_used": float(energy0 - sum(max(r.energy, 0) for r in role.env.robots)),
        "illegal_attempts_per_step": illegal / max(steps, 1),
        "site_balance": (max(per_robot) - min(per_robot)) if visits else 0,
        "rovers_stopped": sum(r.done for r in role.env.robots),
        "ms_per_step": 1000 * (time.perf_counter() - t0) / max(steps, 1),
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ok = [r for r in rows if r["ok"]]
    out: dict[str, Any] = {"episodes": len(rows), "rejected": len(rows) - len(ok)}
    for k in (
        "success",
        "team_steps",
        "steps_after_retask",
        "energy_used",
        "illegal_attempts_per_step",
        "site_balance",
        "ms_per_step",
    ):
        vals = [r[k] for r in ok if r.get(k) is not None]
        if vals:
            out[k] = float(np.mean(vals))
    succ = [r["team_steps"] for r in ok if r["success"]]
    if succ:
        out["team_steps_when_successful"] = float(np.mean(succ))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--agents", nargs="+", default=["astar", "masked_ppo", "log_rules", "mock"])
    ap.add_argument("--missions", nargs="+", default=list(MISSIONS), choices=MISSIONS)
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--n-robots", type=int, default=3)
    ap.add_argument("--allocation", default="balanced", choices=("balanced", "everyone"))
    ap.add_argument("--physics", action="store_true", help="run MuJoCo for every move (slow)")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    out = args.out or RUNS_ROOT / f"mission_eval_{time.strftime('%Y%m%d-%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict[str, Any]] = {}
    all_rows: list[dict[str, Any]] = []
    for agent in args.agents:
        role = RoverTeamRole(
            env_cfg={"n_robots": args.n_robots, "physics": args.physics},
            allocation=args.allocation,
        )
        try:
            ctl = TeamHCIController(
                role, lambda i, a=agent, r=role: make_agent_policy({"backend": a}, r, i)
            )
        except (FileNotFoundError, ImportError, OSError) as e:
            print(f"skipping {agent}: {e}")
            continue
        results[agent] = {}
        for mission in args.missions:
            rows = [run_episode(ctl, mission, EVAL_SEED_START + s) for s in range(args.episodes)]
            for r in rows:
                r["agent"] = agent
            all_rows += rows
            results[agent][mission] = summarize(rows)
            m = results[agent][mission]
            print(
                f"{agent:11s} {mission:9s} success {m.get('success', 0):.3f}  "
                f"steps {m.get('team_steps', 0):5.1f}  energy {m.get('energy_used', 0):6.1f}"
                + (
                    f"  after-retask {m['steps_after_retask']:.1f}"
                    if "steps_after_retask" in m
                    else ""
                )
            )

    (out / "results.json").write_text(
        json.dumps({"args": vars(args), "results": results}, indent=2, default=str),
        encoding="utf-8",
    )
    with open(out / "episodes.csv", "w", newline="", encoding="utf-8") as f:
        keys = sorted({k for r in all_rows for k in r})
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(all_rows)
    lines = [
        f"# Mission evaluation ({args.n_robots} rovers, allocation={args.allocation}, "
        f"physics={args.physics}, {args.episodes} held-out maps per mission)",
        "",
        "| agent | mission | success | team steps | energy | steps after retask | illegal/step |",
        "|---|---|---|---|---|---|---|",
    ]
    for agent, per in results.items():
        for mission, m in per.items():
            after = f"{m['steps_after_retask']:.1f}" if "steps_after_retask" in m else ""
            lines.append(
                f"| {agent} | {mission} | {m.get('success', 0):.3f} | "
                f"{m.get('team_steps', 0):.1f} | {m.get('energy_used', 0):.1f} | {after} | "
                f"{m.get('illegal_attempts_per_step', 0):.3f} |"
            )
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
