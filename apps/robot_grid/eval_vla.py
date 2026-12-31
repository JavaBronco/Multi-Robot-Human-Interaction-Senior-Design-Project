"""Compare masked PPO, A*, mock, zero-shot and fine-tuned OpenVLA on held-out test seeds.

``python -m apps.robot_grid.eval_vla --config configs/robot_vla.yaml [--agents masked_ppo mock]
[--episodes 100] [--qa mock] [--allow-download]``

Every episode runs through ``HCIController`` so latency, masking and interventions are measured
the same way for all backends. Agents that can't be built (no GPU, no adapter, weights not
cached, transformers missing) are skipped and listed in the summary. Models are never
downloaded unless ``--allow-download`` is given.

Writes ``<eval.out_dir>_<timestamp>/``:
    episodes.csv      one row per (agent, test, seed)
    results.json      aggregated metrics per agent
    summary.md        tables
    qa_samples.jsonl  + qa_review.md: answers to grade by hand for groundedness
"""

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

import apps.robot_grid.policies  # noqa: F401  (registers backends)
from apps.robot_grid.expert import plan
from apps.robot_grid.instructions import compass_direction, terrain_types
from apps.robot_grid.role import RobotRole, make_role
from apps.robot_grid.rules import BIG_ROCK
from apps.robot_grid.vla.splits import split_seeds
from core.embodied.agent_policy import make_policy
from core.embodied.types import Instruction, Intervention, InterventionKind, Question
from core.hci.controller import HCIController
from core.hci.qa import make_qa
from core.utils.config import load_config

QA_QUESTIONS = (
    "What do you see?",
    "Why did you do that?",
    "How much energy is left?",
    "Where is the goal?",
    "Why did you climb instead of walking around?",
)
# Errors that mean "this backend can't run here" rather than a bug.
UNAVAILABLE = (ImportError, OSError, RuntimeError, FileNotFoundError, SystemExit)


def agent_configs(
    cfg: dict[str, Any], names: list[str] | None, allow_download: bool = False
) -> list[dict[str, Any]]:
    out = []
    for a in cfg["eval"]["agents"]:
        if names and a["name"] not in names:
            continue
        a = dict(a)
        if a["backend"] == "openvla":
            a = {**cfg.get("openvla", {}), **a}
            a["local_files_only"] = not allow_download
        out.append(a)
    return out


def episode_metrics(ctl: HCIController, seed: int, test: str) -> dict[str, Any]:
    recs = ctl.records
    pol = [r for r in recs if r.source == "policy"]
    lat = [r.latency_ms for r in pol]
    return {
        "test": test,
        "seed": seed,
        "success": int(ctl.success),
        "steps": len(recs),
        "energy_used": sum(r.info.get("energy_used", 0.0) for r in recs),
        "damage": sum(r.info.get("damage", 0.0) for r in recs),
        "return": sum(r.reward for r in recs),
        "illegal_attempts": sum(r.illegal_attempt for r in pol),
        "clamped": sum(r.clamped for r in pol),
        "policy_steps": len(pol),
        "latency_ms_mean": float(np.mean(lat)) if lat else 0.0,
        "latency_ms_p95": float(np.percentile(lat, 95)) if lat else 0.0,
    }


def new_goal_for(role: RobotRole, seed: int) -> tuple[int, int] | None:
    """Deterministic reachable cell >= 3 steps from the robot, different from the old goal."""
    env, rng = role.env, np.random.default_rng(seed)
    cells = [(int(r), int(c)) for r, c in np.argwhere(terrain_types(env) != BIG_ROCK)]
    rng.shuffle(cells)
    old_goal = env.goal
    try:
        for cell in cells:
            if cell == old_goal or abs(cell[0] - env.pos[0]) + abs(cell[1] - env.pos[1]) < 3:
                continue
            env.goal = cell
            if plan(env):
                return cell
        return None
    finally:
        env.goal = old_goal


def run_agent(
    cfg: dict[str, Any], acfg: dict[str, Any], role: RobotRole, seeds: list[int], n_recovery: int
) -> list[dict[str, Any]]:
    pcfg = {k: v for k, v in acfg.items() if k != "name"}
    ctl = HCIController(role, make_policy(pcfg, role=role), make_qa({"backend": "mock"}))
    k = cfg["eval"].get("intervention_step", 3)
    rows = []
    for seed in seeds:  # plain episodes
        ctl.reset(seed)
        ctl.run()
        rows.append(episode_metrics(ctl, seed, "standard"))
    for seed in seeds[:n_recovery]:  # goal moved mid-episode
        ctl.reset(seed)
        ctl.run(k)
        goal = None if ctl.done else new_goal_for(role, seed)
        if goal is None:
            continue
        ctl.submit(Intervention(InterventionKind.SET_GOAL, goal=goal))
        optimal, before = len(plan(role.env)), len(ctl.records)
        ctl.run()
        row = episode_metrics(ctl, seed, "goal_change")
        row["steps_after_change"] = len(ctl.records) - before
        row["astar_steps_after_change"] = optimal
        rows.append(row)
    for seed in seeds[:n_recovery]:  # instruction rephrased mid-episode (same goal)
        ctl.reset(seed)
        ctl.run(k)
        if ctl.done:
            continue
        direction = compass_direction(ctl.obs.status["goal_drow"], ctl.obs.status["goal_dcol"])
        ctl.submit(Instruction(f"Change of plan: head {direction} and reach the target carefully."))
        ctl.run()
        rows.append(episode_metrics(ctl, seed, "instruction_change"))
    return rows


def qa_samples(
    role: RobotRole, qa_cfg: dict[str, Any], seeds: list[int], n: int
) -> list[dict[str, Any]]:
    """Ask fixed questions at random points of A* episodes; answers are graded by hand."""
    ctl = HCIController(role, make_policy({"backend": "astar"}, role=role), make_qa(qa_cfg))
    out, rng = [], np.random.default_rng(0)
    for i in range(n):
        seed = seeds[i % len(seeds)]
        ctl.reset(seed)
        ctl.run(int(rng.integers(1, 4)))
        question = QA_QUESTIONS[i % len(QA_QUESTIONS)]
        ctl.submit(Question(question))
        out.append({**ctl.qa_log[-1], "seed": seed, "grounded": None})
    return out


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    res: dict[str, Any] = {}
    for test in sorted({r["test"] for r in rows}):
        rs = [r for r in rows if r["test"] == test]
        succ = [r for r in rs if r["success"]]
        pol_steps = sum(r["policy_steps"] for r in rs) or 1
        m = {
            "episodes": len(rs),
            "success_rate": float(np.mean([r["success"] for r in rs])),
            "steps_to_goal": float(np.mean([r["steps"] for r in succ])) if succ else None,
            "energy_used": float(np.mean([r["energy_used"] for r in rs])),
            "damage": float(np.mean([r["damage"] for r in rs])),
            "return": float(np.mean([r["return"] for r in rs])),
            "illegal_attempt_rate": sum(r["illegal_attempts"] for r in rs) / pol_steps,
            "clamp_rate": sum(r["clamped"] for r in rs) / pol_steps,
            "latency_ms_mean": float(np.mean([r["latency_ms_mean"] for r in rs])),
            "latency_ms_p95": float(np.max([r["latency_ms_p95"] for r in rs])),
        }
        if test == "goal_change":
            # A* minimises energy + damage, not steps, so this can be negative.
            m["steps_vs_astar_after_change"] = (
                float(
                    np.mean([r["steps_after_change"] - r["astar_steps_after_change"] for r in succ])
                )
                if succ
                else None
            )
        res[test] = m
    return res


def fmt(v: Any) -> str:
    return "-" if v is None else f"{v:.3f}" if isinstance(v, float) else str(v)


def write_summary(
    path: Path,
    results: dict[str, Any],
    skipped: dict[str, str],
    qa: list[dict[str, Any]],
    seeds: list[int],
) -> None:
    lines = [
        "# Robot VLA evaluation",
        "",
        f"{len(seeds)} held-out test seeds ({seeds[0]}..{seeds[-1]}), never used in "
        "training. Recovery tests use the first `recovery_episodes` of them.",
        "",
    ]
    for test in ("standard", "goal_change", "instruction_change"):
        extra = test == "goal_change"
        lines += [
            f"## {test}",
            "",
            "| agent | success | steps to goal | energy | damage | illegal attempts/step "
            "| clamp rate | latency ms (mean / p95) |"
            + (" steps vs A* after change |" if extra else ""),
            "|---|---|---|---|---|---|---|---|" + ("---|" if extra else ""),
        ]
        for agent, res in results.items():
            m = res.get(test)
            if not m:
                continue
            row = (
                f"| {agent} | {fmt(m['success_rate'])} | {fmt(m['steps_to_goal'])} | "
                f"{fmt(m['energy_used'])} | {fmt(m['damage'])} | "
                f"{fmt(m['illegal_attempt_rate'])} | {fmt(m['clamp_rate'])} | "
                f"{m['latency_ms_mean']:.2f} / {m['latency_ms_p95']:.2f} |"
            )
            if extra:
                row += f" {fmt(m.get('steps_vs_astar_after_change'))} |"
            lines.append(row)
        lines.append("")
    if skipped:
        lines += ["## Skipped", ""] + [f"- **{a}**: {why}" for a, why in skipped.items()] + [""]
    if qa:
        lines += [
            "## Q&A sample",
            "",
            f"{len(qa)} answers from `{qa[0]['backend']}`; grade them in `qa_review.md`.",
            "",
        ]
    path.write_text("\n".join(lines), encoding="utf-8")


def write_qa_review(path: Path, qa: list[dict[str, Any]]) -> None:
    lines = [
        "# Q&A review",
        "",
        "Mark each answer Y if it agrees with the ground truth, else N.",
        "",
        "| # | seed | step | question | answer | ground truth | grounded? |",
        "|---|---|---|---|---|---|---|",
    ]
    for i, s in enumerate(qa):
        truth = (
            f"energy {100 * s['status']['energy']:.0f}%, pos {s['facts']['position']}, "
            f"goal {s['facts']['goal']} ({s['status']['goal_direction']}), "
            f"last action {s['last_action']}, sees {s['facts']['visible_terrain']}"
        )
        answer = s["answer"].replace("|", "/").replace("\n", " ")
        lines.append(
            f"| {i} | {s['seed']} | {s['step']} | {s['question']} | {answer} | {truth} | |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def evaluate(
    cfg: dict[str, Any],
    agents: list[str] | None = None,
    episodes: int | None = None,
    qa_backend: str | None = None,
    out_dir: Path | None = None,
    allow_download: bool = False,
) -> Path:
    ecfg = cfg["eval"]
    seeds = split_seeds("test", episodes or ecfg.get("episodes", 200))
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = out_dir or Path(f"{ecfg.get('out_dir', 'runs/vla_eval')}_{stamp}")
    out.mkdir(parents=True, exist_ok=True)
    role = make_role(cfg)
    n_recovery = min(len(seeds), ecfg.get("recovery_episodes", 50))
    results: dict[str, Any] = {}
    skipped: dict[str, str] = {}
    all_rows: list[dict[str, Any]] = []
    for acfg in agent_configs(cfg, agents, allow_download):
        name = acfg["name"]
        try:
            rows = run_agent(cfg, acfg, role, seeds, n_recovery)
        except UNAVAILABLE as e:
            skipped[name] = f"{type(e).__name__}: {str(e).strip().splitlines()[0][:200]}"
            print(f"skipping {name}: {skipped[name]}")
            continue
        for r in rows:
            r["agent"] = name
        all_rows += rows
        results[name] = aggregate(rows)
        print(f"{name}: success {results[name]['standard']['success_rate']:.3f}")

    qa_cfg = {"backend": qa_backend} if qa_backend else dict(cfg.get("qa", {"backend": "mock"}))
    if qa_cfg.get("backend") == "local_vlm":
        qa_cfg["local_files_only"] = not allow_download
    try:
        qa = qa_samples(role, qa_cfg, seeds, ecfg.get("qa_samples", 20))
    except UNAVAILABLE as e:
        skipped[f"qa:{qa_cfg['backend']}"] = (
            f"{type(e).__name__}: {str(e).strip()[:200]} (fell back to mock)"
        )
        qa = qa_samples(role, {"backend": "mock"}, seeds, ecfg.get("qa_samples", 20))

    if all_rows:
        keys = list(dict.fromkeys(k for r in all_rows for k in r))
        with open(out / "episodes.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, keys)
            writer.writeheader()
            writer.writerows(all_rows)
    with open(out / "results.json", "w", encoding="utf-8") as f:
        json.dump(
            {"test_seeds": [seeds[0], seeds[-1]], "results": results, "skipped": skipped},
            f,
            indent=2,
        )
    with open(out / "qa_samples.jsonl", "w", encoding="utf-8") as f:
        for s in qa:
            f.write(json.dumps(s, default=str) + "\n")
    write_qa_review(out / "qa_review.md", qa)
    write_summary(out / "summary.md", results, skipped, qa, seeds)
    print(f"results in {out}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", nargs="*", default=[])
    parser.add_argument("--agents", nargs="*", default=None)
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--qa", default=None, help="override the Q&A backend (e.g. mock)")
    parser.add_argument(
        "--allow-download",
        action="store_true",
        help="let OpenVLA / the Q&A VLM download weights if not cached",
    )
    args = parser.parse_args()
    evaluate(
        load_config(args.config, args.set),
        args.agents,
        args.episodes,
        args.qa,
        allow_download=args.allow_download,
    )


if __name__ == "__main__":
    main()
