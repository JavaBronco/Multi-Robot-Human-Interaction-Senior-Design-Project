"""One report for one policy on *both* tasks: how well does a single model handle both?

For every policy (one instance serves every rover and every battle):

1. **Offline agreement** on held-out decision records (``--records``): how often it picks the
   expert's action (A* for rovers, the cartridge NPC AI for battles), per task. Cheap and
   deterministic; works for any model that reads the action log and/or image.
2. **Rover missions** (held-out maps): mission success, team steps, energy, for survey / spread /
   regroup / retask / breakdown, with the human command given as text.
3. **Battles** (held-out trainers, mirror match vs the cartridge NPC AI, needs the Showdown
   server): win rate. 0.5 = as good as the cartridge AI with the same team.

Any part can be skipped (``--episodes 0``, ``--battles 0``, no ``--records``); a missing server
is reported, not fatal.

    python -m apps.joint.eval_joint --policies joint_random joint_rules --records data/joint
    python -m apps.joint.eval_joint --policies joint_llm --policy-cfg '{"model": "..."}'
"""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from core.embodied.agent_policy import AgentPolicy, check_decision, make_policy
from core.embodied.records import load_image, read_records, record_observation
from core.interfaces.env_api import EVAL_SEED_START
from core.run_logger import RUNS_ROOT


def build(name: str, cfg: dict[str, Any] | None = None) -> AgentPolicy:
    import apps.joint.minivla  # noqa: F401
    import apps.joint.openvla  # noqa: F401
    import apps.joint.policies  # noqa: F401  (register backends)
    import apps.robot_grid.policies  # noqa: F401

    return make_policy({"backend": name, **(cfg or {})})


# ------------------------------------------------------------------ 1. offline agreement


def offline_agreement(
    policy: AgentPolicy,
    records_dir: str | Path,
    split: str = "test",
    max_per_task: int | None = None,
    with_images: bool = False,
) -> dict[str, dict[str, float]]:
    per: dict[str, list[dict[str, float]]] = defaultdict(list)
    for rec in read_records(records_dir, split=split):
        if max_per_task and len(per[rec.embodiment]) >= max_per_task:
            continue
        img = load_image(records_dir, rec) if with_images else None
        obs = record_observation(rec, img)
        mask = rec.legal_mask()
        t0 = time.perf_counter()
        d = policy.act(obs, mask)
        ms = d.info.get("latency_ms", 1000 * (time.perf_counter() - t0))
        check_decision(d, mask)
        per[rec.embodiment].append(
            {
                "agree": float(d.action == rec.action),
                "illegal": float(d.illegal_attempt),
                "chance": 1.0 / len(rec.candidates),
                "ms": ms,
            }
        )
    return {
        task: {
            "decisions": len(rows),
            "agreement": float(np.mean([r["agree"] for r in rows])),
            "chance": float(np.mean([r["chance"] for r in rows])),
            "illegal_attempts": float(np.mean([r["illegal"] for r in rows])),
            "ms_per_decision": float(np.mean([r["ms"] for r in rows])),
        }
        for task, rows in per.items()
    }


# ------------------------------------------------------------------ 2. rover missions


def rover_missions(
    policy: AgentPolicy, episodes: int, missions: tuple[str, ...]
) -> dict[str, dict[str, Any]]:
    from apps.robot_sim3d.eval_missions import run_episode, summarize
    from apps.robot_sim3d.mission import RoverTeamRole
    from core.hci.team import TeamHCIController

    role = RoverTeamRole()
    ctl = TeamHCIController(role, lambda i: policy)  # one model drives every rover
    return {
        m: summarize([run_episode(ctl, m, EVAL_SEED_START + s) for s in range(episodes)])
        for m in missions
    }


# ------------------------------------------------------------------ 3. battles


def battles(
    policy: AgentPolicy,
    n: int,
    split: str = "test",
    use_image: bool = True,
    port: int = 8000,
    use_memory: bool = False,
) -> dict[str, Any]:
    import socket

    try:
        socket.create_connection(("127.0.0.1", port), timeout=1).close()
    except OSError:
        return {"skipped": f"no Showdown server on port {port}"}
    from apps.pokemon_battle.battles import run, summarize
    from apps.pokemon_battle.players import PolicyPlayer

    player = PolicyPlayer.bound(policy, use_image=use_image, use_memory=use_memory)
    out = summarize(run(player, split, n, port=port))
    st = player.stats
    out.update(
        decisions=st.decisions,
        illegal_attempts=st.illegal_attempts / max(st.decisions, 1),
        ms_per_decision=float(np.mean(st.latency_ms)) if st.latency_ms else 0.0,
        fallback_prompts=st.fallback,
        outcomes=dict(st.outcomes),
        options_removed_by_memory=st.removed,
    )
    return out


# ------------------------------------------------------------------ report


def report_md(results: dict[str, Any], args: argparse.Namespace) -> str:
    lines = [f"# Joint evaluation ({time.strftime('%Y-%m-%d %H:%M')})", ""]
    if args.records:
        lines += [
            f"## Offline agreement with the experts ({args.split} records)",
            "",
            "| policy | task | decisions | agreement | chance | illegal attempts | ms |",
            "|---|---|---|---|---|---|---|",
        ]
        for p, r in results.items():
            for task, m in r.get("offline", {}).items():
                lines.append(
                    f"| {p} | {task} | {m['decisions']} | {m['agreement']:.3f} | "
                    f"{m['chance']:.3f} | {m['illegal_attempts']:.3f} | "
                    f"{m['ms_per_decision']:.1f} |"
                )
        lines.append("")
    if args.episodes:
        lines += [
            f"## Rover missions ({args.episodes} held-out maps each, 3 rovers)",
            "",
            "| policy | " + " | ".join(args.missions) + " |",
            "|---|" + "---|" * len(args.missions),
        ]
        for p, r in results.items():
            ms = r.get("rover", {})
            lines.append(
                f"| {p} | "
                + " | ".join(
                    f"{ms[m].get('success', 0):.2f} ({ms[m].get('team_steps', 0):.0f} steps)"
                    for m in args.missions
                    if m in ms
                )
                + " |"
            )
        lines.append("")
    if args.battles:
        lines += [
            f"## Battles vs the cartridge NPC AI ({args.battles} per policy, held-out trainers, "
            "mirror teams)",
            "",
            "| policy | win rate | turns | trainers | illegal attempts | ms/decision |",
            "|---|---|---|---|---|---|",
        ]
        for p, r in results.items():
            b = r.get("battles", {})
            if "skipped" in b:
                lines.append(f"| {p} | skipped: {b['skipped']} | | | | |")
            elif b:
                lines.append(
                    f"| {p} | {b['win_rate']:.3f} | {b['mean_turns']:.1f} | {b['trainers']} | "
                    f"{b['illegal_attempts']:.3f} | {b['ms_per_decision']:.1f} |"
                )
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--policies", nargs="+", default=["joint_random", "joint_rules"])
    ap.add_argument("--policy-cfg", default="{}", help="JSON options for every policy")
    ap.add_argument("--records", default=None, help="decision-record directory (offline part)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--max-records", type=int, default=None, help="per task")
    ap.add_argument("--images", action="store_true", help="pass record images to the policy")
    ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument(
        "--missions", nargs="+", default=["survey", "spread", "regroup", "retask", "breakdown"]
    )
    ap.add_argument("--battles", type=int, default=30)
    ap.add_argument("--memory", action="store_true", help="battles: use the shared memory")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    cfg = json.loads(args.policy_cfg)
    results: dict[str, Any] = {}
    for name in args.policies:
        policy = build(name, cfg)
        r: dict[str, Any] = {}
        if args.records:
            r["offline"] = offline_agreement(
                policy, args.records, args.split, args.max_records, args.images
            )
            print(name, "offline", json.dumps(r["offline"]))
        if args.episodes:
            r["rover"] = rover_missions(policy, args.episodes, tuple(args.missions))
            print(name, "rover", {m: round(v.get("success", 0), 3) for m, v in r["rover"].items()})
        if args.battles:
            r["battles"] = battles(
                policy, args.battles, port=args.port, use_memory=args.memory
            )
            print(name, "battles", r["battles"])
        results[name] = r

    out = args.out or RUNS_ROOT / f"joint_eval_{time.strftime('%Y%m%d-%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(
        json.dumps({"args": vars(args), "results": results}, indent=2, default=str),
        encoding="utf-8",
    )
    (out / "summary.md").write_text(report_md(results, args), encoding="utf-8")
    print(f"\nwrote {out}/summary.md")


if __name__ == "__main__":
    main()
