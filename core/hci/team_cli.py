"""Terminal frontend for directing a team of agents.

``python -m core.hci.team_cli --config configs/robot_team.yaml``

Plain sentences are team commands ("survey 2 3, 9 9, 4 10", "spread out", "regroup at 6 6",
"rover 1 go to 3 4"). Prefix ``@<n>`` to talk to one rover: ``@1 ? why did you wait``,
``@1 override wait``, ``@1 goal 3 4``.
"""

import argparse
import re
from pathlib import Path

from core.embodied.types import Intervention, InterventionKind, Question
from core.hci.build import load_object
from core.hci.qa import make_qa
from core.hci.team import TeamHCIController, TeamMockQA, TeamStepRecord
from core.interfaces.env_api import EVAL_SEED_START
from core.utils.config import load_config

HELP = """team commands (plain words):
  survey 2 3, 9 9, 4 10     visit every site; the rovers split them
  spread out                each rover takes a sector of the map
  regroup at 6 6            gather near a cell ('regroup' alone: near the team's centre)
  rover 1 go to 3 4         one rover; 'rovers 0 and 2 return', 'rover 2 stop', 'all stop'
control:
  n | step                  one team step        run [N]   until the mission is done
  pause | resume            show                 map       reset [seed]
  ? <question>              ask the team, e.g. '? how is the survey going'
one rover (prefix @<n>):
  @1 ? <question>           @1 override <action>     @1 goal <row> <col>
  help | quit"""

_AT = re.compile(r"^@(\d+)\s+(.*)$")


def print_record(rec: TeamStepRecord) -> None:
    acts = ", ".join(
        f"r{i} {a}" + (" [override]" if rec.sources[i] == "override" else "")
        for i, a in sorted(rec.actions.items())
        if rec.sources[i] != "idle"
    )
    print(f"  step {rec.step}: {acts or 'everyone waiting'}")
    for e in rec.events:
        print(f"    * {e}")
    if rec.mission_complete:
        print("  >> mission complete!")
    elif rec.episode_over:
        print("  >> episode over")


def ascii_map(role) -> str:
    env = role.env
    sites = set(getattr(role, "pending_sites", []))
    rows = []
    for r in range(env.height):
        line = []
        for c in range(env.width):
            ch = "#" if env.terrain.types[r, c] == 3 else "."
            if (r, c) in sites:
                ch = "*"
            for i, rb in enumerate(env.robots):
                if rb.pos == (r, c):
                    ch = str(i)
            line.append(ch)
        rows.append(f"  {r:2d} " + " ".join(line))
    header = "     " + " ".join(str(c % 10) for c in range(env.width))
    return header + "\n" + "\n".join(rows) + "\n  (digits: rovers, *: sites left, #: boulder)"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, default=EVAL_SEED_START)
    parser.add_argument("--set", nargs="*", default=[])
    parser.add_argument("--log", type=Path, default=Path("runs/hci/team_interventions.jsonl"))
    args = parser.parse_args()
    cfg = load_config(args.config, args.set)
    hci = cfg.get("hci", {})
    role = load_object(hci["team_role"])(cfg)
    make_agent_policy = load_object(hci["agent_policy"])
    qa_cfg = cfg.get("qa") or {"backend": "mock"}
    qa = TeamMockQA() if qa_cfg.get("backend") == "mock" else make_qa(qa_cfg)
    ctl = TeamHCIController(
        role,
        lambda i: make_agent_policy(cfg["policy"], role, i),
        qa,
        hci.get("history", 10),
        args.log,
    )
    ctl.reset(args.seed)
    print(
        f"{role.embodiment} | {role.n_agents} rovers | policy={ctl.policies[0].name} | "
        f"seed {args.seed}"
    )
    print(ascii_map(role))
    if cfg.get("mission"):
        print(" ", ctl.command(cfg["mission"]).message)
    print("type 'help' for commands")

    while True:
        try:
            line = input("team> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            line = "n"
        agent = None
        m = _AT.match(line)
        if m:
            agent, line = int(m.group(1)), m.group(2).strip()
            if not 0 <= agent < role.n_agents:
                print(f"  no rover {agent}")
                continue
        cmd, _, rest = line.partition(" ")
        cmd, rest = cmd.lower(), rest.strip()
        if cmd in ("quit", "exit", "q"):
            break
        if cmd == "help":
            print(HELP)
        elif cmd in ("n", "step"):
            ctl.submit(Intervention(InterventionKind.STEP))
            rec = ctl.tick()
            print_record(rec) if rec else print("  episode is over; 'reset' to start again")
        elif cmd == "run":
            ctl.submit(Intervention(InterventionKind.RESUME))
            recs = ctl.run(int(rest) if rest else None)
            for rec in recs:
                print_record(rec)
            if not recs:
                print("  nothing to do: give the team a command")
        elif cmd in ("pause", "resume"):
            print(" ", ctl.submit(Intervention(InterventionKind(cmd))).message)
        elif cmd in ("o", "override"):
            iv = Intervention(InterventionKind.OVERRIDE, action=rest)
            print(" ", ctl.submit(iv, agent).message)
        elif cmd == "goal":
            print(
                " ", ctl.submit(Intervention(InterventionKind.SET_GOAL, goal=rest), agent).message
            )
        elif cmd.startswith("?"):
            print(" ", ctl.submit(Question((cmd[1:] + " " + rest).strip()), agent).message)
        elif cmd == "show":
            for k, v in role.describe(agent).items():
                print(f"  {k}: {v}")
        elif cmd == "map":
            print(ascii_map(role))
        elif cmd == "reset":
            ctl.reset(int(rest) if rest else None)
            print(ascii_map(role))
        else:
            print(" ", ctl.command(line).message)


if __name__ == "__main__":
    main()
