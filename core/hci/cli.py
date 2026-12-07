"""Terminal frontend for the Unified HCI layer.

``python -m core.hci.cli --config configs/robot_vla.yaml [--seed N] [--set policy.backend=mock]``
"""

import argparse
import shlex
from pathlib import Path

from core.embodied.types import Instruction, Intervention, InterventionKind, Question
from core.hci.build import build_policy, build_role
from core.hci.controller import HCIController
from core.hci.qa import make_qa
from core.interfaces.env_api import EVAL_SEED_START
from core.utils.config import load_config

HELP = """commands:
  n | step              take one step (pauses auto-run)
  run [N]               run until done, paused, or N steps
  pause | resume
  o | override <action> force the next action, e.g. 'override climb east' (rule-checked)
  goal <row> <col>      move the goal
  i | say <text>        new instruction ('say' alone restores the default)
  ? <question>          ask the agent, e.g. '? why did you climb'
  show                  status, instruction and facts
  img <path.png>        save the current camera image
  reset [seed]          new episode
  help | quit"""


def print_record(rec) -> None:
    tag = " [override]" if rec.source == "override" else ""
    extra = " (illegal attempt masked)" if rec.illegal_attempt else ""
    print(f"  step {rec.step}: {rec.action_name}{tag}  reward {rec.reward:+.2f}{extra}")
    if rec.done:
        print("  >> reached the goal!" if rec.success else "  >> episode over (failed)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, default=EVAL_SEED_START)
    parser.add_argument("--set", nargs="*", default=[])
    parser.add_argument("--log", type=Path, default=Path("runs/hci/interventions.jsonl"))
    args = parser.parse_args()
    cfg = load_config(args.config, args.set)
    role = build_role(cfg)
    ctl = HCIController(
        role,
        build_policy(cfg, role),
        make_qa(cfg.get("qa")),
        cfg.get("hci", {}).get("history", 10),
        args.log,
    )
    ctl.reset(args.seed)
    print(f"{role.embodiment} | policy={ctl.policy.name} | qa={ctl.qa.name} | seed {args.seed}")
    print(f"instruction: {ctl.obs.instruction}\ntype 'help' for commands")

    while True:
        try:
            line = input("hci> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            line = "n"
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
            for rec in ctl.run(int(rest) if rest else None):
                print_record(rec)
        elif cmd in ("pause", "resume"):
            print(" ", ctl.submit(Intervention(InterventionKind(cmd))).message)
        elif cmd in ("o", "override"):
            print(" ", ctl.submit(Intervention(InterventionKind.OVERRIDE, action=rest)).message)
        elif cmd == "goal":
            print(" ", ctl.submit(Intervention(InterventionKind.SET_GOAL, goal=rest)).message)
        elif cmd in ("i", "say"):
            print(" ", ctl.submit(Instruction(rest)).message)
        elif cmd.startswith("?"):
            print(" ", ctl.submit(Question((cmd[1:] + " " + rest).strip())).message)
        elif cmd == "show":
            print(f"  instruction: {ctl.obs.instruction}")
            for k, v in {**ctl.obs.status, **role.describe()}.items():
                print(f"  {k}: {v}")
        elif cmd == "img":
            from PIL import Image

            Image.fromarray(ctl.obs.image).save(rest or "obs.png")
            print(f"  saved {rest or 'obs.png'}")
        elif cmd == "reset":
            ctl.reset(int(rest) if rest else None)
            print(f"  new episode, instruction: {ctl.obs.instruction}")
        else:
            print(f"  unknown command '{shlex.quote(cmd)}'; type 'help'")


if __name__ == "__main__":
    main()
