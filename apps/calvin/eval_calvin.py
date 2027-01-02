"""CALVIN's long-horizon test (ABC -> D): chains of five instructions in a row.

    python -m apps.calvin.eval_calvin --context off --chains 100 --out runs/calvin_plain

CALVIN's protocol (calvin_agent/evaluation/evaluate_policy.py): the same 1,000 chains in the same
order, the arm in its neutral pose at the start of each, one sentence per task, 360 steps per task,
and a chain ends at its first failure. Scores: how many chains get 1, 2, 3, 4 and 5 tasks in a row,
and the average number in a row (0 to 5).

--context   off      the arm model alone: the baseline
            rules    + the memory, with hand-written rules deciding
            core     + the memory, with the core deciding: FrameMorph
            collect  practice chains to train the core on (never the test's)

Recovery moves use up the same 360 steps. Run the same command again to continue after a stop.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from apps.calvin.chains import PRACTICE, ROUNDS, TEST, Chain, chains, instruction
from apps.calvin.context import CalvinContext
from apps.calvin.movers import MOVERS
from apps.libero.core_control import Collector, CoreDecider, follow_rules, save_frames
from apps.libero.subsets import TEST_TRIALS

MAX_STEPS = 360
CONTEXTS = ("off", "rules", "core", "collect")


class Video:
    """Both cameras side by side, one file per chain."""

    def __init__(self):
        self.frames: list[np.ndarray] = []

    def add(self, obs: dict) -> None:
        wrist = np.zeros((200, 84, 3), np.uint8)
        wrist[:84] = obs["wrist_image"]
        self.frames.append(np.hstack([np.flipud(obs["agentview_image"]), wrist]))

    def save(self, path: Path) -> None:
        import cv2

        h, w = self.frames[0].shape[:2]
        for codec in ("avc1", "mp4v"):  # Windows' OpenCV usually has no H.264 encoder
            video = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), 30, (w, h))
            if video.isOpened():
                break
        for f in self.frames:
            video.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
        video.release()


def run_chain(sim, mover, chain: Chain, decide=None, max_steps: int = MAX_STEPS,
              video: Video | None = None) -> dict:  # fmt: skip
    """`decide` None = the arm model alone."""
    t0 = time.perf_counter()
    obs, ctx, steps = sim.reset(chain.scene), None, []
    for task in chain.tasks:
        text = instruction(task)
        mover.reset()
        start = sim.info()
        if decide and ctx is None:
            ctx = CalvinContext(text, obs, decide, max_steps)
        elif ctx:
            ctx.next_step(text)
        before = dict(ctx.memory.totals) if ctx else {}
        first = len(ctx.decisions) if ctx else 0
        at, success, recovering = ctx.t if ctx else 0, False, False
        for n in range(1, max_steps + 1):  # noqa: B007
            action = ctx.recovery(obs) if ctx else None
            if action is not None:
                obs, recovering = sim.move_hand(action), True
            else:
                if recovering:  # its plan is from before the arm was moved
                    mover.reset()
                recovering = False
                action = mover.act(obs, text)
                if mover.units == "hand":
                    obs = sim.move_hand(action)
                else:
                    obs = sim.step(action)
                    action = np.array([*action[:6], -action[6]])  # the memory reads 1 as closed
            if video:
                video.add(obs)
            if ctx:
                ctx.update(obs, action, recovering)
            if success := sim.solved(task, start):
                break
        r = {"task": task, "instruction": text, "success": success, "steps": n}
        if ctx:
            new = {k: n - before.get(k, 0) for k, n in ctx.memory.totals.items()}
            r |= {"events": {k: n for k, n in new.items() if n},
                  "started_at": at, "decisions": ctx.decisions[first:]}  # fmt: skip
        steps.append(r)
        if not success:
            break
    out = {"dataset": "calvin", "split": chain.split, "chain": chain.index,
           "solved": sum(s["success"] for s in steps), "tasks": list(chain.tasks),
           "subtasks": steps, "seconds": round(time.perf_counter() - t0, 1)}  # fmt: skip
    if ctx:
        out["frames"] = ctx.frames
    return out


def score(solved: list[int]) -> dict:
    """CALVIN's numbers: share of chains with at least 1..5 tasks in a row, and the average."""
    return {"chains": len(solved), "in_a_row": [float(np.mean([s >= k for s in solved]))
                                                for k in range(1, 6)],
            "average": float(np.mean(solved))}  # fmt: skip


def write_summary(out: Path, results: list[dict], settings: dict) -> str:
    s = score([r["solved"] for r in results])
    lines = [f"`{k}`: {v}  " for k, v in settings.items()]
    if settings["split"] == PRACTICE:
        lines.append("**Practice chains: not a test score.**  ")
    if settings.get("core_trained") is False:
        lines.append("**The core was untrained, so its choices were arbitrary: not a result.**  ")
    lines += ["", "| Chains | 1 | 2 | 3 | 4 | 5 in a row | Average (of 5) |", "|" + "---|" * 7]
    lines.append(f"| {s['chains']} | " + " | ".join(f"{100 * x:.1f}%" for x in s["in_a_row"])
                 + f" | **{s['average']:.2f}** |")  # fmt: skip
    by = defaultdict(list)
    for r in results:
        for t in r["subtasks"]:
            by[t["task"]].append(t)
    lines += ["", "| Task | Solved when reached | Mean steps |", "|---|---|---|"]
    for task, ts in sorted(by.items()):
        lines.append(f"| {task} | {sum(t['success'] for t in ts)}/{len(ts)} | "
                     f"{np.mean([t['steps'] for t in ts]):.0f} |")  # fmt: skip
    text = "\n".join(lines) + "\n"
    (out / "summary.md").write_text(text, encoding="utf-8")
    return text


def check_same_run(out: Path, settings: dict) -> None:
    """Refuse to mix two kinds of run in one folder."""
    file = out / "settings.json"
    if file.exists():
        old = json.loads(file.read_text(encoding="utf-8"))
        if changed := [k for k in settings if old.get(k) != settings[k]]:
            raise SystemExit(f"{out} holds a run with other settings ({', '.join(changed)}): "
                             "choose another --out")  # fmt: skip
    file.write_text(json.dumps(settings, indent=1) + "\n", encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    p.add_argument("--context", default="off", choices=CONTEXTS)
    p.add_argument("--mover", default="vla-adapter", choices=sorted(MOVERS))
    p.add_argument("--chains", type=int, default=1000, help="how many (CALVIN's standard: 1000)")
    p.add_argument("--first", type=int, default=0, help="number of the first chain")
    p.add_argument("--practice", action="store_true", help="practice chains instead of the test")
    p.add_argument("--max-steps", type=int, default=MAX_STEPS, help="per task (standard: 360)")
    p.add_argument("--core-weights", type=Path, default=None, help="from apps.libero.train_core")
    p.add_argument("--device", default="auto")
    p.add_argument("--record", action="store_true", help="save a video of every chain")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.core_weights and args.context != "core":
        p.error("--core-weights needs --context core")
    split = PRACTICE if args.practice or args.context == "collect" else TEST
    todo = chains(split)[args.first : args.first + args.chains]
    if not todo:
        p.error(f"there are only {len(chains(split))} {split} chains")

    from apps.calvin.simulator import CalvinSim

    decide = {"rules": follow_rules, "collect": Collector()}.get(args.context)
    if args.context == "core":  # the core gets no camera picture here (docs/calvin_setup.md)
        decide = CoreDecider(None, "cpu", None, weights=args.core_weights, dataset="calvin",
                             camera=False)  # fmt: skip
    settings = {"context": args.context, "mover": args.mover, "split": split,
                "max_steps": args.max_steps,
                "core_weights": str(args.core_weights) if args.core_weights else None}  # fmt: skip
    if args.context == "core":
        settings["core_trained"] = decide.trained
        if not decide.trained:
            print("WARNING: UNTRAINED core, its choices are arbitrary: not a result", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    check_same_run(args.out, settings)
    log_path, results = args.out / "episodes.jsonl", []
    if log_path.exists():
        results = [json.loads(x) for x in log_path.read_text(encoding="utf-8").splitlines()]
    have = {r["chain"] for r in results}
    todo = [c for c in todo if c.index not in have]
    print(f"{len(have)} chains already done, {len(todo)} to do; writing {args.out}", flush=True)
    if todo:
        mover, sim = MOVERS[args.mover](args.device), CalvinSim()
        with open(log_path, "a", encoding="utf-8") as log:
            for chain in todo:
                video = Video() if args.record else None
                if args.context == "collect":  # so that a resumed run makes the same choices
                    decide = Collector(seed=chain.index)
                r = run_chain(sim, mover, chain, decide, args.max_steps, video)
                if args.context == "collect":
                    r["trial"] = TEST_TRIALS + chain.index % ROUNDS
                    stem = f"{chain.index:04d}"
                    r["frames"] = save_frames(r["frames"], args.out / "frames", stem)
                else:
                    r.pop("frames", None)
                if video:
                    video.save(args.out / f"{split}_{chain.index:04d}.mp4")
                results.append(r)
                log.write(json.dumps(r) + "\n")
                log.flush()
                last = r["subtasks"][-1]
                end = "all solved" if last["success"] else f"stopped at {last['task']}"
                average = score([x["solved"] for x in results])["average"]
                print(f"chain {chain.index}: {r['solved']}/5, {end}, {r['seconds']:.0f} s | "
                      f"{len(results)} chains, average {average:.2f}", flush=True)  # fmt: skip
        sim.close()
    print(write_summary(args.out, results, settings))


if __name__ == "__main__":
    main()
