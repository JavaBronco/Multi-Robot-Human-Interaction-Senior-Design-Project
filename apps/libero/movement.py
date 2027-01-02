"""Movement memory: where the hand usually grabs and lets go, learned from human demonstrations.

    .venv/bin/python -m apps.libero.movement        # rebuilds movement_memory.json

For every step of a two-step task this stores two spots, "grasp" and "place", each as the median arm
position over the demonstrations, plus the arm pose shortly before it (the approach). During an
attempt the arm's distance to the remembered spot is an estimate of its distance from the goal.
True object positions are never used: the spots are the same for every attempt, and an object moved
away from its usual place would make them wrong.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

FILE = Path(__file__).with_name("movement_memory.json")
APPROACH_STEPS = 15  # how long before a grasp or release the approach pose is taken


def axisangle_to_quat(r: np.ndarray) -> np.ndarray:
    """Rotation vector -> quaternion (x, y, z, w), the order the simulator's sensors use."""
    a = float(np.linalg.norm(r))
    return np.array([0, 0, 0, 1.0]) if a < 1e-9 else np.append(r / a * np.sin(a / 2), np.cos(a / 2))


def gripper_events(actions: np.ndarray) -> list[tuple[str, int]]:
    """('grasp' | 'place', time) for each change of the gripper command (1 = open, 0 = close)."""
    shut = actions[:, 6] < 0.5
    changes = np.flatnonzero(shut[1:] != shut[:-1]) + 1
    return [("grasp" if shut[t] else "place", int(t)) for t in changes]


def remember(episodes) -> dict[str, list[dict]]:
    """instruction -> one {'grasp': spot, 'place': spot} per step, in the demonstrated order.

    Demonstrations with an unusual number of grabs (a second try, for example) are left out."""
    by = defaultdict(list)
    for ep in episodes:
        by[ep.instruction].append((ep.states, gripper_events(ep.actions)))
    out = {}
    for text, demos in sorted(by.items()):
        usual = Counter(tuple(k for k, _ in ev) for _, ev in demos).most_common(1)[0][0]
        demos = [(s, ev) for s, ev in demos if tuple(k for k, _ in ev) == usual]
        steps: list[dict] = []
        for j, kind in enumerate(usual):
            at = np.array([s[ev[j][1]] for s, ev in demos], float)
            before = np.array([s[max(ev[j][1] - APPROACH_STEPS, ev[j - 1][1] if j else 0)]
                               for s, ev in demos], float)  # fmt: skip
            spot, approach = np.median(at[:, :3], 0), np.median(before[:, :3], 0)
            typical = before[np.argmin(np.linalg.norm(before[:, :3] - approach, axis=1))]
            if kind == "grasp":
                steps.append({})
            spread = np.median(np.linalg.norm(at[:, :3] - spot, axis=1))
            if steps:
                steps[-1][kind] = {
                    "spot": spot.round(4).tolist(),
                    "approach": approach.round(4).tolist(),
                    "quat": axisangle_to_quat(typical[3:6]).round(5).tolist(),
                    "spread_cm": round(100 * float(spread), 1),
                    "demos": len(demos),
                }  # fmt: skip
        out[text] = steps
    return out


def load(path: Path = FILE) -> dict[str, list[dict]]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main() -> None:
    from apps.libero.demos import read_episodes

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="data/libero_rlds/libero_10_no_noops")
    p.add_argument("--out", default=str(FILE))
    args = p.parse_args()
    memory = remember(read_episodes(args.data))
    Path(args.out).write_text(json.dumps(memory, indent=1) + "\n", encoding="utf-8")
    for text, steps in memory.items():
        print(text)
        for i, s in enumerate(steps, 1):
            for kind, v in s.items():
                print(f"  step {i} {kind}: spot {v['spot']} approach {v['approach']} "
                      f"spread {v['spread_cm']} cm, {v['demos']} demos")  # fmt: skip


if __name__ == "__main__":
    main()
