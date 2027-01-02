"""Does the conversion pass everything in a LIBERO test on to the model? Run before testing.

    python -m apps.libero.verify_inputs             # under a minute; or with --camera-model

1. Reads all 130 tasks: every instruction must be understood and every object looked up.
2. Picks the fewest tasks that together contain every kind of room, fixture and step, loads only
   those in the simulator, and accounts for every sensor: used, not used (with the reason), or
   forbidden because a real robot would not know it. A sensor it has never seen is a failure.
3. Produces every memory event, and checks that each kind of input changes the core's scores.

It checks that information arrives, not that the model uses it well: that takes training.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np

from apps.libero.core_control import CAMERA_WIDTH, core_name, load_core
from apps.libero.knowledge import libero_knowledge, parse_step
from apps.libero.observation import EVENTS, FIELDS, observation, options
from apps.libero.self_context import SelfContext, split_instruction
from apps.libero.simulator import prepare
from apps.libero.subsets import MAX_STEPS
from core.embodied.context import Event

SUITES = ("libero_10", "libero_90", "libero_goal", "libero_spatial", "libero_object")
USED = {"robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "agentview_image"}
NOT_USED = {
    "robot0_eye_in_hand_image": "wrist camera: available, not connected yet",
    **{f"robot0_joint_{k}": "same information as the hand's position and rotation"
       for k in ("pos", "pos_cos", "pos_sin", "vel")},
    "robot0_gripper_qvel": "speed of the fingers; their width is used",
    "robot0_proprio-state": "all of the arm's own values again in one list",
}  # fmt: skip


def sensor_role(key: str, objects: set[str]) -> str:
    """used | not used | forbidden | UNKNOWN"""
    if key in USED:
        return "used"
    if key in NOT_USED:
        return "not used"
    if key == "object-state" or any(key.startswith(f"{o}_") for o in objects):
        return "forbidden"
    return "UNKNOWN"


def contents(bddl: str, instruction: str) -> set[str]:
    """What kinds of thing a task contains, for choosing which tasks to load."""
    fixtures = bddl[bddl.index("(:fixtures") : bddl.index("(:objects")]
    parts = split_instruction(instruction)
    steps = [parse_step(p) for p in parts]
    return {
        "room " + re.search(r"\(problem (\w+)", bddl)[1],
        f"{len(parts)}-step task",
        *("fixture " + f for f in re.findall(r"- (\w+)", fixtures)),
        *(f"step {s.verb} {s.relation}".strip() for s in steps if s),
    }


def smallest_cover(have: dict[object, set[str]]) -> list:
    """Few tasks that together contain everything (greedy: most new things first)."""
    left, chosen = set().union(*have.values()), []
    while left:
        best = max(have, key=lambda t: len(have[t] & left))
        chosen.append(best)
        left -= have[best]
    return chosen


def every_event(ctx: SelfContext) -> None:
    """Each event as the memory writes it, often enough that the older ones get merged."""
    for _ in range(3):
        for kind in EVENTS:
            ctx.t += 1
            ctx.memory.add(Event(ctx.t, kind, ctx.instruction))


def token_problems(tokens) -> list[str]:
    bad = [f"{t.kind} {t.subject}: {k} is not a number" for t in tokens
           for k, v in t.numbers.items() if not np.isfinite(v)]  # fmt: skip
    return bad + [f"undeclared field {k}" for t in tokens for k in set(t.numbers) - set(FIELDS)]


def inputs_that_do_nothing(policy, text: str, tokens, can, patches) -> list[str]:
    """Leave out one kind of input at a time; the scores must change."""
    import torch

    with torch.inference_mode():
        full = policy(text, tokens, can, patches)
        if not torch.isfinite(full).all():
            return ["the scores are not numbers"]
        without = {k: ([t for t in tokens if t.kind != k], patches)
                   for k in sorted({t.kind for t in tokens})}  # fmt: skip
        without["camera"] = (tokens, None)
        dead = [k for k, (t, p) in without.items() if torch.allclose(full, policy(text, t, can, p))]
        if torch.allclose(full, policy("a different task", tokens, can, patches)):
            dead.append("instruction")
    return [f"{k} does not reach the model" for k in dead]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    p.add_argument("--camera-model", action="store_true",
                   help="use MiniVLA's real vision encoders (needs its weights)")  # fmt: skip
    args = p.parse_args()
    prepare()
    import torch
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    from apps.libero.eval_libero import libero_image
    from apps.libero.policy import LiberoPolicy

    problems: list[str] = []
    knowledge, folder = libero_knowledge(), Path(get_libero_path("bddl_files"))
    have, tasks, unknown = {}, {}, set()
    for name in SUITES:
        suite = benchmark.get_benchmark_dict()[name]()
        for i in range(suite.n_tasks):
            t = suite.get_task(i)
            path = folder / t.problem_folder / t.bddl_file
            tasks[name, i] = suite, t, path
            have[name, i] = contents(path.read_text(encoding="utf-8"), t.language)
            for part in split_instruction(t.language):
                step = parse_step(part)
                if step is None:
                    problems.append(f"instruction not understood: {part!r}")
                    continue
                for obj in filter(None, (step.obj, step.target)):
                    if not knowledge.about("object")[0].vector(obj)[-1]:
                        unknown.add(obj)
    chosen, kinds = smallest_cover(have), set().union(*have.values())
    print(f"1. {len(have)} tasks read. Not in the training suite, so passed on as unknown: "
          f"{sorted(unknown) or 'none'}")  # fmt: skip
    print(f"2. {len(chosen)} tasks contain all {len(kinds)} kinds of room, fixture and step:")

    torch.manual_seed(0)
    policy = LiberoPolicy(load_core(core_name()), knowledge, CAMERA_WIDTH).eval()
    see = None
    if args.camera_model:
        from PIL import Image

        from apps.libero.eval_libero import load_libero_vla

        vla, device, dtype = load_libero_vla("auto")
        transform = vla.vision_backbone.get_image_transform()

        def see(frame):
            pixels = transform(Image.fromarray(frame))
            pixels = {k: v[None].to(device, dtype) for k, v in pixels.items()}
            with torch.inference_mode():
                return vla.vision_backbone(pixels)[0].float().cpu()

    roles: dict[str, set[str]] = {}
    longest = 0
    for key in chosen:
        suite, t, path = tasks[key]
        env = OffScreenRenderEnv(bddl_file_name=str(path), camera_heights=224, camera_widths=224)
        env.seed(0)
        env.reset()
        obs = env.set_init_state(suite.get_task_init_states(key[1])[0])
        objects = {*env.env.objects_dict, *env.env.fixtures_dict}
        found = []
        for k in obs:
            role = sensor_role(k, objects)
            roles.setdefault(role, set()).add(k)
            if role == "UNKNOWN":
                found.append(f"sensor nobody has accounted for: {k}")
        ctx = SelfContext(t.language, {k: obs[k] for k in USED})
        for i in range(25):  # a short real movement, closing on nothing at the end
            action = np.array([0.3, 0.2, -0.2, 0.0, 0.0, 0.2, 1.0 if i > 3 else -1.0])
            obs, *_ = env.step(action)
            ctx.update({k: obs[k] for k in USED}, action, recovering=False)
        every_event(ctx)
        ctx.holding = True  # so that "let go" is offered too
        # only the allowed sensors are handed over: needing any other one would fail here
        allowed = {k: obs[k] for k in USED}
        tokens, can = observation(ctx, allowed, MAX_STEPS.get(key[0], 400)), options(ctx)
        frame = libero_image(allowed)
        if frame.std() < 5:
            found.append("the camera image is blank")
        patches = see(frame) if see else torch.randn(256, CAMERA_WIDTH)
        if patches.shape != (256, CAMERA_WIDTH):
            found.append(f"camera features have shape {tuple(patches.shape)}")
        found += token_problems(tokens)
        every = {"arm", "object", "step", "fact", "event", "history"}
        if missing := every - {x.kind for x in tokens}:
            found.append(f"no tokens for {sorted(missing)}")
        found += inputs_that_do_nothing(policy, t.language, tokens, can, patches)
        env.close()
        longest = max(longest, len(tokens))
        print(f"   {'FAIL' if found else 'ok  '} {key[0]} {key[1]:>2}: {t.language}", flush=True)
        problems += [f"{key[0]} {key[1]}: {f}" for f in found]
    never = set(EVENTS) - {f.removeprefix("n_") for f in FIELDS if f.startswith("n_")}
    problems += [f"event {e} has no field" for e in sorted(never)]
    print(f"3. sensors used: {', '.join(sorted(roles.get('used', ())))}")
    for k in sorted(roles.get("not used", ())):
        print(f"   not used: {k} ({NOT_USED[k]})")
    print(f"   forbidden and not read: {len(roles.get('forbidden', ()))} object positions")
    print(f"   camera features: {'MiniVLA vision encoders' if see else 'random stand-in'};"
          f" longest input {longest} tokens")  # fmt: skip
    print("\n".join(["PROBLEMS:", *problems]) if problems else "ALL INPUTS REACH THE MODEL")
    raise SystemExit(bool(problems))


if __name__ == "__main__":
    main()
