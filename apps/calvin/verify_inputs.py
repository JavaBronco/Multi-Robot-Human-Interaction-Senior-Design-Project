"""Does everything CALVIN's test gives the robot reach FrameMorph? No arm model is needed.

    python -m apps.calvin.verify_inputs

Runs the fewest test chains that together contain all 34 tasks. For every instruction: it is
understood, its objects are known, both cameras work, every kind of input changes the core's answer,
and the goal check says "not solved yet". It then opens, closes and switches each fixture to see the
goal checks turn to "solved". It plays no attempts, so it gives no test results away.
"""

from __future__ import annotations

from apps.calvin.chains import PRACTICE, TEST, chains, instruction
from apps.calvin.context import CalvinContext
from apps.calvin.eval_calvin import MAX_STEPS
from apps.calvin.knowledge import calvin_knowledge, parse_step
from apps.calvin.simulator import CalvinSim
from apps.libero.verify_inputs import every_event, token_problems

READINGS = {"robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "robot_obs"}
# fixture tasks: position in the scene numbers, before, after
FIXTURES = {
    "open_drawer": ({1: 0.0}, {1: 0.22}), "close_drawer": ({1: 0.22}, {1: 0.0}),
    "move_slider_left": ({0: 0.0}, {0: 0.28}), "move_slider_right": ({0: 0.28}, {0: 0.0}),
    "turn_on_led": ({5: 0.0}, {5: 1.0}), "turn_off_led": ({5: 1.0}, {5: 0.0}),
    "turn_on_lightbulb": ({3: 0.0, 4: 0.0}, {3: 0.088, 4: 1.0}),
    "turn_off_lightbulb": ({3: 0.088, 4: 1.0}, {3: 0.0, 4: 0.0}),
}  # fmt: skip


def smallest_cover(have: dict[int, set[str]]) -> list[int]:
    """Greedy: always the chain with the most tasks not seen yet."""
    left, chosen = set().union(*have.values()), []
    while left:
        best = max(have, key=lambda i: (len(have[i] & left), -i))
        chosen.append(best)
        left -= have[best]
    return chosen


def dead_inputs(policy, text: str, tokens, can) -> list[str]:
    """Inputs the core's scores do not depend on."""
    import torch

    with torch.inference_mode():
        full = policy(text, tokens, can)
        if not torch.isfinite(full).all():
            return ["the scores are not numbers"]
        dead = [kind for kind in sorted({t.kind for t in tokens})
                if torch.allclose(full, policy(text, [t for t in tokens if t.kind != kind], can))]
        if torch.allclose(full, policy("a different task", tokens, can)):
            dead.append("instruction")
    return [f"{k} does not reach the model" for k in dead]


def check_goals(sim: CalvinSim) -> list[str]:
    found, base = [], list(chains(PRACTICE)[0].scene)
    for task, (before, after) in FIXTURES.items():
        sim.reset([before.get(i, x) for i, x in enumerate(base)])
        start = sim.info()
        sim.reset([after.get(i, x) for i, x in enumerate(base)])
        if not sim.solved(task, start):
            found.append(f"the goal check for {task} does not notice that it is done")
    return found


def main() -> None:
    import torch

    from apps.libero.core_control import core_name, load_core
    from apps.libero.policy import LiberoPolicy

    test, knowledge = chains(TEST), calvin_knowledge()
    chosen = smallest_cover({c.index: set(c.tasks) for c in test})
    print(f"1. {len(chosen)} of {len(test)} test chains contain all "
          f"{len({t for c in test for t in c.tasks})} tasks:")  # fmt: skip
    torch.manual_seed(0)
    policy = LiberoPolicy(load_core(core_name()), knowledge).eval()
    sim, problems, longest = CalvinSim(), [], 0
    for i in chosen:
        obs, ctx, found = sim.reset(test[i].scene), None, []
        if set(obs) != READINGS:
            found.append(f"readings are {sorted(obs)}")
        for camera in ("agentview_image", "wrist_image"):
            if obs[camera].std() < 5:
                found.append(f"{camera} is blank")
        for task in test[i].tasks:
            text = instruction(task)
            step = parse_step(text)
            if step is None:
                found.append(f"not understood: {text}")
                continue
            for name in filter(None, (step.obj, step.target)):
                if not knowledge.about("object")[0].vector(name)[-1]:
                    found.append(f"no knowledge of: {name}")
            if sim.solved(task, sim.info()):
                found.append(f"{task} counts as solved before it is tried")
            if ctx is None:
                ctx = CalvinContext(text, obs, None, MAX_STEPS)
            else:
                ctx.next_step(text)
            every_event(ctx)
            ctx.holding = True  # so that "let go" is offered too
            allowed = {k: obs[k] for k in READINGS}
            tokens, can = ctx.observe(allowed), ctx.options()
            longest = max(longest, len(tokens))
            found += token_problems(tokens) + dead_inputs(policy, text, tokens, can)
        print(f"   {'FAIL' if found else 'ok  '} chain {i}: {', '.join(test[i].tasks)}", flush=True)
        problems += [f"chain {i}: {f}" for f in found]
    problems += check_goals(sim)
    sim.close()
    print(f"2. Goal checks tried on {len(FIXTURES)} fixture tasks. Most input tokens: {longest}.")
    print("3. Hidden from the model: block positions, lights and doors (CALVIN's scene_obs).")
    print("   Not connected to the core yet: the cameras and the joint angles.")
    print("4. " + ("everything reaches the core" if not problems else f"{len(problems)} PROBLEMS:"))
    for p in problems:
        print("   -", p)
    raise SystemExit(bool(problems))


if __name__ == "__main__":
    main()
