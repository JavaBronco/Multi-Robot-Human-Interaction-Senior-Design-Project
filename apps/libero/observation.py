"""The LIBERO section of the shared model: takes the place of TrainerAI's "Battle Observation".

    Battle Observation      LIBERO Observation
    public battle state  -> scene state: camera, arm, gripper, and the objects the instruction names
    battle memory        -> task memory: which step we are on, what failed, what was finished
    turn history         -> attempt history: the last events in detail, older ones merged

Uses only what a real robot knows. Object positions and goal checks from the simulator are not read.
"""

from __future__ import annotations

import numpy as np

from apps.libero.knowledge import noun, parse_step
from apps.libero.self_context import SelfContext, rotation_error
from core.embodied.tokens import Token

EVENTS = ("grasped", "released", "missed", "dropped", "stuck", "idle", "off_course")
FIELDS = ("forward", "sideways", "height_change", "turned_x", "turned_y", "turned_z",
          "distance_from_start", "finger_width", "holding", "time_used",
          "current", "tries", "finished_once", "is_moved", "is_target", "count", "age",
          *(f"n_{e}" for e in EVENTS))  # fmt: skip
FAILED = ("missed", "stuck", "idle", "off_course")


def _tries(ctx: SelfContext, step: str) -> float:
    return min(sum(ctx.memory.count(k, step) for k in FAILED) / 4, 1.0)


def _age(ctx: SelfContext, step: int) -> float:
    return min((ctx.t - step) / 200, 1.0)


def scene_state(ctx: SelfContext, obs: dict, max_steps: int, parse=parse_step) -> list[Token]:
    moved = obs["robot0_eef_pos"] - ctx.home[0]
    fingers = obs["robot0_gripper_qpos"]
    turned = rotation_error(obs["robot0_eef_quat"], ctx.home[1]) / np.pi
    tokens = [Token("arm", "", {
        "forward": float(moved[0]), "sideways": float(moved[1]), "height_change": float(moved[2]),
        **{f"turned_{k}": float(v) for k, v in zip("xyz", turned, strict=True)},
        "distance_from_start": float(np.linalg.norm(moved)),
        "finger_width": float(fingers[0] - fingers[1]) / 0.08, "holding": float(ctx.holding),
        "time_used": min(ctx.t / max_steps, 1.0)})]  # fmt: skip
    for i, text in enumerate(ctx.parts):
        if step := parse(text):
            now = {"current": float(i == ctx.part)}
            tokens.append(Token("object", noun(step.obj), {"is_moved": 1.0, **now}))
            if step.target:
                tokens.append(Token("object", step.target, {"is_target": 1.0, **now}))
    return tokens


def task_memory(ctx: SelfContext) -> list[Token]:
    steps = [Token("step", text, {"current": float(i == ctx.part), "tries": _tries(ctx, text),
                                  "finished_once": float(ctx.memory.count("released", text) > 0)})
             for i, text in enumerate(ctx.parts)]  # fmt: skip
    facts = [Token("fact", f"{f.kind} {f.subject}",
                   {"count": min(f.count / 4, 1.0), "age": _age(ctx, f.last_step)})
             for f in ctx.memory.ranked(ctx.instruction)]  # fmt: skip
    return steps + facts


def attempt_history(ctx: SelfContext) -> list[Token]:
    recent = list(ctx.memory.recent)
    older = ctx.memory.history[: len(ctx.memory.history) - len(recent)]
    merged = []
    for _, last, kinds in older:
        counts = {f"n_{k}": min(n / 4, 1.0) for k, n in kinds.items()}
        merged.append(Token("history", "", {"age": _age(ctx, last), **counts}))
    return merged + [
        Token("event", f"{e.kind} {e.subject}", {"age": _age(ctx, e.step)}) for e in recent
    ]


def observation(ctx: SelfContext, obs: dict, max_steps: int) -> list[Token]:
    return scene_state(ctx, obs, max_steps) + task_memory(ctx) + attempt_history(ctx)


def options(ctx: SelfContext) -> list[Token]:
    """What the model can choose now, with a preview of how each has gone so far. The equivalent
    of the legal moves: carry on, let go, or go back and (re)start one of the steps."""
    out = [Token("action", "carry on", {"tries": _tries(ctx, ctx.instruction)})]
    if ctx.holding:
        out.append(Token("action", "let go", {"holding": 1.0}))
    return out + [
        Token("action", f"start {text}", {
            "current": float(i == ctx.part), "tries": _tries(ctx, text),
            "finished_once": float(ctx.memory.count("released", text) > 0)})
        for i, text in enumerate(ctx.parts)
    ]  # fmt: skip
