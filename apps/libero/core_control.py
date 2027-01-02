"""The core decides what to try next; MiniVLA moves the arm.

``CoreContext`` notices the same events as the memory mode, but where that mode follows hand-written
rules, it asks. A decision is due at the start and after a missed grab, a stuck or an idle arm:

    carry on      leave MiniVLA to it
    let go        open the gripper
    start <step>  let go if holding, go back to the start pose, then give MiniVLA that step

``CoreDecider`` answers with the TrainerAI core. Anything with the same call can take its place, so
the rules themselves (``follow_rules``) are the comparison the trained core has to beat.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from apps.libero.observation import observation, options
from apps.libero.self_context import OPEN_STEPS, SelfContext
from core.embodied.knowledge import knowledge_for

CORE_REPO = Path(__file__).resolve().parents[3] / "Poke-Battle-Sim"
CORE_WEIGHTS = Path(__file__).resolve().parents[2] / "weights" / "trainerai-v16c"
TRAINED, RANDOM = "trainerai-v16c", "random"
CAMERA_WIDTH = 2176  # MiniVLA's two vision encoders together


class CoreContext(SelfContext):
    def __init__(self, instruction: str, obs: dict, decide, max_steps: int):
        super().__init__(instruction, obs, "memory")
        self.decide, self.max_steps = decide, max_steps
        self.why: str | None = "start"  # why a decision is due; None = none is
        self.decisions: list[dict] = []
        self.frames: list[np.ndarray] = []  # the camera picture at each decision

    def recovery(self, obs: dict) -> np.ndarray | None:
        if self.why and not (self.opening or self.homing):
            can = self.options()
            names = [o.subject for o in can]
            seen = self.observe(obs)
            pick, scores = self.decide(self, obs, seen, can)
            self.decisions.append({"t": self.t, "why": self.why, "part": self.part,
                                   "options": names, "choice": names[pick], "scores": scores,
                                   "seen": [[k.kind, k.subject, dict(k.numbers)] for k in seen],
                                   "previews": [dict(o.numbers) for o in can]})  # fmt: skip
            self.frames.append(obs["agentview_image"].copy())
            why, self.why = self.why, None
            self._apply(names[pick], why)
        return super().recovery(obs)

    # what another robot dataset can replace (apps.calvin.context)

    def options(self):
        return options(self)

    def observe(self, obs: dict):
        return observation(self, obs, self.max_steps)

    def _apply(self, name: str, why: str) -> None:
        self.path = []  # a new chance: "stuck" needs another 30 still steps
        if name == "carry on":
            if self.since_release is not None:
                self.since_release = 0
            return
        if self.holding:
            self.opening = OPEN_STEPS
            self._release()
        if name.startswith("start "):
            if why != "missed":  # as in the memory mode, a miss leaves the idle timer running
                self.since_release = None
            self.part = self.parts.index(name.removeprefix("start "))
            self._back_to_start()

    def _back_to_start(self) -> None:
        super()._go_home()

    # the two places where the memory mode follows its rules: ask instead

    def _go_home(self) -> None:
        self.why = "missed"

    def _stuck(self, why: str = "stuck") -> None:
        self._event(why, 2)
        self.first_stuck = self.first_stuck or self.t
        self.path = []
        self.why = why


def follow_rules(ctx: SelfContext, obs, seen, can) -> tuple[int, None]:
    """The memory mode's hand-written rules, as a decision-maker."""
    names = [o.subject for o in can]
    if ctx.why == "start":
        return names.index("carry on"), None
    part = ctx.part
    if ctx.why != "missed" and len(ctx.parts) == 2:
        part = min((0, 1), key=lambda i: (
            ctx.memory.count("released", ctx.parts[i]) > 0 or (ctx.holding and i == ctx.part),
            ctx.memory.count("stuck", ctx.parts[i]) + ctx.memory.count("idle", ctx.parts[i]), i,
        ))  # fmt: skip
    return names.index(f"start {ctx.parts[part]}"), None


class Collector:
    """For practice attempts: the hand-written rules, but every so often a random option instead, so
    the records hold good and bad choices and what came of each. "let go" is only possible while
    holding, which is rare, so half of the random picks take it when it is there. The log's
    ``scores`` entry says who chose and how likely that choice was."""

    def __init__(self, seed: int = 0, explore: float = 0.5):
        self.rng, self.explore = np.random.default_rng(seed), explore

    def __call__(self, ctx: SelfContext, obs, seen, can) -> tuple[int, dict]:
        rule, _ = follow_rules(ctx, obs, seen, can)
        random = bool(self.rng.random() < self.explore)
        odds = np.full(len(can), 1 / len(can))
        names = [o.subject for o in can]
        if "let go" in names:
            odds[:] = 0.5 / (len(can) - 1)
            odds[names.index("let go")] = 0.5
        pick = int(self.rng.choice(len(can), p=odds)) if random else rule
        chance = float(self.explore * odds[pick] + (1 - self.explore) * (pick == rule))
        return pick, {"by": "random" if random else "rules", "rule": rule, "chance": chance}


def save_frames(frames: list[np.ndarray], folder: Path, stem: str) -> list[str]:
    """One PNG per decision, exactly as the simulator drew it (upside down). Returns the names."""
    from PIL import Image

    folder.mkdir(parents=True, exist_ok=True)
    names = [f"{stem}_{i:02d}.png" for i in range(len(frames))]
    for name, frame in zip(names, frames, strict=True):
        Image.fromarray(frame).save(folder / name)
    return names


def core_name() -> str:
    """The Pokémon team's trained core if it is installed (docs/libero_setup.md), else random."""
    return TRAINED if (CORE_WEIGHTS / "policy.json").exists() else RANDOM


def load_core(name: str = RANDOM):
    """The TrainerAI core. Its repository must be next to this one."""
    if not (CORE_REPO / "openvla" / "modeling_battle.py").exists():
        raise SystemExit(f"The core is missing: expected the phase-2 branch in {CORE_REPO}")
    sys.dont_write_bytecode = True  # leave no files in their repository
    if str(CORE_REPO) not in sys.path:
        sys.path.append(str(CORE_REPO))
    from openvla.modeling_battle import BattlePolicy

    if name == RANDOM:
        return BattlePolicy.tiny()
    if name != TRAINED or not (CORE_WEIGHTS / "policy.json").exists():
        raise SystemExit(f"The trained core {name} is missing: expected it in {CORE_WEIGHTS}")
    return BattlePolicy.from_pretrained(CORE_WEIGHTS).eval()


def see(vla, device: str, dtype, frame: np.ndarray):
    """What MiniVLA's own vision encoders make of the camera picture: (256, CAMERA_WIDTH)."""
    import torch
    from PIL import Image

    pixels = vla.vision_backbone.get_image_transform()(Image.fromarray(frame))
    pixels = {k: v[None].to(device, dtype) for k, v in pixels.items()}
    with torch.inference_mode():
        return vla.vision_backbone(pixels)[0].float().cpu()


class CoreDecider:
    """`weights`: a file from apps.libero.train_core; without one the core is untrained."""

    def __init__(self, vla, device: str, dtype, seed: int = 0, weights: Path | None = None,
                 dataset: str = "libero", camera: bool = True):  # fmt: skip
        import torch

        from apps.libero.policy import LiberoPolicy

        self.trained = weights is not None
        if weights:
            from apps.libero.train_core import load_policy

            self.policy = load_policy(weights, dataset)
        else:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(seed)
                width = CAMERA_WIDTH if camera else None
                facts = knowledge_for(dataset)
                self.policy = LiberoPolicy(load_core(core_name()), facts, width).eval()
        if self.policy.image is not None and not camera:
            raise SystemExit("these weights need the camera, which is not connected here: "
                             "train them with --no-camera")  # fmt: skip
        self.vla, self.device, self.dtype = vla, device, dtype

    def __call__(self, ctx: SelfContext, obs: dict, seen, can) -> tuple[int, list[float]]:
        import torch

        from apps.libero.eval_libero import libero_image

        text = " and ".join(ctx.parts)
        with torch.inference_mode():
            patches = None
            if self.policy.image is not None:
                patches = see(self.vla, self.device, self.dtype, libero_image(obs))
            scores = self.policy(text, seen, can, patches)
        return int(scores.argmax()), [round(float(s), 4) for s in scores]
