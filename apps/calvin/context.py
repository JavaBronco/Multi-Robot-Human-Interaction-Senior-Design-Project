"""FrameMorph's memory and decisions on CALVIN: LIBERO's loop, with what differs.

- CALVIN gives its five instructions one at a time, so there is one current step. The memory lasts
  for the whole chain; a new instruction means the one before it was finished.
- "store the grasped block" and "stack the grasped block" start with the block in the hand. Starting
  such a step again keeps hold of it, since letting go would make the step impossible.
- Only steps that pick something up can miss a grab: CALVIN also closes the gripper to push.

Like LIBERO's, it uses only what a real robot knows: its arm, its commands and the instruction.
"""

from __future__ import annotations

from apps.calvin.knowledge import is_grasping, is_placing, parse_step
from apps.libero import observation as libero
from apps.libero.core_control import CoreContext
from core.embodied.tokens import Token


class CalvinContext(CoreContext):
    def __init__(self, instruction: str, obs: dict, decide, max_steps: int):
        super().__init__(instruction, obs, decide, max_steps)
        self.parts = [instruction]
        self.done: list[str] = []
        self.step_start = 0

    def next_step(self, instruction: str) -> None:
        """The next instruction of the chain. The robot keeps its memory and its grip."""
        self.done.append(self.instruction)
        self.parts, self.step_start = [instruction], self.t
        self.since_release = self.first_stuck = None
        self.opening = self.homing = self.closing = 0
        self.carrying, self.path, self.why = False, [], "start"

    def options(self) -> list[Token]:
        return libero.options(self)

    def observe(self, obs: dict) -> list[Token]:
        scene = libero.scene_state(self, obs, self.max_steps, parse_step)
        scene[0].numbers["time_used"] = min((self.t - self.step_start) / self.max_steps, 1.0)
        finished = [Token("step", text, {"current": 0.0, "finished_once": 1.0})
                    for text in self.done]  # fmt: skip
        return scene + finished + libero.task_memory(self) + libero.attempt_history(self)

    def _needs_grasp(self) -> bool:
        return is_grasping(self.instruction)

    def _apply(self, name: str, why: str) -> None:
        if name.startswith("start ") and self.holding and is_placing(self.instruction):
            self.path, self.carrying = [], True
            self._back_to_start()
            return
        super()._apply(name, why)

    def _release(self) -> None:
        super()._release()
        if not (is_grasping(self.instruction) or is_placing(self.instruction)):
            self.since_release = None  # after letting go of a handle there is nothing to wait for
