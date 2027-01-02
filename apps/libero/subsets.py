"""Small LIBERO test sets (docs/model_framework.md, section 5.1). Pure data, no simulator.

Subset A, "compose": the 6 LIBERO-10 (LIBERO-Long) tasks whose two steps are both LIBERO-90
tasks in the same scene. A model trained on LIBERO-90 has seen each step alone but not the
combined instruction, so a failure can come from sequencing / memory or from the wording; the
`--switch-instructions` control in eval_libero separates the two.

Subset "rest": the other 4 LIBERO-10 tasks, so that compose + rest is the full suite.

Subset B, "steps": the 12 LIBERO-90 single-step tasks those 6 are made of (the control).
"""

from __future__ import annotations

# LIBERO-10 task index -> (name, LIBERO-90 index of step 1, LIBERO-90 index of step 2)
COMPOSE: dict[int, tuple[str, int, int]] = {
    0: ("LR2: alphabet soup + tomato sauce -> basket", 50, 54),
    2: ("K3: turn on stove + moka pot on it", 20, 19),
    3: ("K4: black bowl in bottom drawer + close it", 24, 22),
    4: ("LR5: white mug left plate + yellow-white mug right plate", 67, 68),
    6: ("LR6: white mug on plate + pudding right of plate", 72, 70),
    7: ("LR1: alphabet soup + cream cheese box -> basket", 46, 47),
}
STEPS: list[int] = sorted({i for _, a, b in COMPOSE.values() for i in (a, b)})

REST: list[int] = [1, 5, 8, 9]  # the LIBERO-10 tasks not in COMPOSE

# Stanford's max episode lengths (longest training demo + margin)
MAX_STEPS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300,
             "libero_10": 520, "libero_90": 400}  # fmt: skip
WAIT_STEPS = 10  # no-op steps while objects settle, as in Stanford's eval
TEST_TRIALS = 5  # start layouts 0-4 of each task are the test; never collect or tune on them
HOLD_STEPS = 10  # a step counts as done once its goal has held this long (0.5 s at 20 Hz)


class StepTracker:
    """Which step of a two-step task we are on, from the simulator's own goal checks.

    Step 1 is done once its goal has held for `hold` control steps in a row, so an object that only
    passes through the target region does not count. It then stays done.
    """

    def __init__(self, hold: int = HOLD_STEPS):
        self.hold, self.streak = hold, 0
        self.step1_done_at: int | None = None
        self.step2_ever = False
        self.step2_first_at: int | None = None

    def update(self, t: int, step1_ok: bool, step2_ok: bool) -> None:
        if step2_ok and not self.step2_ever:
            self.step2_ever, self.step2_first_at = True, t
        self.streak = self.streak + 1 if step1_ok else 0
        if self.step1_done_at is None and self.streak >= self.hold:
            self.step1_done_at = t

    def finish(self, t: int) -> None:
        """The task is solved, so step 1 is done too, even if its goal has not yet held for long."""
        if self.step1_done_at is None:
            self.step1_done_at = t

    @property
    def current(self) -> int:
        return 0 if self.step1_done_at is None else 1

SUBSETS: dict[str, tuple[str, list[int]]] = {
    "compose": ("libero_10", sorted(COMPOSE)),
    "steps": ("libero_90", STEPS),
    "rest": ("libero_10", REST),
}
