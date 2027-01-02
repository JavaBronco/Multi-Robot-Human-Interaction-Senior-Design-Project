"""Context the LIBERO policy builds for itself while acting. No simulator goal checks, no training.

The MiniVLA checkpoint sees one frame, so once nothing moves it repeats the same action until time
runs out. ``SelfContext`` watches only what a real robot knows (its own arm position, finger width
and commands, and the instruction), writes events to the shared ``EpisodeMemory``, and uses them:

    stuck            the arm has moved < 1 cm in 30 steps
    grasped          the gripper was told to close for 20 steps and is still held open by something
    missed           it closed on nothing while the step is to pick or put something
    released         it opened again after a grasp
    idle             60 steps have passed since it let go, with no new grasp
    stuck, holding   -> let go, then move the arm back to where it started
    idle             -> move the arm back; next step, or try again
    missed           -> move the arm back at once and try again
    stuck, otherwise -> move the arm back to where it started and try again
    two-step tasks   -> a step counts as finished once something was grasped and released during
                        it; then the instruction for the other step is given

``mode="varied"`` is the memory plus one change: when a step has already failed, the next try starts
5 cm away from the usual start pose, in a direction not used yet (first: away from the last miss).
A step's first try still starts from the usual pose.

``mode="goal"`` is the memory plus remembered movements (apps.libero.movement): for each step, where
the hand grabbed and let go in human demonstrations. The distance from the arm to that spot is
tracked as the estimated distance from the goal:

    off_course       no closer to the spot for 60 steps, and still more than 4 cm away
    any failed try   -> move to the demonstrated approach pose, then the model takes over again
    holding, stuck away from the place spot -> carry it to the approach pose instead of letting go

A step's first try is always left to the model.

``mode="retry"`` is the baseline without memory: go back to the start pose when stuck, nothing else.
"""

from __future__ import annotations

import re

import numpy as np

from apps.libero.movement import load
from core.embodied.context import EpisodeMemory, Event

STUCK_STEPS, STUCK_M = 30, 0.01
IDLE_STEPS = 60  # after letting go, how long to wait for a new grasp before moving on
# closing on nothing takes about 20 steps and ends at 1 mm; a held bowl rim is 5 mm
GRASP_STEPS, GRASP_WIDTH = 20, 0.003
OPEN_STEPS, HOME_STEPS, HOME_M, HOME_RAD = 10, 80, 0.01, 0.1
VARY_M, VARY_TURNS = 0.05, (0.0, 0.5, -0.5, 1.0)  # retry offset (m) and its direction (x pi)
STALL_STEPS, STALL_M, NEAR_M = 60, 0.01, 0.04  # goal mode: when progress counts as stopped
POS_SCALE, ROT_SCALE = 0.05, 0.5  # the arm controller's largest move per command (m, rad)


def split_instruction(text: str) -> list[str]:
    """'turn on the stove and put the moka pot on it' -> two single-step instructions, in the
    wording of LIBERO-90. Hand-written for LIBERO's phrasing; anything else stays whole."""
    text = text.strip().lower()
    if m := re.fullmatch(r"put both (the .+?) and (the .+?) in the basket", text):
        return [f"pick up {x} and put it in the basket" for x in m.groups()]
    if text.startswith("pick"):
        return [text]
    if m := re.fullmatch(r"(stack (the .+?) on .+) and place them (in .+)", text):
        return [m[1], f"put {m[2]} {m[3]}"]
    first, *rest = re.split(r" and (?=(?:put|close|open|turn)\b)", text)
    if len(rest) != 1:
        return [text]
    target = re.split(r" (?:in|on|to) (?=the )", first)[-1]  # what "it" refers to
    target = re.sub(r"^(?:open|close) ", "", target)
    second = re.sub(r" inside$", " in it", rest[0])
    return [first, re.sub(r"\bit$", target, second)]


def rotation_error(home: np.ndarray, now: np.ndarray) -> np.ndarray:
    """Rotation vector that turns orientation `now` into `home` (quaternions as x, y, z, w)."""
    x1, y1, z1, w1 = home
    x2, y2, z2, w2 = -now[0], -now[1], -now[2], now[3]
    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    v = np.array([w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                  w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                  w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])  # fmt: skip
    if w < 0:
        w, v = -w, -v
    n = np.linalg.norm(v)
    return np.zeros(3) if n < 1e-9 else v / n * 2 * np.arctan2(n, w)


class SelfContext:
    def __init__(self, instruction: str, obs: dict, mode: str = "memory", movements=None):
        if mode not in ("memory", "retry", "varied", "goal"):
            raise ValueError(f"unknown context mode {mode!r}")
        self.mode, self.memory = mode, EpisodeMemory()
        self.parts = split_instruction(instruction) if mode != "retry" else [instruction]
        self.part = 0
        self.home = obs["robot0_eef_pos"].copy(), obs["robot0_eef_quat"].copy()
        if mode == "goal" and movements is None:
            movements = load()
        self.moves = (movements or {}).get(instruction.strip().lower(), [])
        self.best, self.stalled = np.inf, 0  # closest to the remembered spot; steps since then
        self.carrying, self.carries = False, 0  # moving while holding; times done for this grasp
        self.facing = self.home[1]
        self.target = self.home[0]  # where the next recovery move ends
        self.failed_at: dict[str, np.ndarray] = {}  # instruction -> last failure
        self.t = self.closing = 0
        self.holding = False
        self.since_release: int | None = None
        self.first_stuck: int | None = None
        self.path: list[np.ndarray] = []
        self.opening = self.homing = 0  # steps left of each recovery move

    @property
    def instruction(self) -> str:
        return self.parts[self.part]

    def _needs_grasp(self) -> bool:
        """Is closing on nothing a failed grab during this step?"""
        return self.instruction.startswith(("pick", "put"))

    def _event(self, kind: str, salience: float = 1.0) -> None:
        self.memory.add(Event(self.t, kind, self.instruction, salience))

    def recovery(self, obs: dict) -> np.ndarray | None:
        """The recovery command for this step, or None when the model should act."""
        if self.opening:
            self.opening -= 1
            return np.array([0, 0, 0, 0, 0, 0, -1.0])
        if not self.homing:
            return None
        self.homing -= 1
        dp = self.target - obs["robot0_eef_pos"]
        dr = rotation_error(self.facing, obs["robot0_eef_quat"])
        if np.linalg.norm(dp) < HOME_M and np.linalg.norm(dr) < HOME_RAD:
            self.homing = 0
            return None
        if dp[2] > 0.03:  # rise first, so the arm does not sweep across the table
            dp = np.array([0, 0, dp[2]])
        a = np.concatenate([dp / POS_SCALE, dr / ROT_SCALE, [1.0 if self.carrying else -1.0]])
        return np.clip(a, -1, 1)

    def update(self, obs: dict, action: np.ndarray, recovering: bool) -> None:
        """Watch what the last command did, and plan a recovery if the arm is stuck."""
        self.t += 1
        if recovering:
            self.path, self.closing = [], 0
            self.best, self.stalled = np.inf, 0
            return
        self.carrying = False
        if self.since_release is not None:
            self.since_release += 1
        width = float(obs["robot0_gripper_qpos"][0] - obs["robot0_gripper_qpos"][1])
        self.closing = self.closing + 1 if action[-1] > 0 else 0
        if not self.holding and self.closing == GRASP_STEPS:
            if width > GRASP_WIDTH:
                self.holding, self.since_release = True, None
                self.carries, self.best, self.stalled = 0, np.inf, 0
                self._event("grasped")
            elif self.mode != "retry" and self._needs_grasp():
                self._event("missed", 2)
                self.failed_at[self.instruction] = obs["robot0_eef_pos"].copy()
                self.path = []
                self._go_home()
                return
        elif self.holding and self.closing == 0:
            self._release()
        elif self.holding and width <= GRASP_WIDTH:
            self.holding = False
            self._event("dropped", 2)
        self.path = [*self.path, obs["robot0_eef_pos"].copy()][-STUCK_STEPS:]
        if len(self.path) == STUCK_STEPS and np.linalg.norm(np.ptp(self.path, axis=0)) < STUCK_M:
            self._stuck()
        elif self.mode != "retry" and (self.since_release or 0) >= IDLE_STEPS:
            self._stuck("idle")
        elif self._off_course(obs):
            self._stuck("off_course")

    def _spot(self) -> dict | None:
        """The remembered movement for what the hand has to do next, if there is one."""
        step = self.moves[self.part] if self.part < len(self.moves) else {}
        return step.get("place" if self.holding else "grasp")

    def _off_course(self, obs: dict) -> bool:
        spot = self._spot()
        if spot is None or self.since_release is not None:  # just let go: "idle" handles it
            return False
        d = float(np.linalg.norm(obs["robot0_eef_pos"] - np.array(spot["spot"])))
        if d < self.best - STALL_M:
            self.best, self.stalled = d, 0
        else:
            self.stalled += 1
        return self.stalled >= STALL_STEPS and d > NEAR_M

    def _go_to(self, spot: dict) -> None:
        self.homing, self.path = HOME_STEPS, []
        self.target, self.facing = np.array(spot["approach"]), np.array(spot["quat"])

    def _tries(self, step: str) -> int:
        """How many tries at this step have already ended without the task being finished."""
        return sum(self.memory.count(k, step) for k in ("missed", "stuck", "idle", "off_course"))

    def _go_home(self) -> None:
        self.homing, (self.target, self.facing) = HOME_STEPS, self.home
        tries = self._tries(self.instruction)
        if self.mode == "goal" and tries and (spot := self._spot()):
            self._go_to(spot)
            return
        if self.mode != "varied" or not tries:
            return
        away = (self.home[0] - self.failed_at.get(self.instruction, self.home[0]))[:2]
        angle = np.arctan2(away[1], away[0]) if np.linalg.norm(away) > 1e-6 else 0.0
        angle += np.pi * VARY_TURNS[(tries - 1) % len(VARY_TURNS)]
        self.target = self.home[0] + VARY_M * np.array([np.cos(angle), np.sin(angle), 0.0])

    def _release(self) -> None:
        self.holding, self.since_release = False, 0
        self._event("released", 3)

    def _stuck(self, why: str = "stuck") -> None:
        self._event(why, 2)
        self.first_stuck = self.first_stuck or self.t
        if self.path:
            self.failed_at[self.instruction] = self.path[-1]
        self.path = []
        if self.mode == "retry":
            self._go_home()
            return
        if self.holding and not self.carries and (spot := self._spot()):
            here = self.failed_at[self.instruction]
            if np.linalg.norm(here - np.array(spot["spot"])) > NEAR_M:
                self.carrying, self.carries = True, 1
                self._go_to(spot)
                return
        if self.holding:
            self.opening = OPEN_STEPS
            self._release()
        self.since_release = None
        if len(self.parts) == 2:
            # go to the step with the least evidence of being finished, then the least tried
            self.part = min((0, 1), key=lambda i: (
                self.memory.count("released", self.parts[i]) > 0,
                self.memory.count("stuck", self.parts[i])
                + self.memory.count("idle", self.parts[i]), i))  # fmt: skip
        self._go_home()
