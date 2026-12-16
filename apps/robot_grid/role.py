"""``RobotRole``: the robot implementation of ``core.embodied.AgentRole``."""

from collections import deque
from typing import Any

import numpy as np

from apps.robot_grid.action_mapping import parse_action
from apps.robot_grid.env import RobotGridEnv
from apps.robot_grid.instructions import InstructionBuilder, visible_terrain
from apps.robot_grid.obs_adapter import EMBODIMENT, RobotObsAdapter
from apps.robot_grid.render import GridRenderer, Renderer
from apps.robot_grid.rules import ACTION_NAMES
from core.embodied.agent_role import StepResult
from core.embodied.types import Observation
from core.interfaces.env_api import ACTION_MASK_KEY, SCENARIO_SEED_KEY


class RobotRole:
    """Wraps ``RobotGridEnv`` + ``RobotObsAdapter``; the HCI controller drives this."""

    embodiment = EMBODIMENT
    action_names = ACTION_NAMES

    def __init__(
        self,
        env: RobotGridEnv | None = None,
        env_cfg: dict[str, Any] | None = None,
        renderer: Renderer | None = None,
        instructions: InstructionBuilder | None = None,
        image_size: int = 224,
        randomize_instructions: bool = False,
        seed: int = 0,
        history_len: int = 3,
    ) -> None:
        self.env = env or RobotGridEnv(**(env_cfg or {}))
        self.adapter = RobotObsAdapter(
            renderer or GridRenderer(image_size),
            instructions or InstructionBuilder(randomize=randomize_instructions, seed=seed),
        )
        self.human_task: str | None = None
        self.scenario_seed: int | None = None
        self._raw: dict[str, np.ndarray] = {}
        self._seed = seed
        self._first_reset = True
        self.recent: deque[str] = deque(maxlen=history_len)

    def reset(self, scenario_seed: int | None = None) -> Observation:
        options = {SCENARIO_SEED_KEY: scenario_seed} if scenario_seed is not None else None
        seed = self._seed if self._first_reset else None
        self._first_reset = False
        self._raw, info = self.env.reset(seed=seed, options=options)
        self.scenario_seed = info[SCENARIO_SEED_KEY]
        self.human_task = None
        self.recent.clear()
        return self.observe()

    def observe(self) -> Observation:
        return self.adapter(self.env, self._raw, self.human_task, tuple(self.recent))

    def legal_mask(self) -> np.ndarray:
        return self._raw[ACTION_MASK_KEY]

    def step(self, action: int) -> StepResult:
        self._raw, reward, terminated, truncated, info = self.env.step(int(action))
        self.recent.append(
            f"{ACTION_NAMES[int(action)]} ({'no-op' if info.get('illegal_action') else 'ok'})"
        )
        done = terminated or truncated
        return StepResult(self.observe(), reward, done, bool(info.get("is_success", False)), info)

    def set_instruction(self, text: str | None) -> None:
        self.human_task = text or None

    def set_goal(self, goal: Any) -> None:
        if isinstance(goal, str):
            goal = tuple(int(v) for v in goal.replace(",", " ").split())
        self.env.set_goal(goal)
        self._raw = self.env._obs()  # status (goal offset) changed

    def parse_action(self, text: str) -> int:
        return parse_action(text)

    def describe(self) -> dict[str, Any]:
        env = self.env
        return {
            "position": env.pos,
            "goal": env.goal,
            "grid_size": (env.height, env.width),
            "visible_terrain": visible_terrain(env),
            "legal_actions": [ACTION_NAMES[a] for a in np.flatnonzero(self.legal_mask())],
            "scenario_seed": self.scenario_seed,
        }


def make_role(cfg: dict[str, Any]) -> RobotRole:
    """Config factory used by the HCI CLI and evaluation (``hci.role: apps.robot_grid.role``)."""
    render = cfg.get("render", {})
    instr = cfg.get("instructions", {})
    return RobotRole(
        env_cfg=cfg.get("env", {}),
        image_size=render.get("image_size", 224),
        instructions=InstructionBuilder(
            randomize=instr.get("randomize", False),
            seed=cfg.get("seed", 0),
            append_status=instr.get("append_status", True),
        ),
        seed=cfg.get("seed", 0),
    )
