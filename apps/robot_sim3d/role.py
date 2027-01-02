"""``Sim3DRole``: the Phase 2 robot behind the same ``AgentRole`` API as Phase 1.

Everything above the env is reused: the HCI controller, Q&A, the action log, and every policy
backend (mock, astar, masked_ppo, log_rules, log_llm, openvla). Only the env and the camera
change. ``use_image=False`` skips camera rendering for text-only agents.
"""

from typing import Any

from apps.robot_grid.instructions import InstructionBuilder
from apps.robot_grid.role import RobotRole
from apps.robot_sim3d.env import RobotSim3DEnv
from apps.robot_sim3d.render import EgoRenderer

EMBODIMENT = "robot_sim3d"


class Sim3DRole(RobotRole):
    embodiment = EMBODIMENT

    def __init__(
        self,
        env: RobotSim3DEnv | None = None,
        env_cfg: dict[str, Any] | None = None,
        use_image: bool = False,
        image_size: int = 224,
        instructions: InstructionBuilder | None = None,
        seed: int = 0,
        history_len: int = 3,
    ) -> None:
        env = env or RobotSim3DEnv(**(env_cfg or {}))
        super().__init__(
            env=env,
            instructions=instructions,
            renderer=EgoRenderer(image_size) if use_image else None,
            seed=seed,
            history_len=history_len,
        )
        if not use_image:
            self.adapter.renderer = None
        self.adapter.embodiment = EMBODIMENT

    def describe(self) -> dict[str, Any]:
        facts = super().describe()
        facts["height_here_m"] = round(self.env.grid.top(self.env.pos), 2)
        return facts


def make_role(cfg: dict[str, Any]) -> Sim3DRole:
    """Config factory (``hci.role: apps.robot_sim3d.role``)."""
    instr = cfg.get("instructions", {})
    return Sim3DRole(
        env_cfg=cfg.get("env", {}),
        use_image=cfg.get("render", {}).get("use_image", False),
        image_size=cfg.get("render", {}).get("image_size", 224),
        instructions=InstructionBuilder(
            randomize=instr.get("randomize", False),
            seed=cfg.get("seed", 0),
            append_status=instr.get("append_status", True),
        ),
        seed=cfg.get("seed", 0),
    )
