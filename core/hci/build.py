"""Build a role, policy and Q&A backend from one config (shared by the CLI and evaluation).

Config keys::

    hci:
      role: apps.robot_grid.role:make_role     # "module:function", called with the config
      policy_modules: [apps.robot_grid.policies]  # imported so their backends register
    policy: {backend: mock, ...}
    qa: {backend: mock}
"""

import importlib
from typing import Any

from core.embodied.agent_policy import AgentPolicy, make_policy
from core.embodied.agent_role import AgentRole


def load_object(spec: str) -> Any:
    module, _, attr = spec.partition(":")
    return getattr(importlib.import_module(module), attr)


def build_role(cfg: dict[str, Any]) -> AgentRole:
    hci = cfg.get("hci", {})
    for module in hci.get("policy_modules", []):
        importlib.import_module(module)
    return load_object(hci["role"])(cfg)


def build_policy(
    cfg: dict[str, Any], role: AgentRole, policy_cfg: dict[str, Any] | None = None
) -> AgentPolicy:
    return make_policy(policy_cfg or cfg["policy"], role=role)
