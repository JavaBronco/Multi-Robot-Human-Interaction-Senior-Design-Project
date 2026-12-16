"""Robot ``AgentPolicy`` backends. Importing this package registers them with ``make_policy``.

| backend      | needs                         | use                                    |
|--------------|-------------------------------|----------------------------------------|
| mock         | nothing (CPU)                 | tests, dev, HCI demos                  |
| astar        | the role (full map)           | expert demonstrator, upper bound       |
| masked_ppo   | a core.train checkpoint       | baseline and expert                    |
| openvla      | transformers + 7B weights     | zero-shot baseline / fine-tuned model  |
| log_rules    | nothing (CPU)                 | text-only: reads the action log        |
| log_llm      | transformers + local text LM  | text-only LM on the shared action log  |
"""

from apps.robot_grid.policies import action_log, astar, masked_ppo, mock, openvla  # noqa: F401
