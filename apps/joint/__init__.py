"""The joint model: one policy for every task (rover team missions and Pokémon battles).

* ``policies``    task-agnostic ``AgentPolicy`` backends (baselines and the single-model path)
* ``eval_joint``  one report for one policy on both tasks: offline agreement with the experts
                  on held-out decision records, rover missions, and battles vs the cartridge AI
"""
