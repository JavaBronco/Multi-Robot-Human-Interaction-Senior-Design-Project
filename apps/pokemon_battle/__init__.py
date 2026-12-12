"""Pokémon Gen 3 battles (the Pokémon team's Showdown simulator) as a task for the joint model.

The simulator lives in its own repository (``Poke-Battle-Sim``, not modified here). This package
only *adapts* it to the shared interfaces:

* ``snapshot``    live poke-env battle -> plain-JSON snapshot at each decision prompt;
                  10 actions (move slots 1-4, team slots 1-6) <-> Showdown orders
* ``action_log``  snapshot -> the shared numbered action log (``core.embodied.action_log``)
* ``render``      snapshot -> a battle-screen image (the screenshot the model sees)
* ``players``     poke-env players: record the cartridge NPC AI's choices, or let any
                  ``AgentPolicy`` play
* ``collect``     run battles against saved trainers and write ``DecisionRecord`` datasets

The snapshot, action log and renderer need only poke-env's static data, so they are tested
without a server; ``players`` and ``collect`` need the local Showdown server.
"""

EMBODIMENT = "pokemon_battle"
N_MOVES = 4
TEAM_SIZE = 6
N_ACTIONS = N_MOVES + TEAM_SIZE
ACTION_NAMES = tuple(f"move {i}" for i in range(1, N_MOVES + 1)) + tuple(
    f"switch {i}" for i in range(1, TEAM_SIZE + 1)
)
