"""Run singles battles against saved cartridge trainers, through the simulator's own runner.

Benchmark setup ("mirror match"): for every battle a trainer is drawn from one *split* of the
trainer catalogue and *both* sides get that trainer's party. The opponent is the cartridge NPC AI;
our side is any player (a policy, the simulator's heuristic, random...). With identical teams a
50% win rate means "as good as the cartridge AI", which keeps the number meaningful (the
simulator's default player team is level 100 and wins regardless of skill).

Trainer splits are fixed by numeric id: ``id % 10 == 0`` test, ``== 1`` val, otherwise train, so
test battles use teams never seen in training.

Needs the local Showdown server (``python scripts/start_showdown.py`` in Poke-Battle-Sim).
"""

import asyncio
import json
from typing import Any

from apps.pokemon_battle.sim_path import use_sim

use_sim()
from agents import AGENTS  # noqa: E402  (Poke-Battle-Sim)
from battle.battle_runner import BattleRunner  # noqa: E402
from battle.trainers import TrainerPool  # noqa: E402
from scripts.trainers import export_team  # noqa: E402


def trainer_split(numeric_id: int) -> str:
    r = numeric_id % 10
    return "test" if r == 0 else "val" if r == 1 else "train"


def split_trainers(split: str) -> list[dict[str, Any]]:
    return [t for t in TrainerPool("random").trainers if trainer_split(t["numeric_id"]) == split]


def mirror_team(trainer: dict[str, Any]) -> str:
    """The trainer's party for *our* side: same Pokémon, non-NPC nicknames (unique per slot)."""
    return export_team(trainer, npc=True).replace(f"NPC{trainer['numeric_id']}-", "Ours")


async def run_battles(
    player_cls: type,
    split: str,
    n_battles: int,
    *,
    npc_cls: type | None = None,
    trainer_seed: int = 0,
    port: int = 8000,
    timeout: float = 120,
    on_trainer=None,
) -> dict[str, Any]:
    """``player_cls`` (a poke-env Player class) vs the cartridge NPC AI on ``split`` trainers."""
    trainers = split_trainers(split)
    if not trainers:
        raise ValueError(f"no trainers in split {split}")
    key, npc_key = f"_ours_{id(player_cls)}", "npc"
    saved_npc = AGENTS[npc_key]
    AGENTS[key] = player_cls
    if npc_cls is not None:
        AGENTS[npc_key] = npc_cls
    try:
        first = trainers[0]
        runner = BattleRunner(
            key,
            "npc",
            battle_format="gen3trainer",
            player_team=mirror_team(first),
            port=port,
            timeout=timeout,
            trainer=str(first["numeric_id"]),
            trainer_seed=trainer_seed,
        )
        # Draw from this split only (the runner's pool covers the whole catalogue).
        runner.trainer_pool.fixed = None
        runner.trainer_pool.trainers = trainers
        async with runner:
            ours = runner.players[0]
            pool_select = runner.trainer_pool.select

            def select():
                profile = pool_select()
                ours.update_team(mirror_team(profile))
                if on_trainer:
                    on_trainer(profile)
                return profile

            runner.trainer_pool.select = select
            return await runner.run(n_battles)
    finally:
        AGENTS.pop(key, None)
        AGENTS[npc_key] = saved_npc


def run(player_cls: type, split: str, n_battles: int, **kw: Any) -> dict[str, Any]:
    return asyncio.run(run_battles(player_cls, split, n_battles, **kw))


def summarize(result: dict[str, Any]) -> dict[str, Any]:
    battles = result["battles"]
    n = max(result["completed"], 1)
    return {
        "battles": result["completed"],
        "win_rate": result["wins"] / n,
        "losses": result["losses"],
        "draws": result["draws"],
        "mean_turns": sum(b["turns"] for b in battles) / n,
        "trainers": len({b["trainer"]["id"] for b in battles if "trainer" in b}),
        "seconds": result["seconds"],
    }


if __name__ == "__main__":  # quick check: the simulator's heuristic vs the NPC AI on test trainers
    print(json.dumps(summarize(run(AGENTS["heuristic"], "test", 5)), indent=2))
