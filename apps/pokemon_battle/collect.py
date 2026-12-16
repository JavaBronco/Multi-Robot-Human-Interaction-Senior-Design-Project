"""Record the cartridge NPC AI's battle decisions as ``DecisionRecord`` data (the Pokémon half).

Mirror matches against trainers from one split (see ``battles``): the NPC AI plays the trainer's
team, the simulator's heuristic agent plays the same team on the other side, and every NPC
decision is recorded with its battle-screen image and action log. Bag-item turns are skipped
(items are not part of the 10-action space).

Start the server first (in Poke-Battle-Sim: ``python scripts/start_showdown.py``), then:

    python -m apps.pokemon_battle.collect --out data/joint --split train --battles 300
    python -m apps.pokemon_battle.collect --out data/joint --split test --battles 60
"""

import argparse
import json

from apps.pokemon_battle.battles import AGENTS, run, summarize
from apps.pokemon_battle.players import BattleRecorder, RecordingNPCAgent
from core.embodied.records import RecordWriter


def collect(
    out: str,
    split: str,
    battles: int,
    *,
    images: bool = True,
    opponent: str = "heuristic",
    trainer_seed: int = 0,
    port: int = 8000,
) -> dict:
    with RecordWriter(out) as writer:
        recorder = BattleRecorder(writer, split, use_image=images)

        def on_trainer(profile):
            recorder.trainer = profile

        result = run(
            AGENTS[opponent],
            split,
            battles,
            npc_cls=RecordingNPCAgent.bound(recorder),
            trainer_seed=trainer_seed,
            port=port,
            on_trainer=on_trainer,
        )
        return {
            "records": writer.count,
            "skipped": recorder.skipped,
            **summarize(result),
            "npc_win_rate": result["losses"] / max(result["completed"], 1),
        }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--out", default="data/joint")
    ap.add_argument("--split", default="train", choices=("train", "val", "test"))
    ap.add_argument("--battles", type=int, default=100)
    ap.add_argument("--no-images", action="store_true")
    ap.add_argument("--opponent", default="heuristic", choices=("heuristic", "random"))
    ap.add_argument("--trainer-seed", type=int, default=0)
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    stats = collect(
        args.out,
        args.split,
        args.battles,
        images=not args.no_images,
        opponent=args.opponent,
        trainer_seed=args.trainer_seed,
        port=args.port,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
