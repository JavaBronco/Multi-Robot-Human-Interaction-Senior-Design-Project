"""What "it worked" means in a battle, for the shared attempt memory (core.embodied.context).

Reads only the player's own snapshots. A choice made progress if the foe lost HP or fainted, or if
anything else a move can change did change (status, stat stages, field, our HP going up). A move
that never came out (asleep, fainted first, missed) is unclear, not a failure.
"""

from typing import Any

from core.embodied.context import (
    CERTAIN_FAIL,
    NO_EFFECT,
    PROGRESS,
    UNCLEAR,
    EpisodeContext,
    register_adapter,
)

Snap = dict[str, Any]


class BattleAdapter:
    def situation(self, state: Snap) -> str:
        me, foe = state["me"] or {}, state["foe"] or {}
        return f"{me.get('species')} vs {foe.get('species')}"

    def outcome(self, before: Snap, option: str, after: Snap) -> str:
        me, foe, me2, foe2 = before["me"], before["foe"], after["me"], after["foe"]
        if before["force_switch"] or not (me and foe and me2 and foe2):
            return UNCLEAR
        if after["foe_fainted"] > before["foe_fainted"]:
            return PROGRESS
        if foe2["species"] != foe["species"]:
            return UNCLEAR
        if foe2["hp_fraction"] < foe["hp_fraction"]:
            return PROGRESS
        if option.startswith("switch to "):
            return NO_EFFECT
        if me2["species"] != me["species"]:
            return UNCLEAR
        pp = [{m["name"]: m["pp"] for m in s["moves"]}.get(option.removeprefix("use "))
              for s in (before, after)]  # fmt: skip
        if None in pp or pp[1] >= pp[0]:
            return UNCLEAR
        name = foe["species"].capitalize()
        if f"It doesn't affect foe {name}." in after["last_turn"]:
            return CERTAIN_FAIL
        if f"your {me['species'].capitalize()}'s attack missed." in after["last_turn"]:
            return UNCLEAR
        changed = (
            foe2["status"] != foe["status"]
            or foe2["boosts"] != foe["boosts"]
            or me2["boosts"] != me["boosts"]
            or me2["hp_fraction"] > me["hp_fraction"]
            or any(before[k] != after[k]
                   for k in ("weather", "side_conditions", "foe_side_conditions"))
        )  # fmt: skip
        return PROGRESS if changed else NO_EFFECT


register_adapter("pokemon_battle", BattleAdapter)


def worth_trying(ctx: EpisodeContext, snap: Snap) -> Snap:
    """The snapshot with the options that keep failing here marked as not selectable."""
    from apps.pokemon_battle.action_log import battle_candidates

    names = {c.action: c.name for c in battle_candidates(snap)}
    keep = set(ctx.options(snap, list(names.values())))
    if snap["force_switch"]:  # a replacement is not a repeat of an earlier switch
        return snap
    legal = [a for a in snap["legal"] if names.get(a) in keep]
    return snap | {
        "legal": legal,
        "moves": [m | {"legal": m["legal"] and m["slot"] - 1 in legal} for m in snap["moves"]],
        "team": [t | {"legal": t["legal"] and t["slot"] + 3 in legal} for t in snap["team"]],
    }
