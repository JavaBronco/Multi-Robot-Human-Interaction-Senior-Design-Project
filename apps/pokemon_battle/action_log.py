"""Battle snapshot -> the shared action log, the same text format the rovers use.

Embodiment: pokemon_battle
Task: Win the battle. Choose this turn's action.
Status: turn 3; your Swampert Lv100 HP 312/404 (77%) vs foe Geodude Lv14 HP 40% (paralyzed)
Your team: Swampert 77% (active); Sceptile 100%; Blaziken fainted
Foe: Rock/Ground; 2 seen, 1 fainted
Last turn: your Swampert used Surf. It's super effective! foe Nosepass fainted. ...
Recent: none
Legal actions:
 1. use Surf (Water, power 95, x4 super effective, STAB, PP 14/24)
 2. use Earthquake (Ground, power 100, x1, STAB, PP 16/16)
 3. switch to Sceptile (HP 100%, foe's types hit it x2)
Answer with the number of one legal action.
"""

from typing import Any

import numpy as np

from apps.pokemon_battle import ACTION_NAMES, EMBODIMENT, N_MOVES
from apps.pokemon_battle.snapshot import legal_mask
from core.embodied.action_log import ActionCandidate, format_action_log
from core.embodied.types import Observation

TASK = "Win the battle. Choose this turn's action."


def _eff_text(mult: float | None) -> str:
    if mult is None:
        return ""
    if mult == 0:
        return "no effect (x0)"
    word = "super effective" if mult > 1 else "not very effective" if mult < 1 else ""
    return f"x{mult:g} {word}".strip()


def _name(species: str) -> str:
    return species.replace("-", " ").title() if species else "?"


def battle_candidates(snap: dict[str, Any]) -> tuple[ActionCandidate, ...]:
    """Every legal action with what the player can predict about it, in action-index order."""
    by_action: dict[int, ActionCandidate] = {}
    for m in snap["moves"]:
        if not m["legal"]:
            continue
        e: dict[str, Any] = {"note": m["type"]}
        if m["power"]:
            e["power"] = m["power"]
            eff = _eff_text(m["effectiveness"])
            if eff:
                e["note2"] = eff
            if m["stab"]:
                e["note3"] = "STAB"
        else:
            e["note2"] = "status move"
        if m["accuracy"] < 100:
            e["accuracy"] = m["accuracy"]
        e["PP"] = f"{m['pp']}/{m['max_pp']}"
        by_action[m["slot"] - 1] = ActionCandidate(m["slot"] - 1, f"use {m['name']}", e)
    for t in snap["team"]:
        if not t["legal"]:
            continue
        e = {"HP": f"{round(100 * t['hp_fraction'])}%"}
        if t["status"]:
            e["note"] = t["status"]
        if t["worst_hit_from_foe_types"] is not None:
            e["note2"] = f"foe's types hit it x{t['worst_hit_from_foe_types']:g}"
        a = N_MOVES + t["slot"] - 1
        by_action[a] = ActionCandidate(a, f"switch to {_name(t['species'])}", e)
    return tuple(by_action[a] for a in sorted(by_action))


def _describe(c: ActionCandidate) -> str:
    """Like ``ActionCandidate.describe`` but with free-text notes shown without their key."""
    parts = []
    for k, v in c.effects.items():
        parts.append(str(v) if k.startswith("note") else f"{k} {v}")
    return f"{c.name} ({', '.join(parts)})" if parts else c.name


def status_text(snap: dict[str, Any]) -> str:
    me, foe = snap["me"], snap["foe"]
    parts = [f"turn {snap['turn']}"]
    if me:
        st = f", {me['status']}" if me["status"] else ""
        parts.append(
            f"your {_name(me['species'])} Lv{me['level']} HP {me['hp']}/{me['max_hp']} "
            f"({round(100 * me['hp_fraction'])}%{st})"
        )
    if foe:
        st = f", {foe['status']}" if foe["status"] else ""
        parts.append(
            f"vs foe {_name(foe['species'])} Lv{foe['level']} "
            f"HP {round(100 * foe['hp_fraction'])}%{st}"
        )
    if snap["force_switch"]:
        parts.append("your Pokémon fainted: choose a replacement")
    return "; ".join(parts)


def team_text(snap: dict[str, Any]) -> str:
    out = []
    for t in snap["team"]:
        state = (
            "fainted"
            if t["fainted"]
            else f"{round(100 * t['hp_fraction'])}%" + (f" {t['status']}" if t["status"] else "")
        )
        out.append(f"{_name(t['species'])} {state}" + (" (active)" if t["active"] else ""))
    return "; ".join(out)


def foe_text(snap: dict[str, Any]) -> str:
    foe = snap["foe"]
    parts = []
    if foe:
        parts.append("/".join(foe["types"]))
        if foe["boosts"]:
            parts.append(
                "boosts " + ", ".join(f"{k} {v:+d}" for k, v in sorted(foe["boosts"].items()))
            )
        if foe.get("known_moves"):
            parts.append("seen moves " + ", ".join(foe["known_moves"]))
    parts.append(f"{snap['foe_seen']} seen, {snap['foe_fainted']} fainted")
    return "; ".join(parts)


def battle_action_log(
    snap: dict[str, Any], history: tuple[str, ...] = ()
) -> tuple[tuple[ActionCandidate, ...], str]:
    cands = battle_candidates(snap)
    field = [*snap["weather"], *(f"your side: {c}" for c in snap["side_conditions"]),
             *(f"foe side: {c}" for c in snap["foe_side_conditions"])]  # fmt: skip
    extra = {
        "Your team": team_text(snap),
        "Foe": foe_text(snap),
        "Field": ", ".join(field),
        "Last turn": " ".join(snap["last_turn"]),
    }
    log = format_action_log(
        cands, embodiment=EMBODIMENT, task=TASK, status_text=status_text(snap),
        history=history, extra_sections=extra,
    )  # fmt: skip
    # Re-render the action lines with free-text notes (types, effectiveness) unlabeled.
    lines = log.splitlines()
    start = lines.index("Legal actions:") + 1
    for i, c in enumerate(cands):
        lines[start + i] = f" {i + 1}. {_describe(c)}"
    return cands, "\n".join(lines)


def battle_observation(
    snap: dict[str, Any], image: np.ndarray | None = None, history: tuple[str, ...] = ()
) -> Observation:
    cands, log = battle_action_log(snap, history)
    me, foe = snap["me"] or {}, snap["foe"] or {}
    status = {
        "hp": me.get("hp_fraction", 0.0),
        "foe_hp": foe.get("hp_fraction", 0.0),
        "turn": snap["turn"],
        "force_switch": snap["force_switch"],
    }
    return Observation(
        image=image,
        instruction=TASK,
        status=status,
        embodiment=EMBODIMENT,
        raw=None,
        actions=cands,
        action_log=log,
        history=history,
    )


__all__ = ["ACTION_NAMES", "battle_action_log", "battle_candidates", "battle_observation",
           "legal_mask"]  # fmt: skip
