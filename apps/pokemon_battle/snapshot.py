"""Live poke-env battle -> JSON snapshot at a decision prompt, and actions <-> Showdown orders.

Action space (singles): 0-3 = move slots 1-4 in the order Showdown's request lists them,
4-9 = team slots 1-6 in the request's party order (the numbering the Pokémon team's
``battle.actions`` uses). Legality comes from the latest Showdown request.

The snapshot holds only what the deciding player can know: its own team in full, the opponent's
active Pokémon as shown on screen (species, level, HP %, status, types, boosts) plus moves it has
revealed. It is plain JSON so it can be stored with a record and re-rendered later.
"""

from typing import Any

from apps.pokemon_battle import N_ACTIONS, N_MOVES

STAT_NAMES = {"atk": "Atk", "def": "Def", "spa": "SpA", "spd": "SpD", "spe": "Spe",
              "accuracy": "Acc", "evasion": "Eva"}  # fmt: skip


def _gen3():
    from poke_env.data import GenData

    return GenData.from_gen(3)


def move_info(move_id: str) -> dict[str, Any]:
    """Static Gen 3 data for a move id (type, power, category, accuracy, max PP)."""
    data = _gen3().moves
    base = "hiddenpower" if move_id.startswith("hiddenpower") else move_id
    m = data.get(move_id) or data.get(base) or {}
    mtype = m.get("type", "???")
    if move_id.startswith("hiddenpower") and len(move_id) > len("hiddenpower"):
        mtype = move_id[len("hiddenpower") :].rstrip("0123456789").capitalize() or mtype
    acc = m.get("accuracy", 100)
    return {
        "name": m.get("name", move_id),
        "type": mtype,
        "power": int(m.get("basePower", 0)),
        "category": m.get("category", "Status"),
        "accuracy": 100 if acc is True else int(acc),
        "max_pp": int(m.get("pp", 0) * 8 / 5) if m else 0,
    }


def type_multiplier(attack_type: str, defender_types: list[str]) -> float:
    chart = _gen3().type_chart
    mult = 1.0
    for t in defender_types:
        mult *= chart.get(t.upper(), {}).get(attack_type.upper(), 1.0)
    return mult


def _status(p) -> str | None:
    return p.status.name.lower() if p.status else None


def _types(p) -> list[str]:
    return [t.name.capitalize() for t in p.types if t is not None]


def _mon(p, own: bool) -> dict[str, Any]:
    out = {
        "species": p.species,
        "level": p.level,
        "hp_fraction": round(float(p.current_hp_fraction), 3),
        "status": _status(p),
        "types": _types(p),
        "boosts": {k: v for k, v in p.boosts.items() if v},
        "fainted": bool(p.fainted),
    }
    if own:
        out.update(hp=p.current_hp, max_hp=p.max_hp, item=p.item, ability=p.ability)
    else:
        out["known_moves"] = [m.id for m in p.moves.values()]
    return out


def _species_by_ident(battle) -> dict[str, str]:
    """'p2: NPCA1-1' style identifiers -> species, so event text shows species not nicknames."""
    out = {}
    for team in (battle.team, battle.opponent_team):
        for key, p in team.items():
            out[key.split(": ", 1)[-1]] = p.species
    return out


def last_turn_events(battle, max_lines: int = 8) -> list[str]:
    """Short text for what happened since the previous decision (from the protocol log)."""
    data = getattr(battle, "_replay_data", None) or []
    turns = [i for i, e in enumerate(data) if len(e) > 1 and e[1] == "turn"]
    start = turns[-2] if len(turns) >= 2 else (turns[-1] if turns else 0)
    species = _species_by_ident(battle)
    me = battle.player_role or "p1"

    def who(ident: str) -> str:
        side, _, nick = ident.partition(": ")
        name = species.get(nick, nick).capitalize()
        return f"your {name}" if side.startswith(me) else f"foe {name}"

    out: list[str] = []
    for e in data[start:]:
        if len(e) < 3:
            continue
        kind = e[1]
        if kind == "move":
            out.append(f"{who(e[2])} used {e[3]}.")
        elif kind in ("switch", "drag"):
            out.append(f"{who(e[2])} came in.")
        elif kind == "faint":
            out.append(f"{who(e[2])} fainted.")
        elif kind == "-supereffective":
            out.append("It's super effective!")
        elif kind == "-resisted":
            out.append("It's not very effective.")
        elif kind == "-immune":
            out.append(f"It doesn't affect {who(e[2])}.")
        elif kind == "-crit":
            out.append("A critical hit!")
        elif kind == "-miss":
            out.append(f"{who(e[2])}'s attack missed.")
        elif kind == "-status":
            out.append(f"{who(e[2])} is now {e[3]}.")
        elif kind in ("-boost", "-unboost") and len(e) > 4:
            sign = "rose" if kind == "-boost" else "fell"
            out.append(f"{who(e[2])}'s {STAT_NAMES.get(e[3], e[3])} {sign}.")
        elif kind == "-enditem" or kind == "-item":
            continue
    return out[-max_lines:]


def snapshot(battle) -> dict[str, Any]:
    """Everything the decision needs, as JSON. Singles only."""
    from poke_env.battle import DoubleBattle

    if isinstance(battle, DoubleBattle):
        raise NotImplementedError("doubles are not supported yet (one decision per position)")
    req = battle.last_request or {}
    me, foe = battle.active_pokemon, battle.opponent_active_pokemon
    force = bool(battle.force_switch)
    available = {m.id for m in battle.available_moves}

    moves = []
    req_moves = (req.get("active") or [{}])[0].get("moves", []) if req.get("active") else []
    for slot, rm in enumerate(req_moves[:N_MOVES], start=1):
        mid = rm.get("id", "")
        info = move_info(mid)
        legal = (
            not force
            and not rm.get("disabled")
            and any(a == mid or (mid == "hiddenpower" and a.startswith(mid)) for a in available)
        )
        eff = type_multiplier(info["type"], _types(foe)) if foe and info["power"] else None
        moves.append(
            {
                "slot": slot,
                "id": mid,
                **info,
                "pp": rm.get("pp"),
                "max_pp": rm.get("maxpp", info["max_pp"]),
                "disabled": bool(rm.get("disabled")),
                "stab": bool(me and info["type"] in _types(me) and info["power"]),
                "effectiveness": eff,
                "legal": legal,
            }
        )

    switchable = set(map(id, battle.available_switches))
    team = []
    for slot, member in enumerate(req.get("side", {}).get("pokemon", []), start=1):
        p = battle.team.get(member["ident"])
        if p is None:
            continue
        foe_mult = (
            max((type_multiplier(t, _types(p)) for t in _types(foe)), default=1.0) if foe else None
        )
        team.append(
            {
                "slot": slot,
                **_mon(p, own=True),
                "active": bool(member.get("active")),
                "worst_hit_from_foe_types": foe_mult,
                "legal": id(p) in switchable,
            }
        )

    legal = [m["slot"] - 1 for m in moves if m["legal"]] + [
        N_MOVES + t["slot"] - 1 for t in team if t["legal"]
    ]
    foe_seen = list(battle.opponent_team.values())
    return {
        "turn": battle.turn,
        "battle_tag": battle.battle_tag,
        "force_switch": force,
        "trapped": bool(battle.trapped),
        "me": _mon(me, own=True) if me else None,
        "foe": _mon(foe, own=False) if foe else None,
        "moves": moves,
        "team": team,
        "foe_seen": len(foe_seen),
        "foe_fainted": sum(p.fainted for p in foe_seen),
        "weather": [w.name.lower() for w in battle.weather],
        "side_conditions": [c.name.lower() for c in battle.side_conditions],
        "foe_side_conditions": [c.name.lower() for c in battle.opponent_side_conditions],
        "last_turn": last_turn_events(battle),
        "legal": sorted(legal),
        "npc_recommendation_kind": (req.get("npc") or {}).get("kind"),
    }


def legal_mask(snap: dict[str, Any]):
    import numpy as np

    mask = np.zeros(N_ACTIONS, dtype=np.int8)
    mask[snap["legal"]] = 1
    return mask


def order_to_action(battle, order) -> int | None:
    """A Showdown order chosen by some agent -> our action index (None if unmappable)."""
    from poke_env.battle import Move, Pokemon

    o = getattr(order, "order", None)
    req = battle.last_request or {}
    if isinstance(o, Move):
        req_moves = (req.get("active") or [{}])[0].get("moves", [])
        for slot, rm in enumerate(req_moves[:N_MOVES]):
            mid = rm.get("id", "")
            if o.id == mid or (mid == "hiddenpower" and o.id.startswith(mid)):
                return slot
        return None
    if isinstance(o, Pokemon):
        for slot, member in enumerate(req.get("side", {}).get("pokemon", [])):
            if battle.team.get(member["ident"]) is o:
                return N_MOVES + slot
    return None


def action_to_order(battle, action: int):
    """Our action index -> a validated Showdown order (via the simulator's own helpers)."""
    from battle.actions import select_move, select_switch  # Poke-Battle-Sim

    if action < N_MOVES:
        return select_move(battle, action + 1)
    return select_switch(battle, action - N_MOVES + 1)
