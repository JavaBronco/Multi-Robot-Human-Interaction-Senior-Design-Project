"""Joint-model pipeline: shared records, battle action log + screen, joint policies, joint eval.

Everything here runs offline (no Showdown server, no model weights)."""

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("poke_env")
pytest.importorskip("mujoco")

from apps.joint.eval_joint import offline_agreement  # noqa: E402
from apps.joint.policies import (  # noqa: E402
    JointRandom,
    JointRules,
    answer_to_decision,
    battle_rule_choice,
)
from apps.pokemon_battle import ACTION_NAMES, EMBODIMENT, N_ACTIONS  # noqa: E402
from apps.pokemon_battle.action_log import battle_observation  # noqa: E402
from apps.pokemon_battle.render import BattleRenderer  # noqa: E402
from apps.pokemon_battle.snapshot import legal_mask, move_info, type_multiplier  # noqa: E402
from apps.robot_sim3d.export_records import export  # noqa: E402
from core.embodied.records import (  # noqa: E402
    RecordWriter,
    load_image,
    make_record,
    read_records,
    record_observation,
    summarize_counts,
)

FIXTURE = Path(__file__).parent / "fixtures" / "battle_snapshot.json"


@pytest.fixture
def snap():
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


# ------------------------------------------------------------------ battle text + screen


def test_gen3_data():
    tb = move_info("thunderbolt")
    assert (tb["type"], tb["power"], tb["category"]) == ("Electric", 95, "Special")
    assert move_info("hiddenpowerfire60")["type"] == "Fire"
    assert type_multiplier("Electric", ["Water", "Ground"]) == 0
    assert type_multiplier("Grass", ["Water", "Ground"]) == 4


def test_battle_action_log_lists_only_legal_actions(snap):
    obs = battle_observation(snap)
    assert obs.embodiment == EMBODIMENT
    assert [c.action for c in obs.actions] == snap["legal"] == [0, 1, 3, 5]
    log = obs.action_log
    assert " 1. use Surf (Water, power 95, x2 super effective, STAB, PP 14/24)" in log
    assert " 4. switch to Sceptile (HP 100%, foe's types hit it x1)" in log
    assert "Ice Beam" not in log.split("Legal actions:")[1]  # out of PP
    assert "Last turn: your Swampert used Surf." in log
    assert list(legal_mask(snap)) == [1, 1, 0, 1, 0, 1, 0, 0, 0, 0]
    assert len(ACTION_NAMES) == N_ACTIONS == 10


def test_forced_switch_lists_switches_only(snap):
    for m in snap["moves"]:
        m["legal"] = False
    snap.update(force_switch=True, legal=[5])
    obs = battle_observation(snap)
    assert [c.name for c in obs.actions] == ["switch to Sceptile"]
    assert "choose a replacement" in obs.action_log


@pytest.mark.parametrize("size", [224, 448])
def test_battle_screen(snap, size):
    img = BattleRenderer(size).render(snap)
    assert img.shape == (size, size, 3) and img.dtype == np.uint8
    snap["force_switch"] = True
    other = BattleRenderer(size).render(snap)
    assert (img != other).any()  # party menu replaces the move menu


# ------------------------------------------------------------------ joint policies


def test_answer_mapping(snap):
    obs = battle_observation(snap)
    assert answer_to_decision("2", obs).action == 1
    assert answer_to_decision("I'd use Surf", obs).action == 0
    assert answer_to_decision("switch to Sceptile", obs).action == 5
    d = answer_to_decision("run away", obs)
    assert d.clamped and d.action == 0


def test_battle_rules(snap):
    obs = battle_observation(snap)
    # Surf 95 x2 x1.5 = 285 < Earthquake 100 x2 x1.5 = 300
    assert battle_rule_choice(obs.action_log) == 2
    log = (
        "Legal actions:\n 1. use Thunderbolt (Electric, power 95, no effect (x0), STAB)\n"
        " 2. use Tackle (Normal, power 35, x1)\n"
        " 3. switch to Geodude (HP 50%, foe's types hit it x2)"
    )
    assert battle_rule_choice(log) == 2  # an immune move is worth nothing
    only_switch = "Legal actions:\n 1. switch to A (HP 90%, foe's types hit it x2)\n" \
        " 2. switch to B (HP 40%, foe's types hit it x0.5)"  # fmt: skip
    assert battle_rule_choice(only_switch) == 2
    assert JointRules().act(obs, legal_mask(snap)).action == 1


# ------------------------------------------------------------------ records + joint eval


def test_records_roundtrip(tmp_path, snap):
    img = BattleRenderer().render(snap)
    obs = battle_observation(snap, img)
    rec = make_record(
        obs, 1, episode_id="b1", step=0, split="test", expert="npc_ai", n_actions=N_ACTIONS
    )
    assert rec.answer == 2
    with pytest.raises(ValueError):
        make_record(obs, 2, episode_id="b1", step=1, split="test", expert="x", n_actions=10)
    with RecordWriter(tmp_path) as w:
        w.write(rec, img)
    (back,) = list(read_records(tmp_path))
    assert back.action_log == obs.action_log and back.image is not None
    assert (load_image(tmp_path, back) == img).all()
    o2 = record_observation(back)
    assert [c.action for c in o2.actions] == [0, 1, 3, 5]
    assert list(back.legal_mask()) == list(legal_mask(snap))


def test_joint_dataset_and_offline_eval(tmp_path, snap):
    stats = export(str(tmp_path), "test", episodes=3)
    assert stats["records"] > 0
    obs = battle_observation(snap)
    with RecordWriter(tmp_path) as w:
        w.write(make_record(obs, 1, episode_id="b1", step=0, split="test", expert="npc_ai",
                            n_actions=N_ACTIONS))  # fmt: skip
    counts = summarize_counts(read_records(tmp_path))
    assert set(counts) == {"robot_sim3d_team", "pokemon_battle"}
    rules = offline_agreement(JointRules(), tmp_path)
    rand = offline_agreement(JointRandom(), tmp_path)
    assert set(rules) == {"robot_sim3d_team", "pokemon_battle"}
    assert rules["pokemon_battle"]["agreement"] == 1.0  # rules also pick Earthquake
    assert rules["robot_sim3d_team"]["agreement"] > rand["robot_sim3d_team"]["agreement"]
