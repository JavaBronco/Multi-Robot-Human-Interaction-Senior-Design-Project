"""Shared episode memory and the LIBERO self-built context. No simulator, no model."""

import numpy as np
import pytest

from apps.libero.movement import remember
from apps.libero.self_context import STUCK_STEPS, SelfContext, rotation_error, split_instruction
from core.embodied.context import FACTS, GROUPS, RECENT, EpisodeContext, EpisodeMemory, Event


def test_memory_stays_bounded_and_keeps_important_facts_and_totals():
    m = EpisodeMemory()
    m.add(Event(0, "released", "bowl", salience=5))
    for t in range(1, 500):
        m.add(Event(t, "moved", f"site {t}"))
    assert len(m.recent) == RECENT and len(m.facts) == FACTS and len(m.history) == GROUPS
    assert m.count("released", "bowl") == 1 and m.totals["moved"] == 499
    assert m.history[0][0] == 0 and sum(sum(c.values()) for *_, c in m.history) == 500
    assert m.ranked("bowl")[0].subject == "bowl" and "released bowl x1" in m.text("bowl")


@pytest.mark.parametrize("text, parts", [
    ("put both the alphabet soup and the cream cheese box in the basket",
     ["pick up the alphabet soup and put it in the basket",
      "pick up the cream cheese box and put it in the basket"]),
    ("turn on the stove and put the moka pot on it",
     ["turn on the stove", "put the moka pot on the stove"]),
    ("put the black bowl in the bottom drawer of the cabinet and close it",
     ["put the black bowl in the bottom drawer of the cabinet",
      "close the bottom drawer of the cabinet"]),
    ("put the white mug on the left plate and put the yellow and white mug on the right plate",
     ["put the white mug on the left plate", "put the yellow and white mug on the right plate"]),
    ("put the white mug on the plate and put the chocolate pudding to the right of the plate",
     ["put the white mug on the plate", "put the chocolate pudding to the right of the plate"]),
    ("pick up the tomato sauce and put it in the basket",
     ["pick up the tomato sauce and put it in the basket"]),
    ("put both moka pots on the stove", ["put both moka pots on the stove"]),
])  # fmt: skip
def test_split_uses_libero90_wording(text, parts):
    assert split_instruction(text) == parts


def _obs(pos, width=0.08):
    return {"robot0_eef_pos": np.array(pos, float), "robot0_eef_quat": np.array([1.0, 0, 0, 0]),
            "robot0_gripper_qpos": np.array([width / 2, -width / 2])}  # fmt: skip


def _hold_still(c, pos, grip=-1.0, width=0.08, n=STUCK_STEPS):
    for _ in range(n):
        c.update(_obs(pos, width), np.array([0, 0, 0, 0, 0, 0, grip]), recovering=False)


def test_stuck_after_a_release_moves_to_step_two_and_goes_home():
    c = SelfContext("turn on the stove and put the moka pot on it", _obs([0, 0, 1]))
    _hold_still(c, [0.1, 0, 0.9], grip=1.0, width=0.03, n=20)  # grasp
    assert c.memory.totals["grasped"] == 1
    _hold_still(c, [0.3, 0, 0.9])  # release, then nothing moves
    assert c.instruction == "put the moka pot on the stove"
    a = c.recovery(_obs([0.3, 0, 0.9]))
    assert a[2] == 1 and a[0] == 0 and a[-1] == -1  # rises first, gripper open
    assert c.recovery(_obs([0, 0, 1])) is None and c.homing == 0  # arrived


def test_missed_grasp_repeats_the_same_step_and_holding_lets_go_first():
    text = "put the black bowl in the bottom drawer of the cabinet and close it"
    c = SelfContext(text, _obs([0, 0, 1]))
    _hold_still(c, [0.1, 0, 0.9], grip=1.0, width=0.001, n=20)  # closed on nothing
    assert c.memory.totals["missed"] == 1 and c.homing > 0 and c.part == 0
    c = SelfContext(text, _obs([0, 0, 1]))
    _hold_still(c, [0.1, 0, 0.9], grip=1.0, width=0.0049, n=20)  # a bowl rim is thin
    assert c.memory.totals["grasped"] == 1 and c.homing == 0
    c = SelfContext("close the bottom drawer of the cabinet", _obs([0, 0, 1]))
    _hold_still(c, [0.1, 0, 0.9], grip=1.0, width=0.001, n=20)  # pushing with a closed hand
    assert c.memory.totals["missed"] == 0 and c.homing == 0
    c = SelfContext("pick up the tomato sauce and put it in the basket", _obs([0, 0, 1]))
    _hold_still(c, [0.1, 0, 0.9], grip=1.0, width=0.05)
    assert c.opening > 0 and c.memory.totals["released"] == 1
    np.testing.assert_array_equal(c.recovery(_obs([0.1, 0, 0.9])), [0, 0, 0, 0, 0, 0, -1])


def test_retry_mode_never_changes_the_instruction_and_moving_is_not_stuck():
    text = "turn on the stove and put the moka pot on it"
    c = SelfContext(text, _obs([0, 0, 1]), mode="retry")
    for i in range(100):
        c.update(_obs([i * 0.002, 0, 1]), np.zeros(7) - 1, recovering=False)
    assert c.memory.totals["stuck"] == 0
    _hold_still(c, [0.5, 0, 1])
    assert c.instruction == text and c.homing > 0


def test_rotation_error():
    s, k = np.sin(0.2), np.cos(0.2)
    got = rotation_error(np.array([0, 0, s, k]), np.array([0, 0, 0, 1.0]))
    np.testing.assert_allclose(got, [0, 0, 0.4], atol=1e-9)


def test_drifting_after_a_release_also_moves_to_step_two():
    c = SelfContext("put both the alphabet soup and the cream cheese box in the basket",
                    _obs([0, 0, 1]))  # fmt: skip
    _hold_still(c, [0.1, 0, 0.9], grip=1.0, width=0.05, n=20)
    for i in range(70):  # slow drift: too fast for "stuck"
        if c.homing:
            break
        c.update(_obs([0.12 + i * 0.001, 0, 0.9]), np.zeros(7) - 1, recovering=False)
    assert c.memory.totals["idle"] == 1 and c.memory.totals["stuck"] == 0
    assert c.instruction == "pick up the cream cheese box and put it in the basket"


def test_attempt_memory_works_for_a_domain_it_has_never_seen():
    """A stand-in for the RPG: no adapter, only a status mapping. A locked door stays shut."""
    ctx, state = EpisodeContext("some_new_game"), {"room": "hall", "keys": 0, "turn": 0}
    names = ["open door", "search desk"]
    for turn in range(2):
        assert ctx.options(state | {"turn": turn}, names) == names
        ctx.chose(state | {"turn": turn}, "open door")
    assert ctx.options(state | {"turn": 2}, names) == ["search desk"]
    ctx.chose(state, "search desk")
    found = {"room": "hall", "keys": 1, "turn": 3}  # new situation: the door is worth trying again
    assert ctx.options(found, names) == names
    assert ctx.memory.totals == {"no_effect": 2, "progress": 1}


def _snap(foe_hp=1.0, pp=10, last=(), foe="gastly", **kw):
    mon = {"status": None, "boosts": {}, "hp_fraction": 1.0}
    return {
        "me": mon | {"species": "rattata"}, "foe": mon | {"species": foe, "hp_fraction": foe_hp},
        "force_switch": False, "foe_fainted": 0, "weather": [], "side_conditions": [],
        "foe_side_conditions": [], "last_turn": list(last),
        "moves": [{"name": "Tackle", "pp": pp}, {"name": "Growl", "pp": 10}],
    } | kw  # fmt: skip


def test_battle_adapter_drops_moves_that_do_nothing_against_this_foe():
    import apps.pokemon_battle.memory  # noqa: F401  (registers the adapter)

    names = ["use Tackle", "use Growl"]
    ctx = EpisodeContext("pokemon_battle")
    ctx.chose(_snap(), "use Tackle")
    immune = _snap(pp=9, last=["your Rattata used Tackle.", "It doesn't affect foe Gastly."])
    assert ctx.options(immune, names) == ["use Growl"]  # immune: once is enough
    assert ctx.options(_snap(foe="pidgey"), names) == names  # another foe: allowed again

    ctx = EpisodeContext("pokemon_battle")
    for pp in (10, 9):  # no visible effect: dropped after the second try
        assert ctx.options(_snap(pp=pp), names) == names
        ctx.chose(_snap(pp=pp), "use Tackle")
    assert ctx.options(_snap(pp=8), names) == ["use Growl"]

    ctx = EpisodeContext("pokemon_battle")
    for _ in range(3):  # PP did not drop: it never came out, so it is not a failed try
        ctx.chose(_snap(), "use Tackle")
        assert ctx.options(_snap(), names) == names
    ctx.chose(_snap(), "use Tackle")
    ctx.options(_snap(foe_hp=0.5, pp=9), names)
    assert ctx.memory.totals == {"unclear": 3, "progress": 1}


def test_varied_retries_start_somewhere_new_but_a_first_try_does_not():
    text = "put the white mug on the plate and put the chocolate pudding to the right of the plate"
    home = np.array([0, 0, 1.0])
    plain, varied = (SelfContext(text, _obs(home), mode=m) for m in ("memory", "varied"))
    targets = []
    for _ in range(4):
        for c in (plain, varied):
            c.homing = 0
            _hold_still(c, [0.1, 0, 0.9], grip=-1.0, n=1)
            _hold_still(c, [0.1, 0, 0.9], grip=1.0, width=0.001, n=20)  # misses at x = 0.1
            assert c.homing > 0
        np.testing.assert_array_equal(plain.target, home)
        targets.append(varied.target)
    np.testing.assert_allclose(targets[0], [-0.05, 0, 1], atol=1e-9)  # away from the miss
    assert len({tuple(np.round(t, 6)) for t in targets}) == 4
    c = SelfContext(text, _obs(home), mode="varied")
    _hold_still(c, [0.1, 0, 0.9], grip=1.0, width=0.03, n=20)
    _hold_still(c, [0.3, 0, 0.9])  # released: on to step two, from the usual start
    assert c.instruction.startswith("put the chocolate")
    np.testing.assert_array_equal(c.target, home)


GRASP = {"spot": [0.2, 0, 0.9], "approach": [0.2, 0, 1.0], "quat": [1.0, 0, 0, 0]}
PLACE = {"spot": [0, 0.3, 0.9], "approach": [0, 0.3, 1.0], "quat": [1.0, 0, 0, 0]}


def _goal_context(text="pick up the tomato sauce and put it in the basket"):
    moves = {text: [{"grasp": GRASP, "place": PLACE}]}
    return SelfContext(text, _obs([0, 0, 1]), mode="goal", movements=moves)


def test_goal_mode_goes_to_the_remembered_approach_after_a_miss():
    c = _goal_context()
    assert c.recovery(_obs([0, 0, 1])) is None  # the first try belongs to the model
    _hold_still(c, [0.1, 0, 0.9], grip=1.0, width=0.001, n=20)
    np.testing.assert_allclose(c.target, GRASP["approach"])
    assert c.recovery(_obs([0.1, 0, 0.9]))[-1] == -1  # hand open


def test_goal_mode_sees_an_arm_that_moves_without_getting_closer():
    def circle(c, center, n=80):
        for i in range(n):
            if c.homing:
                return
            xy = 0.03 * np.array([np.cos(i / 3), np.sin(i / 3)])
            c.update(_obs([center[0] + xy[0], center[1] + xy[1], 0.9]), np.zeros(7) - 1, False)

    c = _goal_context()
    circle(c, [0.0, 0.0])
    assert c.memory.totals["off_course"] == 1 and c.memory.totals["stuck"] == 0
    c = _goal_context()
    circle(c, GRASP["spot"])  # within reach of the spot: leave the model alone
    assert not c.homing


def test_goal_mode_carries_an_object_to_its_place_once_then_lets_go():
    c = _goal_context()
    _hold_still(c, [0.2, 0, 0.9], grip=1.0, width=0.05)
    np.testing.assert_allclose(c.target, PLACE["approach"])
    assert c.recovery(_obs([0.2, 0, 1.0]))[-1] == 1 and not c.opening  # keeps hold on the way
    c.homing = 0
    _hold_still(c, [0.1, 0.2, 1.0], grip=1.0, width=0.05)
    assert c.opening > 0 and c.memory.totals["released"] == 1


def test_movement_memory_uses_the_usual_demonstrations_only():
    from types import SimpleNamespace

    def demo(x, shut_at=(20, 40)):
        n = 60
        states, actions = np.zeros((n, 8)), np.zeros((n, 7))
        states[:, 0], states[:, 1], states[:, 3] = x, np.arange(n) / 100, np.pi
        actions[:, 6] = 1
        actions[slice(*shut_at), 6] = 0
        return SimpleNamespace(instruction="t", states=states, actions=actions)

    (step,) = remember([demo(0.1), demo(0.2), demo(0.3), demo(9.0, (20, 60))])["t"]
    assert step["grasp"]["spot"] == [0.2, 0.2, 0.0] and step["place"]["spot"] == [0.2, 0.4, 0.0]
    assert step["grasp"]["approach"] == [0.2, 0.05, 0.0] and step["grasp"]["demos"] == 3
    np.testing.assert_allclose(step["grasp"]["quat"], [1, 0, 0, 0], atol=1e-4)
