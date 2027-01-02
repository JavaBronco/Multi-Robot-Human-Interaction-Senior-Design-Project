"""The core decides, MiniVLA moves: the loop between them. No model, no simulator."""

import numpy as np
import pytest

from apps.libero.core_control import Collector, CoreContext, follow_rules, save_frames
from apps.libero.self_context import SelfContext

TASK = "turn on the stove and put the moka pot on it"


def _obs(pos=(0, 0, 1.0), width=0.08):
    return {"robot0_eef_pos": np.array(pos, float), "robot0_eef_quat": np.array([1.0, 0, 0, 0]),
            "robot0_gripper_qpos": np.array([width / 2, -width / 2]),
            "agentview_image": np.full((8, 8, 3), 7, np.uint8)}  # fmt: skip


def _episode(ctx, seed: int, steps: int = 500):
    """A made-up arm that wanders, stops, closes on things or on nothing, and obeys recoveries."""
    rng, pos, width = np.random.default_rng(seed), np.array([0.1, 0.0, 0.9]), 0.08
    still = grip = 0
    out = []
    for t in range(steps):
        if t % 40 == 0:
            still, grip = rng.random() < 0.5, rng.choice([-1.0, 1.0])
            closed = rng.choice([0.001, 0.03])
        a = ctx.recovery(_obs(pos, width))
        own = a is not None
        if not own:
            a = np.array([*(np.zeros(3) if still else rng.uniform(-1, 1, 3)), 0, 0, 0, grip])
        elif not still:
            rng.uniform(-1, 1, 3)  # keep both runs on the same random numbers
        pos = pos + 0.05 * a[:3] * 0.5
        width = closed if a[-1] > 0 else 0.08
        out.append((ctx.instruction, *a.round(6)))  # what MiniVLA is told, and what the arm does
        ctx.update(_obs(pos, width), a, own)
    return out


@pytest.mark.parametrize("task", [TASK, "put both moka pots on the stove"])
def test_with_the_rules_deciding_it_behaves_exactly_like_the_memory_mode(task):
    events = 0
    for seed in range(20):
        old = SelfContext(task, _obs())
        new = CoreContext(task, _obs(), follow_rules, 520)
        assert _episode(old, seed) == _episode(new, seed)
        assert old.memory.totals == new.memory.totals
        events += sum(old.memory.totals.values())
        assert new.decisions[0]["why"] == "start" and len(new.decisions) > 1
    assert events > 100


def test_the_choice_is_what_happens():
    def pick(name):
        return lambda ctx, obs, seen, can: ([o.subject for o in can].index(name), None)

    c = CoreContext(TASK, _obs(), pick("start put the moka pot on the stove"), 520)
    a = c.recovery(_obs([0.2, 0, 0.8]))
    assert c.instruction == "put the moka pot on the stove" and a[2] == 1  # goes home, rising first

    c = CoreContext(TASK, _obs(), pick("carry on"), 520)
    assert c.recovery(_obs()) is None and c.why is None
    c.holding, c.why = True, "stuck"
    c.decide = pick("let go")
    assert c.recovery(_obs())[-1] == -1 and not c.holding and not c.homing
    assert [d["choice"] for d in c.decisions] == ["carry on", "let go"]


def test_collecting_records_every_choice_with_its_picture_and_its_chance(tmp_path):
    by, chosen = set(), set()
    for seed in range(20):
        c = CoreContext(TASK, _obs(), Collector(seed), 520)
        _episode(c, seed)
        assert len(c.frames) == len(c.decisions)
        for d in c.decisions:
            s, n = d["scores"], len(d["options"])
            by.add(s["by"]), chosen.add(d["choice"])
            odds = 1 / n
            if "let go" in d["options"]:
                odds = 0.5 if d["choice"] == "let go" else 0.5 / (n - 1)
            same = d["options"].index(d["choice"]) == s["rule"]
            assert s["chance"] == pytest.approx(0.5 * odds + 0.5 * same)
    assert by == {"rules", "random"} and len(chosen) == 4  # carry on, let go, start either step
    names = save_frames(c.frames, tmp_path / "frames", "libero_10_2_10")
    from PIL import Image

    assert (np.array(Image.open(tmp_path / "frames" / names[0])) == 7).all()
