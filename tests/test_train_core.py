"""Training the core on practice attempts. No MiniVLA, no simulator."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from apps.libero import train_core as tc  # noqa: E402
from apps.libero.core_control import CAMERA_WIDTH, CORE_REPO  # noqa: E402

TASK = "turn on the stove and put the moka pot on it"
needs_core = pytest.mark.skipif(
    not (CORE_REPO / "openvla" / "modeling_battle.py").exists(), reason="core repo not next door"
)


def _record(trial=10, choice=1, **kw):
    names = ["carry on", "start turn on the stove", "start put the moka pot on the stove"]
    ds = [{"t": t, "why": "stuck" if t else "start", "options": names, "choice": names[choice],
           "seen": [["arm", "", {"holding": 0.0}]], "previews": [{"tries": 0.0}] * 3}
          for t in (0, 100, 200)]  # fmt: skip
    r = {"trial": trial, "task": TASK, "success": True, "steps": 300, "step1_done_at": None,
         "step2_first_at": 50, "decisions": ds, "frames": ["a.png", "b.png", "c.png"]}  # fmt: skip
    return r | kw


def test_a_decision_is_credited_only_with_a_step_finished_before_the_next_one():
    assert [e.finished for e in tc.examples(_record())] == [True, False, True]
    e = tc.examples(_record(success=False, step2_first_at=100))
    assert [x.finished for x in e] == [True, False, False]
    assert [x.first for x in e] == [True, False, False] and e[0].pick == 1


def test_the_test_layouts_are_refused():
    with pytest.raises(SystemExit, match="test layout"):
        tc.examples(_record(trial=4))


def test_ranking_and_simple_guess():
    assert tc.ranking([0.9, 0.1], [True, False]) == 1 and tc.ranking([1, 1], [True, False]) == 0.5
    data = tc.examples(_record())
    assert tc.simple_guess(data, data, by_choice=False) == pytest.approx([2 / 3] * 3)


@needs_core
def test_it_learns_a_simple_rule_and_the_saved_weights_answer_the_same(tmp_path):
    good = tc.examples(_record(choice=1, step2_first_at=150, step1_done_at=20))
    bad = tc.examples(_record(choice=2, success=False, step2_first_at=None))
    data = (good[:2] + bad[:2]) * 4  # the third decision looks the same but finished nothing
    feats = {e.frame: torch.zeros(16, CAMERA_WIDTH) for e in data}
    policy = tc.fit(data, feats, epochs=15)
    p = tc.predict(policy, data, feats)
    assert tc.ranking(p, [e.finished for e in data]) == 1
    parts = {"knowledge": True, "camera": True, "decoder": False}
    tc.save(policy, tmp_path / "w.pt", {"parts": parts})
    again = tc.predict(tc.load_policy(tmp_path / "w.pt"), data, feats)
    assert np.allclose(p, again)


@needs_core
def test_a_core_trained_without_the_camera_can_be_used_in_a_test(tmp_path):
    from apps.libero.core_control import CoreContext, CoreDecider

    parts = {"knowledge": True, "camera": False, "decoder": False}
    tc.save(tc.build(**parts), tmp_path / "w.pt", {"parts": parts})
    decide = CoreDecider(None, "cpu", None, weights=tmp_path / "w.pt")  # no MiniVLA needed
    obs = {"robot0_eef_pos": np.zeros(3), "robot0_eef_quat": np.array([1.0, 0, 0, 0]),
           "robot0_gripper_qpos": np.array([0.04, -0.04]),
           "agentview_image": np.zeros((8, 8, 3), np.uint8)}  # fmt: skip
    ctx = CoreContext(TASK, obs, decide, 520)
    ctx.recovery(obs)
    assert decide.trained and len(ctx.decisions[0]["scores"]) == 3
