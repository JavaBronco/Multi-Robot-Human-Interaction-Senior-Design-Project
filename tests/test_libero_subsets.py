"""LIBERO subsets and action post-processing. No simulator, no model."""

import numpy as np

from apps.libero.eval_libero import env_gripper
from apps.libero.subsets import COMPOSE, MAX_STEPS, STEPS, SUBSETS, StepTracker


def test_compose_tasks_are_six_libero10_tasks():
    suite, ids = SUBSETS["compose"]
    assert suite == "libero_10" and ids == [0, 2, 3, 4, 6, 7]
    assert set(COMPOSE) == set(ids)


def test_compose_and_rest_cover_libero10_once():
    suite, ids = SUBSETS["rest"]
    assert suite == "libero_10"
    assert sorted(ids + SUBSETS["compose"][1]) == list(range(10))


def test_steps_are_the_twelve_distinct_libero90_parts():
    suite, ids = SUBSETS["steps"]
    assert suite == "libero_90" and ids == STEPS
    assert len(STEPS) == 12 == 2 * len(COMPOSE)
    assert all(0 <= i < 90 for i in STEPS)


def test_step_limits_match_stanford():
    assert MAX_STEPS["libero_10"] == 520 and MAX_STEPS["libero_90"] == 400


def test_gripper_open_close_mapping():
    # model: 1 = open, 0 = close  ->  env: -1 = open, +1 = close
    assert env_gripper(np.array([0.1, 0, 0, 0, 0, 0, 0.99]))[-1] == -1
    assert env_gripper(np.array([0.1, 0, 0, 0, 0, 0, 0.01]))[-1] == 1
    np.testing.assert_allclose(env_gripper(np.arange(7) / 10)[:6], np.arange(6) / 10)


def test_step_tracker_switches_only_after_the_goal_holds():
    t = StepTracker(hold=3)
    for i, ok in enumerate([True, True, False, True, True], start=1):
        t.update(i, ok, False)
    assert t.current == 0 and t.step1_done_at is None  # brief contact does not count
    t.update(6, True, False)
    assert t.current == 1 and t.step1_done_at == 6
    t.update(7, False, True)  # step 1 undone later: still on step 2, first time kept
    assert t.current == 1 and t.step1_done_at == 6 and t.step2_ever


def test_a_solved_task_always_has_a_time_for_step_1():
    t = StepTracker(hold=3)
    t.update(5, True, True)  # solved the moment step 1 is finished
    t.finish(5)
    assert t.step1_done_at == 5
    t.finish(9)
    assert t.step1_done_at == 5


def test_median_move_beats_a_lone_peak_at_zero():
    import torch

    from apps.libero.eval_libero import MedianMove

    # five movement bins at ids 10..14; bin 12 is the single likeliest, most mass is on 13 and 14
    scores = torch.full((1, 20), -20.0)
    scores[0, 10:15] = torch.tensor([0.01, 0.01, 0.38, 0.30, 0.30]).log()
    scores[0, 3] = 5.0  # a non-movement token must never be chosen
    pick = MedianMove(10, 5)
    chosen = [int(pick(None, scores).argmax(-1)) for _ in range(8)]
    assert chosen[:6] == [13] * 6  # the six arm values: median
    assert chosen[6] == 12  # gripper: likeliest
    assert chosen[7] == 13  # the next action starts over
