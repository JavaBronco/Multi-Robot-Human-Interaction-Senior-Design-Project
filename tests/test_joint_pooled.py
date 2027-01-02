"""Pooled battle + arm training: data order and checkpoint rule. No model, no downloads."""

from apps.joint.finetune_pooled import gain, picks


def test_every_example_is_used_once_per_epoch_and_a_resumed_run_repeats_nothing():
    first = [i for step in range(5) for i in picks("battle", step, 2, 10, seed=0)]
    assert sorted(first) == list(range(10))
    second = [i for step in range(5, 10) for i in picks("battle", step, 2, 10, seed=0)]
    assert sorted(second) == list(range(10)) and second != first
    assert picks("battle", 3, 2, 10, seed=0) == first[6:8]  # depends on the step only
    assert first != [i for step in range(5) for i in picks("arm", step, 2, 10, seed=0)]


def test_a_checkpoint_counts_only_if_neither_task_got_worse():
    before = {"arm/error": 2.0, "battle/agreement": 0.4}
    assert gain({"arm/error": 1.0, "battle/agreement": 0.5}, before) == 0.75
    assert gain({"arm/error": 0.1, "battle/agreement": 0.39}, before) is None
    assert gain({"arm/error": 2.1, "battle/agreement": 0.9}, before) is None
