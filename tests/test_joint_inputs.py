"""Flexible input module: modes, prompts and the training mix. No model, no torch."""

import numpy as np
import pytest

from apps.joint.inputs import (
    AUTO,
    BOTH,
    IMAGE,
    TEXT,
    ModalityMix,
    image_only_log,
    render,
    resolve_mode,
)

LOG = """Embodiment: robot_sim3d_team
Task: Team survey of 6 sites: visit (11, 6) then (11, 3).
Status: energy 60/60, health 5/5, goal 4 west (distance 4), step 0
Team: robot_1 6 north 9 west (moving)
Recent: none
Legal actions:
 1. walk north (bedrock, energy 1.0, goal distance 5)
 2. jump north (soil, height +0.05 m, energy 3.2, goal distance 6)
 3. wait (energy 0.0, goal distance 4)
Answer with the number of one legal action."""


def test_auto_uses_everything_available():
    assert resolve_mode(AUTO, has_image=True) == BOTH
    assert resolve_mode(AUTO, has_image=False) == TEXT
    assert resolve_mode(AUTO, has_image=True, has_text=False) == IMAGE
    with pytest.raises(ValueError):
        resolve_mode(AUTO, has_image=False, has_text=False)


def test_requested_mode_must_be_possible():
    assert resolve_mode(TEXT, has_image=True) == TEXT
    for mode in (IMAGE, BOTH):
        with pytest.raises(ValueError):
            resolve_mode(mode, has_image=False)
    with pytest.raises(ValueError):
        resolve_mode("video", has_image=True)


def test_text_image_prompt_is_unchanged():
    assert render(LOG, BOTH) == LOG  # earlier adapters and results reproduce


def test_text_prompt_is_tagged_full_log():
    assert render(LOG, TEXT) == "Input: text\n" + LOG


def test_image_prompt_drops_state_and_previews():
    out = render(LOG, IMAGE)
    assert out.startswith("Input: image\nEmbodiment: robot_sim3d_team\nTask: Team survey")
    for gone in ("Status:", "Team:", "Recent:", "energy", "goal distance", "bedrock"):
        assert gone not in out
    assert " 1. walk north\n 2. jump north\n 3. wait" in out
    assert out.endswith("Answer with the number of one legal action.")


def test_image_only_log_keeps_option_count():
    assert sum(line.startswith(" ") for line in image_only_log(LOG).splitlines()) == 3


def test_mix_default_is_always_both():
    rng = np.random.default_rng(0)
    assert {ModalityMix.parse(None).sample(rng, True) for _ in range(20)} == {BOTH}


def test_mix_samples_all_modes_and_respects_missing_image():
    mix = ModalityMix.parse("0.5,0.25,0.25")
    rng = np.random.default_rng(0)
    seen = [mix.sample(rng, True) for _ in range(400)]
    assert set(seen) == {BOTH, TEXT, IMAGE}
    assert 0.4 < seen.count(BOTH) / 400 < 0.6
    assert mix.sample(rng, has_image=False) == TEXT


@pytest.mark.parametrize("bad", ["1,1", "-1,1,1", "0,0,0", "a,b,c"])
def test_mix_rejects_bad_specs(bad):
    with pytest.raises(ValueError):
        ModalityMix.parse(bad)
