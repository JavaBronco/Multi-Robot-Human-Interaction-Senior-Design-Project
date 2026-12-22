"""Flexible input module: one model, three input modes.

The same model can be given

    text         the action log only (state text + numbered legal actions); no image
    image        the image + a minimal prompt: embodiment, task and the bare action names.
                 The state text and per-action previews are removed, so the state has to be
                 read from the image (rover camera, battle screen, LIBERO camera)
    text+image   the image + the full action log (the format every earlier run used)

``resolve_mode`` picks the mode from what an observation actually has ("auto"), or checks a
requested one. ``render`` turns an action log into the text the model reads in that mode.
"text" and "image" prompts start with an ``Input:`` line so the model knows what it was
given; "text+image" is left exactly as before, so earlier adapters and results reproduce.

``ModalityMix`` samples a mode per training example (modality dropout), so a single adapter
learns to answer from any of the three. Pure Python: no torch, no model.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

TEXT, IMAGE, BOTH = "text", "image", "text+image"
MODES = (TEXT, IMAGE, BOTH)
AUTO = "auto"

_OPTION = re.compile(r"^\s*(\d+)\.\s+(.*)$")
_PREVIEW = re.compile(r"\s*\([^()]*\)\s*$")  # trailing "(soil, energy 1.0, ...)"
_KEEP_IN_IMAGE_MODE = ("Embodiment:", "Task:")
_TAG = {TEXT: "Input: text", IMAGE: "Input: image"}


def resolve_mode(requested: str, has_image: bool, has_text: bool = True) -> str:
    """The mode to use. "auto" = everything the observation has."""
    if requested == AUTO:
        if has_image and has_text:
            return BOTH
        if has_image:
            return IMAGE
        if has_text:
            return TEXT
        raise ValueError("observation has neither an image nor text")
    if requested not in MODES:
        raise ValueError(f"input mode {requested!r}; expected one of {MODES + (AUTO,)}")
    if requested != TEXT and not has_image:
        raise ValueError(f"input mode {requested!r} needs an image, but there is none")
    if requested != IMAGE and not has_text:
        raise ValueError(f"input mode {requested!r} needs text, but there is none")
    return requested


def image_only_log(action_log: str) -> str:
    """Keep embodiment, task and bare action names; drop state lines and action previews."""
    lines: list[str] = []
    for line in action_log.strip().splitlines():
        m = _OPTION.match(line)
        if m:
            lines.append(f" {m.group(1)}. {_PREVIEW.sub('', m.group(2))}")
        elif line.startswith(_KEEP_IN_IMAGE_MODE) or line.startswith(("Legal actions", "Answer")):
            lines.append(line)
    return "\n".join(lines)


def render(action_log: str, mode: str) -> str:
    """The user-turn text the model reads in ``mode``."""
    if mode == BOTH:
        return action_log.strip()
    if mode == TEXT:
        return f"{_TAG[TEXT]}\n{action_log.strip()}"
    if mode == IMAGE:
        return f"{_TAG[IMAGE]}\n{image_only_log(action_log)}"
    raise ValueError(f"input mode {mode!r}; expected one of {MODES}")


@dataclass(frozen=True)
class ModalityMix:
    """Training mix of input modes, e.g. ``ModalityMix.parse("0.6,0.2,0.2")``."""

    weights: Mapping[str, float]

    @classmethod
    def parse(cls, spec: str | None) -> ModalityMix:
        """ "both,text,image" fractions; None or "" = always text+image (the old behaviour)."""
        if not spec:
            return cls({BOTH: 1.0})
        vals = [float(v) for v in spec.split(",")]
        if len(vals) != 3 or min(vals) < 0 or sum(vals) <= 0:
            raise ValueError(
                f"--modality-mix {spec!r}: give 3 non-negative fractions both,text,image"
            )
        return cls(dict(zip((BOTH, TEXT, IMAGE), vals, strict=True)))

    def sample(self, rng: np.random.Generator, has_image: bool) -> str:
        """A mode for one example; without an image only "text" is possible."""
        if not has_image:
            return TEXT
        modes = [m for m in MODES if self.weights.get(m, 0) > 0]
        p = np.array([self.weights[m] for m in modes], dtype=float)
        return modes[int(rng.choice(len(modes), p=p / p.sum()))]
