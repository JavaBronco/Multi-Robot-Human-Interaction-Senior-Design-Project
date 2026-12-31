"""One training/testing record format for every task the joint model handles.

A ``DecisionRecord`` is one moment where an agent was prompted to decide: a rover choosing its
next move, or a Pokémon trainer choosing this turn's action. Both are stored the same way:

    embodiment   "robot_sim3d_team" | "pokemon_battle" | ...
    action_log   the text prompt (``core.embodied.action_log``): situation + numbered legal actions
    image        optional PNG: the rover's camera, or a rendered battle screen
    answer       the expert's choice as the number in the action log (1-based)
    action       the same choice as the env's action index
    expert       who chose it ("astar", "npc_ai", ...)
    split        train / val / test (decided by scenario seed or by trainer, never by step)

A joint model is trained on, and tested against, a mix of these. Nothing here imports an app.

Layout on disk::

    <dir>/records.jsonl          one JSON object per line
    <dir>/images/<id>.png        when the record has an image
"""

import json
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from core.embodied.types import Observation

SPLITS = ("train", "val", "test")


@dataclass
class DecisionRecord:
    embodiment: str
    episode_id: str
    step: int
    split: str
    action_log: str
    candidates: list[dict[str, Any]]  # [{"action": int, "name": str}, ...] in log order
    answer: int
    action: int
    expert: str
    n_actions: int
    image: str | None = None  # path relative to the dataset directory
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def record_id(self) -> str:
        return f"{self.embodiment}-{self.episode_id}-{self.step}"

    def legal_mask(self) -> np.ndarray:
        mask = np.zeros(self.n_actions, dtype=np.int8)
        mask[[c["action"] for c in self.candidates]] = 1
        return mask


def make_record(
    obs: Observation,
    action: int,
    *,
    episode_id: str,
    step: int,
    split: str,
    expert: str,
    n_actions: int,
    meta: dict[str, Any] | None = None,
) -> DecisionRecord:
    """Record from the observation the agent was prompted with and the expert's action."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    cands = [{"action": int(c.action), "name": c.name} for c in obs.actions]
    actions = [c["action"] for c in cands]
    if action not in actions:
        raise ValueError(f"expert action {action} is not among the legal candidates {actions}")
    return DecisionRecord(
        embodiment=obs.embodiment,
        episode_id=episode_id,
        step=step,
        split=split,
        action_log=obs.action_log,
        candidates=cands,
        answer=actions.index(action) + 1,
        action=int(action),
        expert=expert,
        n_actions=n_actions,
        meta=dict(meta or {}),
    )


class RecordWriter:
    """Appends records (and their images) to a dataset directory."""

    def __init__(self, directory: str | Path) -> None:
        self.dir = Path(directory)
        (self.dir / "images").mkdir(parents=True, exist_ok=True)
        self._f = open(self.dir / "records.jsonl", "a", encoding="utf-8")  # noqa: SIM115 - closed in close()
        self.count = 0

    def write(self, rec: DecisionRecord, image: np.ndarray | None = None) -> None:
        if image is not None:
            from PIL import Image

            rel = f"images/{rec.record_id}.png"
            Image.fromarray(image).save(self.dir / rel)
            rec.image = rel
        self._f.write(json.dumps(asdict(rec), default=_jsonable) + "\n")
        self.count += 1

    def close(self) -> None:
        self._f.close()

    def __enter__(self) -> "RecordWriter":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


def read_records(
    directory: str | Path, split: str | None = None, embodiment: str | None = None
) -> Iterator[DecisionRecord]:
    path = Path(directory) / "records.jsonl"
    with open(path, encoding="utf-8") as f:
        for line in f:
            rec = DecisionRecord(**json.loads(line))
            if split and rec.split != split:
                continue
            if embodiment and rec.embodiment != embodiment:
                continue
            yield rec


def load_image(directory: str | Path, rec: DecisionRecord) -> np.ndarray | None:
    if rec.image is None:
        return None
    from PIL import Image

    return np.asarray(Image.open(Path(directory) / rec.image).convert("RGB"))


def record_observation(rec: DecisionRecord, image: np.ndarray | None = None) -> Observation:
    """Rebuild what the agent saw (text, image, legal actions) so a policy can be scored on it."""
    from core.embodied.action_log import ActionCandidate

    return Observation(
        image=image,
        instruction=_task_line(rec.action_log),
        status={},
        embodiment=rec.embodiment,
        actions=tuple(ActionCandidate(c["action"], c["name"]) for c in rec.candidates),
        action_log=rec.action_log,
    )


def summarize_counts(records: Iterable[DecisionRecord]) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for r in records:
        out.setdefault(r.embodiment, dict.fromkeys(SPLITS, 0))[r.split] += 1
    return out


def _task_line(log: str) -> str:
    for line in log.splitlines():
        if line.startswith("Task: "):
            return line[len("Task: ") :]
    return ""


def _jsonable(v: Any) -> Any:
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return float(v)
    if isinstance(v, tuple | set):
        return list(v)
    raise TypeError(f"not JSON-serializable: {type(v)}")
