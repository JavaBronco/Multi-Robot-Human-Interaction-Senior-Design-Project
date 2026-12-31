"""Dataset knowledge: facts about a dataset, given to the model next to what it observes.

The flexible version of TrainerAI's "Rules Knowledge". There, each group of rules is a list of
numbers added to the token of the Pokemon or move it describes. Here a group says which *kind* of
token it describes, so any dataset can bring its own groups (docs/model_framework.md, section 3.6):

    register_knowledge("my_data", lambda: DatasetKnowledge([Group("traits", "object", FIELDS, f)]))

``f(subject)`` returns the known fields, or None if the dataset says nothing about that subject.
Unknown is encoded separately from "known to be zero". Plain Python; the layers that turn the
numbers into model inputs are in core.embodied.tokens.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Group:
    name: str
    kind: str  # the kind of token this describes, e.g. "object", "step", "pokemon"
    fields: tuple[str, ...]
    lookup: Callable[[str], Mapping[str, float] | None]

    def vector(self, subject: str) -> list[float]:
        """The fields in order, then 1 if the dataset knows this subject, else all zeros."""
        facts = self.lookup(subject)
        if facts is None:
            return [0.0] * (len(self.fields) + 1)
        if extra := set(facts) - set(self.fields):
            raise ValueError(f"{self.name}: undeclared fields {sorted(extra)}")
        return [float(facts.get(f, 0.0)) for f in self.fields] + [1.0]


class DatasetKnowledge:
    def __init__(self, groups: Sequence[Group] = ()) -> None:
        names = [g.name for g in groups]
        if len(set(names)) != len(names):
            raise ValueError("knowledge groups need different names")
        self.groups = tuple(groups)

    def about(self, kind: str) -> list[Group]:
        return [g for g in self.groups if g.kind == kind]

    def text(self, kind: str, subject: str) -> str:
        """The same facts in words, for a model that reads them in its prompt."""
        words = []
        for g in self.about(kind):
            facts = g.lookup(subject) or {}
            words += [f.replace("_", " ") for f in g.fields if facts.get(f)]
        return f"{subject}: {', '.join(words)}" if words else f"{subject}: unknown"


_KNOWLEDGE: dict[str, Callable[[], DatasetKnowledge]] = {}


def register_knowledge(dataset: str, factory: Callable[[], DatasetKnowledge]) -> None:
    _KNOWLEDGE[dataset] = factory


def knowledge_for(dataset: str) -> DatasetKnowledge:
    """A dataset without knowledge of its own gets an empty set, which changes nothing."""
    return _KNOWLEDGE.get(dataset, DatasetKnowledge)()
