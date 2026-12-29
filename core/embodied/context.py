"""Episode memory shared by every domain (docs/model_framework.md, section 3.2).

Same layers as TrainerAI's battle memory, without anything Pokemon-specific: the last few events in
detail, a bounded set of facts ranked by importance, an ordered history that merges its oldest
groups, and progress totals. A domain only has to emit ``Event``s. Size stays bounded however long
the episode runs. TrainerAI's own code is not used here; only its layout is.
"""

from __future__ import annotations

from collections import Counter, deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

RECENT, FACTS, GROUPS = 8, 32, 48  # TrainerAI's budgets


@dataclass(frozen=True)
class Event:
    step: int
    kind: str  # e.g. "grasped", "released", "stuck", "fainted"
    subject: str = ""  # what it was about, e.g. the sub-task or the opponent's Pokemon
    salience: float = 1.0


@dataclass
class Fact:
    kind: str
    subject: str
    count: int = 0
    last_step: int = 0
    salience: float = 0.0


@dataclass
class EpisodeMemory:
    recent: deque = field(default_factory=lambda: deque(maxlen=RECENT))
    facts: dict = field(default_factory=dict)
    history: list = field(default_factory=list)  # [(first step, last step, Counter of kinds)]
    totals: Counter = field(default_factory=Counter)  # progress: never trimmed

    def add(self, e: Event) -> None:
        self.recent.append(e)
        self.totals[e.kind] += 1
        f = self.facts.setdefault((e.kind, e.subject), Fact(e.kind, e.subject))
        f.count, f.last_step = f.count + 1, e.step
        f.salience = max(f.salience, e.salience)
        if len(self.facts) > FACTS:
            worst = min(self.facts.values(), key=lambda f: (f.salience, f.last_step))
            del self.facts[(worst.kind, worst.subject)]
        self.history.append((e.step, e.step, Counter([e.kind])))
        if len(self.history) > GROUPS:  # merge the two oldest groups
            (a, _, x), (_, b, y) = self.history[:2]
            self.history[:2] = [(a, b, x + y)]

    def count(self, kind: str, subject: str = "") -> int:
        f = self.facts.get((kind, subject))
        return f.count if f else 0

    def ranked(self, subject: str | None = None) -> list[Fact]:
        """Facts about `subject` first, then by importance and recency."""
        return sorted(
            self.facts.values(), key=lambda f: (f.subject != subject, -f.salience, -f.last_step)
        )

    def text(self, subject: str | None = None, limit: int = 6) -> str:
        """The memory in words, for a model's prompt."""
        facts = [f"{f.kind} {f.subject} x{f.count}".strip() for f in self.ranked(subject)[:limit]]
        last = [f"{e.kind} {e.subject}".strip() for e in list(self.recent)[-3:]]
        return f"Memory: {'; '.join(facts) or 'none'}. Last: {'; '.join(last) or 'none'}."


# ------------------------------------------------------------------ attempts, for any domain

PROGRESS, NO_EFFECT, CERTAIN_FAIL, UNCLEAR = "progress", "no_effect", "cannot_work", "unclear"
MAX_FAILS = 2  # tries without effect in the same situation before trying something else


class Adapter(Protocol):
    """All a new domain has to supply. A state can be any object the domain likes."""

    def situation(self, state: Any) -> str:
        """What the result of an option depends on, e.g. which two Pokemon are facing."""

    def outcome(self, before: Any, option: str, after: Any) -> str:
        """PROGRESS, NO_EFFECT, CERTAIN_FAIL or UNCLEAR (e.g. the option was never carried out)."""


class StatusAdapter:
    """Default for a domain without its own adapter: did any listed value change? States are
    mappings such as ``Observation.status``; ``ignore`` names values that change by themselves."""

    def __init__(self, ignore: Sequence[str] = ("step", "turn", "time")) -> None:
        self.ignore = frozenset(ignore)

    def _seen(self, state: Mapping[str, Any]) -> dict[str, str]:
        return {k: repr(v) for k, v in state.items() if k not in self.ignore}

    def situation(self, state: Mapping[str, Any]) -> str:
        return str(sorted(self._seen(state).items()))

    def outcome(self, before: Mapping[str, Any], option: str, after: Mapping[str, Any]) -> str:
        return NO_EFFECT if self._seen(before) == self._seen(after) else PROGRESS


_ADAPTERS: dict[str, Callable[[], Adapter]] = {}


def register_adapter(domain: str, factory: Callable[[], Adapter]) -> None:
    _ADAPTERS[domain] = factory


class EpisodeContext:
    """Remembers what was tried, where, and whether it worked, for any list of named options.

        ctx = EpisodeContext("my_game")
        options = ctx.options(state, names)   # leaves out what keeps failing here
        ctx.chose(state, name)                # then act; the next call sees what came of it
    """

    def __init__(self, domain: str = "", adapter: Adapter | None = None) -> None:
        self.adapter = adapter or _ADAPTERS.get(domain, StatusAdapter)()
        self.memory = EpisodeMemory()
        self.t = self.removed = 0
        self.fails: Counter = Counter()  # (option, situation) -> tries since it last worked
        self._pending: tuple[Any, str] | None = None

    def observe(self, state: Any) -> None:
        """Judge the last choice from the state it led to."""
        if self._pending is None:
            return
        (before, option), self._pending = self._pending, None
        self.t += 1
        result = self.adapter.outcome(before, option, state)
        key = option, self.adapter.situation(before)
        self.memory.add(Event(self.t, result, f"{option} [{key[1]}]",
                              {CERTAIN_FAIL: 3, NO_EFFECT: 2}.get(result, 1)))  # fmt: skip
        if result == PROGRESS:
            self.fails.pop(key, None)
        elif result == CERTAIN_FAIL:
            self.fails[key] = MAX_FAILS
        elif result == NO_EFFECT:
            self.fails[key] += 1

    def options(self, state: Any, names: Sequence[str]) -> list[str]:
        """The options worth trying now. Never empty: if everything failed, all come back."""
        self.observe(state)
        here = self.adapter.situation(state)
        keep = [n for n in names if self.fails[n, here] < MAX_FAILS]
        if not keep:
            return list(names)
        self.removed += len(names) - len(keep)
        return keep

    def chose(self, state: Any, option: str) -> None:
        self._pending = state, option
