"""``TeamHCIController``: one human directing a team of agents.

The single-agent ``HCIController`` drives one ``AgentRole``. This drives a ``TeamRole``:

* ``Instruction(text)``          -> a *team command*: ``role.parse_command`` + ``role.assign``
                                    (e.g. "survey 2 3, 9 9", "spread out", "rover 1 go to 3 4").
* ``Question(text)``             -> Q&A about the whole team, or one agent when ``agent`` is given.
* ``Intervention``               -> pause / resume / step the whole team; OVERRIDE and SET_GOAL
                                    need an ``agent``. Overrides are checked by the rule filter.

Every tick, each active agent's own policy (same weights for all) picks an action from its own
observation; idle agents wait. Commands, overrides and answers are logged (optionally to JSONL)
with what the policies would have done, like the single-agent controller.
"""

import json
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from core.embodied.agent_policy import AgentPolicy, check_decision
from core.embodied.team import TeamRole
from core.embodied.types import (
    HCIEvent,
    Instruction,
    Intervention,
    InterventionKind,
    Question,
)
from core.hci.controller import HCIResponse
from core.hci.qa import MockQA, QAContext, StepRecord


@dataclass
class TeamStepRecord:
    step: int
    actions: dict[int, str]  # agent -> action name (only agents that acted)
    sources: dict[int, str]  # "policy", "override" or "idle"
    rewards: dict[int, float]
    events: list[str]
    illegal_attempts: int = 0
    mission_complete: bool = False
    episode_over: bool = False
    latency_ms: float = 0.0


class TeamMockQA:
    """Rule-based team answers grounded in ``TeamRole.describe()``; per-agent questions fall
    through to ``MockQA``."""

    name = "mock"

    def __init__(self) -> None:
        self.single = MockQA()

    def answer(self, ctx: QAContext) -> str:
        if "robot" in ctx.facts:  # a question for one agent
            return self.single.answer(ctx)
        q, f = ctx.question.lower(), ctx.facts
        agents = [k for k in f if k.startswith("robot_")]
        if any(w in q for w in ("why", "who", "split", "divide", "assign", "plan")):
            return "Plan: " + "; ".join(f"{a} {f[a]}" for a in agents) + "."
        if any(w in q for w in ("left", "remaining", "progress", "done", "status", "how")):
            parts = [
                f"Mission '{f['mission']}' is {f['mission_state']} at team step {f['team_step']}."
            ]
            if "sites_left" in f:
                parts.append(
                    f"Visited: {', '.join(f['sites_visited']) or 'none'}. "
                    f"Left: {', '.join(f['sites_left']) or 'none'}."
                )
            return " ".join(parts)
        if any(w in q for w in ("where", "position", "everyone", "team")):
            return "; ".join(f"{a} is {f[a]}" for a in agents) + "."
        return (
            f"Team mission: {f['mission']} ({f['mission_state']}). Ask about progress, where "
            "everyone is, or how the work was split; or ask one rover with '@<n> ?<question>'."
        )


@dataclass
class TeamHCIController:
    role: TeamRole
    make_policy: Callable[[int], AgentPolicy]
    qa: Any = field(default_factory=TeamMockQA)
    history_len: int = 10
    log_path: Path | None = None

    def __post_init__(self) -> None:
        self.policies = {i: self.make_policy(i) for i in range(self.role.n_agents)}
        self.history: dict[int, deque[StepRecord]] = {}
        self.records: list[TeamStepRecord] = []
        self.interventions: list[dict[str, Any]] = []
        self.qa_log: list[dict[str, Any]] = []
        self.paused = False
        self.episode_over = True
        self._step_credits = 0
        self._overrides: dict[int, int] = {}

    @property
    def mission_complete(self) -> bool:
        return self.role.mission_complete()

    # ------------------------------------------------------------------ episode control

    def reset(self, scenario_seed: int | None = None) -> None:
        self.role.reset(scenario_seed)
        for p in self.policies.values():
            p.reset()
        self.history = {i: deque(maxlen=self.history_len) for i in range(self.role.n_agents)}
        self.records.clear()
        self.paused, self.episode_over = False, False
        self._step_credits, self._overrides = 0, {}

    def tick(self) -> TeamStepRecord | None:
        if self.episode_over:
            return None
        if self.paused:
            if self._step_credits == 0:
                return None
            self._step_credits -= 1
        names = self.role.action_names
        actions, sources, illegal = {}, {}, 0
        start = time.perf_counter()
        for i in self.role.active_agents():
            mask = self.role.legal_mask(i)
            if i in self._overrides:
                a = self._overrides.pop(i)
                if mask[a]:
                    actions[i], sources[i] = a, "override"
                    self._log("override_executed", {"agent": i, "action": names[a]})
                    continue
            if self.role.is_idle(i):
                actions[i], sources[i] = self.role.wait_action, "idle"
                continue
            d = self.policies[i].act(self.role.observe(i), mask)
            check_decision(d, mask)
            actions[i], sources[i] = d.action, "policy"
            illegal += d.illegal_attempt
        latency = 1000 * (time.perf_counter() - start)
        result = self.role.step(actions)
        for i, a in actions.items():
            info = result.infos.get(i, {})
            self.history[i].append(
                StepRecord(
                    step=len(self.records),
                    action=a,
                    action_name=names[a],
                    source=sources[i],
                    reward=result.rewards.get(i, 0.0),
                    done=result.episode_over,
                    success=result.mission_complete,
                    instruction=self.role.observe(i).instruction,
                    info=info,
                )
            )
        rec = TeamStepRecord(
            step=len(self.records),
            actions={i: names[a] for i, a in actions.items()},
            sources=sources,
            rewards=result.rewards,
            events=result.events,
            illegal_attempts=illegal,
            mission_complete=result.mission_complete,
            episode_over=result.episode_over,
            latency_ms=latency,
        )
        self.records.append(rec)
        self.episode_over = result.episode_over
        return rec

    def run(self, max_steps: int | None = None) -> list[TeamStepRecord]:
        """Step until the mission is complete, the episode ends, a pause, or ``max_steps``."""
        out: list[TeamStepRecord] = []
        while not self.paused and (max_steps is None or len(out) < max_steps):
            if self.mission_complete or self.episode_over:
                break
            if not any(not self.role.is_idle(i) for i in self.role.active_agents()):
                break  # nobody has anything to do
            rec = self.tick()
            if rec is None:
                break
            out.append(rec)
        return out

    # ------------------------------------------------------------------ human events

    def command(self, text: str) -> HCIResponse:
        """A team command in plain words."""
        try:
            task = self.role.parse_command(text)
            plan = self.role.assign(task)
        except ValueError as e:
            self._log("command_rejected", {"text": text, "reason": str(e)})
            return HCIResponse(False, str(e))
        lines = [f"Task '{task.kind}' for {len(plan)} rover(s):"]
        lines += [f"  robot_{i}: {a.instruction}" for i, a in sorted(plan.items())]
        lines += [f"  ({e})" for e in getattr(self.role, "last_events", [])]
        self._log(
            "command",
            {
                "text": text,
                "task": task.kind,
                "targets": [list(t) for t in task.targets],
                "plan": {i: [list(c) for c in a.route] for i, a in plan.items()},
            },
        )
        return HCIResponse(True, "\n".join(lines), plan)

    def submit(self, event: HCIEvent, agent: int | None = None) -> HCIResponse:
        if isinstance(event, Instruction):
            return self.command(event.text)
        if isinstance(event, Question):
            return self._answer(event, agent)
        if isinstance(event, Intervention):
            return self._intervene(event, agent)
        return HCIResponse(False, f"unknown event {event!r}")

    def _answer(self, q: Question, agent: int | None) -> HCIResponse:
        if self.episode_over and not self.records:
            return HCIResponse(False, "no episode running; reset first")
        focus = agent if agent is not None else 0
        facts = self.role.describe(agent)
        history = list(self.history.get(focus, ()))
        if agent is not None and history:
            facts["legal_actions_at_last_step"] = [
                self.role.action_names[a] for a in np.flatnonzero(self.role.legal_mask(agent))
            ]
        answer = self.qa.answer(QAContext(q.text, self.role.observe(focus), facts, history))
        self.qa_log.append(
            {"question": q.text, "agent": agent, "answer": answer, "step": len(self.records)}
        )
        return HCIResponse(True, answer)

    def _intervene(self, iv: Intervention, agent: int | None) -> HCIResponse:
        kind = iv.kind
        names = self.role.action_names
        if kind is InterventionKind.PAUSE:
            self.paused, msg = True, "Team paused."
        elif kind is InterventionKind.RESUME:
            self.paused, self._step_credits, msg = False, 0, "Team resumed."
        elif kind is InterventionKind.STEP:
            self.paused = True
            self._step_credits += 1
            msg = "Team will take one step."
        elif kind is InterventionKind.OVERRIDE:
            if agent is None:
                return HCIResponse(False, "say which rover to override, e.g. '@1 override wait'")
            try:
                a = (
                    iv.action
                    if isinstance(iv.action, int)
                    else self.role.parse_action(str(iv.action))
                )
            except ValueError as e:
                return HCIResponse(False, str(e))
            mask = self.role.legal_mask(agent)
            if not 0 <= a < len(mask) or not mask[a]:
                legal = [names[x] for x in np.flatnonzero(mask)]
                return HCIResponse(
                    False,
                    f"'{iv.action}' is illegal for robot_{agent} here (rule filter). "
                    f"Legal: {', '.join(legal)}",
                )
            self._overrides[agent] = a
            msg = f"robot_{agent}'s next action overridden: {names[a]}"
        elif kind is InterventionKind.SET_GOAL:
            if agent is None:
                return HCIResponse(False, "say which rover, e.g. '@1 goal 3 4'")
            return self.command(f"rover {agent} go to {iv.goal}")
        else:
            return HCIResponse(False, f"unsupported intervention {kind}")
        self._log(kind.value, {"agent": agent, "action": iv.action})
        return HCIResponse(True, msg)

    def _log(self, kind: str, detail: dict[str, Any]) -> None:
        entry = {
            "time": time.time(),
            "kind": kind,
            "team_step": len(self.records),
            "embodiment": self.role.embodiment,
            "scenario_seed": getattr(self.role, "scenario_seed", None),
            **{k: v for k, v in detail.items() if v is not None},
        }
        self.interventions.append(entry)
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, default=str) + "\n")
