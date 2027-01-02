"""``HCIController``: one interaction layer for any agent (robot now, NPC later).

It owns the act loop and routes human events:

* ``Instruction``  -> ``role.set_instruction`` (takes effect on the next step).
* ``Question``     -> the Q&A backend, with the current image, status, facts and last N steps.
* ``Intervention`` -> pause / resume / single-step / override next action / set goal.

Overrides are checked against the rule filter's mask, so a human can't force an illegal move.
Every intervention and instruction is logged (optionally to JSONL) together with what the
policy would have done, so the log doubles as correction data.

No I/O happens here: ``core.hci.cli`` is one frontend and a web UI can call ``submit`` and
``tick`` the same way.
"""

import json
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from core.embodied.agent_policy import AgentPolicy, check_decision
from core.embodied.agent_role import AgentRole
from core.embodied.types import (
    HCIEvent,
    Instruction,
    Intervention,
    InterventionKind,
    Observation,
    Question,
)
from core.hci.qa import MockQA, QABackend, QAContext, StepRecord


@dataclass
class HCIResponse:
    ok: bool
    message: str
    data: Any = None


@dataclass
class HCIController:
    role: AgentRole
    policy: AgentPolicy
    qa: QABackend = field(default_factory=MockQA)
    history_len: int = 10
    log_path: Path | None = None

    def __post_init__(self) -> None:
        self.history: deque[StepRecord] = deque(maxlen=self.history_len)
        self.records: list[StepRecord] = []
        self.interventions: list[dict[str, Any]] = []
        self.qa_log: list[dict[str, Any]] = []
        self.paused = False
        self.done = True
        self.success = False
        self._step_credits = 0
        self._override: int | None = None
        self.obs: Observation | None = None

    # ------------------------------------------------------------------ episode control

    def reset(self, scenario_seed: int | None = None) -> Observation:
        self.obs = self.role.reset(scenario_seed)
        self.policy.reset()
        self.history.clear()
        self.records.clear()
        self.done, self.success, self.paused = False, False, False
        self._step_credits, self._override = 0, None
        return self.obs

    def tick(self) -> StepRecord | None:
        """Run one step unless paused (a STEP intervention grants one step while paused)."""
        if self.done or self.obs is None:
            return None
        if self.paused:
            if self._step_credits == 0:
                return None
            self._step_credits -= 1

        mask = self.role.legal_mask()
        start = time.perf_counter()
        decision = self.policy.act(self.obs, mask)
        latency = 1000 * (time.perf_counter() - start)
        check_decision(decision, mask)
        action, source = decision.action, "policy"
        if self._override is not None:
            action, source = self._override, "override"
            self._log(
                "override_executed",
                {
                    "action": self.role.action_names[action],
                    "policy_action": self.role.action_names[decision.action],
                },
            )
            self._override = None

        instruction = self.obs.instruction
        legal_before = [self.role.action_names[a] for a in np.flatnonzero(mask)]
        result = self.role.step(action)
        record = StepRecord(
            step=len(self.records),
            action=action,
            action_name=self.role.action_names[action],
            source=source,
            reward=result.reward,
            done=result.done,
            success=result.success,
            instruction=instruction,
            illegal_attempt=decision.illegal_attempt and source == "policy",
            clamped=decision.clamped and source == "policy",
            latency_ms=decision.info.get("latency_ms", latency),
            info={**result.info, "legal_before": legal_before},
        )
        self.records.append(record)
        self.history.append(record)
        self.obs = result.obs
        if result.done:
            self.done, self.success = True, result.success
        return record

    def run(self, max_steps: int | None = None) -> list[StepRecord]:
        """Step until the episode ends, the agent is paused, or ``max_steps`` is reached."""
        out = []
        while not self.done and not self.paused and (max_steps is None or len(out) < max_steps):
            rec = self.tick()
            if rec is None:
                break
            out.append(rec)
        return out

    # ------------------------------------------------------------------ human events

    def submit(self, event: HCIEvent) -> HCIResponse:
        if isinstance(event, Question):
            return self._answer(event)
        if isinstance(event, Instruction):
            self.role.set_instruction(event.text)
            self.obs = self.role.observe()
            self._log("instruction", {"text": event.text})
            return HCIResponse(True, f"New instruction: {self.obs.instruction}")
        if isinstance(event, Intervention):
            return self._intervene(event)
        return HCIResponse(False, f"unknown event {event!r}")

    def _answer(self, q: Question) -> HCIResponse:
        if self.obs is None:
            return HCIResponse(False, "no episode running; reset first")
        facts = self.role.describe()
        if self.history:
            facts["legal_actions_at_last_step"] = self.history[-1].info.get("legal_before", [])
        ctx = QAContext(q.text, self.obs, facts, list(self.history))
        answer = self.qa.answer(ctx)
        self.qa_log.append(
            {
                "question": q.text,
                "answer": answer,
                "backend": self.qa.name,
                "step": len(self.records),
                "status": dict(self.obs.status),
                "facts": {k: v for k, v in facts.items()},
                "last_action": self.history[-1].action_name if self.history else None,
            }
        )
        return HCIResponse(True, answer)

    def _intervene(self, iv: Intervention) -> HCIResponse:
        kind = iv.kind
        if kind is InterventionKind.PAUSE:
            self.paused = True
            msg = "Paused."
        elif kind is InterventionKind.RESUME:
            self.paused, self._step_credits = False, 0
            msg = "Resumed."
        elif kind is InterventionKind.STEP:
            self.paused = True
            self._step_credits += 1
            msg = "Will take one step."
        elif kind is InterventionKind.OVERRIDE:
            try:
                action = (
                    iv.action
                    if isinstance(iv.action, int)
                    else self.role.parse_action(str(iv.action))
                )
            except ValueError as e:
                return HCIResponse(False, str(e))
            mask = self.role.legal_mask()
            if not 0 <= action < len(mask) or not mask[action]:
                legal = [self.role.action_names[a] for a in np.flatnonzero(mask)]
                return HCIResponse(
                    False, f"'{iv.action}' is illegal here (rule filter). Legal: {', '.join(legal)}"
                )
            self._override = action
            msg = f"Next action overridden: {self.role.action_names[action]}"
        elif kind is InterventionKind.SET_GOAL:
            try:
                self.role.set_goal(iv.goal)
            except (ValueError, TypeError) as e:
                return HCIResponse(False, f"can't set goal: {e}")
            self.obs = self.role.observe()
            msg = f"Goal set to {self.role.describe().get('goal', iv.goal)}"
        else:
            return HCIResponse(False, f"unsupported intervention {kind}")
        self._log(kind.value, {"action": iv.action, "goal": iv.goal})
        return HCIResponse(True, msg)

    def _log(self, kind: str, detail: dict[str, Any]) -> None:
        entry = {
            "time": time.time(),
            "kind": kind,
            "step": len(self.records),
            "embodiment": self.role.embodiment,
            "scenario_seed": getattr(self.role, "scenario_seed", None),
            "instruction": self.obs.instruction if self.obs else None,
            "status": dict(self.obs.status) if self.obs else None,
            **{k: v for k, v in detail.items() if v is not None},
        }
        self.interventions.append(entry)
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, default=str) + "\n")
