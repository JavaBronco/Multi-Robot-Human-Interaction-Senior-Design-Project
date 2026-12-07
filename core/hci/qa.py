"""Q&A for the Unified HCI layer. OpenVLA only outputs actions, so questions go here.

Backends get a ``QAContext`` (image, status, instruction, ground-truth facts and the last N
steps) and return a string. ``make_qa({"backend": "mock" | "local_vlm", ...})`` builds one.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from core.embodied.types import Observation


@dataclass
class StepRecord:
    """One executed step, kept by the controller for Q&A, logs and evaluation."""

    step: int
    action: int
    action_name: str
    source: str  # "policy" or "override"
    reward: float
    done: bool
    success: bool
    instruction: str
    illegal_attempt: bool = False
    clamped: bool = False
    latency_ms: float = 0.0
    info: dict[str, Any] = field(default_factory=dict)


@dataclass
class QAContext:
    question: str
    observation: Observation
    facts: dict[str, Any]  # AgentRole.describe(): ground truth the answer must agree with
    history: Sequence[StepRecord]


class QABackend(Protocol):
    name: str

    def answer(self, ctx: QAContext) -> str: ...


def context_to_text(ctx: QAContext) -> str:
    """Plain-text state summary given to language-model backends alongside the image."""
    lines = [
        f"Agent type: {ctx.observation.embodiment}",
        f"Current instruction: {ctx.observation.instruction}",
        "Status: " + ", ".join(f"{k}={_fmt(v)}" for k, v in ctx.observation.status.items()),
    ]
    lines += [f"{k}: {v}" for k, v in ctx.facts.items()]
    if ctx.history:
        lines.append("Recent steps (oldest first):")
        for r in ctx.history:
            used = ", ".join(
                f"{k}={_fmt(v)}" for k, v in r.info.items() if k in ("energy_used", "damage")
            )
            lines.append(
                f"  step {r.step}: {r.action_name} ({r.source}) reward={r.reward:.2f}"
                + (f", {used}" if used else "")
            )
    return "\n".join(lines)


def _fmt(v: Any) -> str:
    return f"{v:.2f}" if isinstance(v, float) else str(v)


class MockQA:
    """Rule-based, grounded only in the context. Default backend for tests and dev."""

    name = "mock"

    def answer(self, ctx: QAContext) -> str:
        q = ctx.question.lower()
        s, f = ctx.observation.status, ctx.facts
        if any(w in q for w in ("energy", "health", "battery", "left", "remaining")):
            return (
                f"Energy is at {100 * s.get('energy', 0):.0f}% and health at "
                f"{100 * s.get('health', 0):.0f}%."
            )
        if "why" in q:
            if not ctx.history:
                return "I haven't taken any actions yet."
            last = ctx.history[-1]
            if last.source == "override":
                return f"I did '{last.action_name}' because a human overrode my choice."
            used = last.info.get("energy_used")
            cost = f" It cost {used:g} energy." if used is not None else ""
            alts = f.get("legal_actions_at_last_step") or f.get("legal_actions", [])
            return (
                f"I chose '{last.action_name}' to make progress toward the goal "
                f"({s.get('goal_direction', 'unknown direction')}).{cost} "
                f"Legal options at that step were: {', '.join(alts) or 'none'}."
            )
        if any(w in q for w in ("see", "look", "around", "terrain", "view")):
            vis = f.get("visible_terrain", {})
            seen = ", ".join(f"{n} {t}" for t, n in vis.items() if n) or "nothing"
            return (
                f"In my view I see {seen} cells. The goal is to the "
                f"{s.get('goal_direction', '?')}, {s.get('goal_distance', '?')} cells away."
            )
        if any(w in q for w in ("where", "goal", "far")):
            return (
                f"I'm at {f.get('position')}; the goal is at {f.get('goal')}, to the "
                f"{s.get('goal_direction', '?')}."
            )
        if any(w in q for w in ("doing", "task", "instruction")):
            return f"My current task: {ctx.observation.instruction}"
        return "I can answer about what I see, my energy and health, my goal, and my last action."


class LocalVLMQA:
    """A small local vision-language model (Hugging Face transformers), loaded lazily.

    Default model fits an 18 GB Apple Silicon laptop alongside the env. It needs a newer
    transformers than OpenVLA's pinned 4.40.1, so run it in its own environment/process if
    both are used together (see README).
    """

    name = "local_vlm"
    SYSTEM = (
        "You are the onboard assistant of an agent. Answer the human's question in one or "
        "two sentences using ONLY the image and the state below. If the state does not "
        "contain the answer, say you don't know."
    )

    def __init__(
        self,
        model_path: str = "HuggingFaceTB/SmolVLM-Instruct",
        device: str = "auto",
        max_new_tokens: int = 96,
        local_files_only: bool = False,
    ) -> None:
        import torch
        import transformers
        from transformers import AutoProcessor

        if device == "auto":
            device = (
                "cuda"
                if torch.cuda.is_available()
                else "mps"
                if torch.backends.mps.is_available()
                else "cpu"
            )
        model_cls = (
            getattr(transformers, "AutoModelForImageTextToText", None)
            or transformers.AutoModelForVision2Seq
        )
        self.processor = AutoProcessor.from_pretrained(
            model_path, local_files_only=local_files_only
        )
        self.model = (
            model_cls.from_pretrained(
                model_path,
                torch_dtype=torch.bfloat16 if device != "cpu" else torch.float32,
                local_files_only=local_files_only,
            )
            .to(device)
            .eval()
        )
        self.device, self.max_new_tokens, self.torch = device, max_new_tokens, torch

    def answer(self, ctx: QAContext) -> str:
        from PIL import Image

        text = f"{self.SYSTEM}\n\nState:\n{context_to_text(ctx)}\n\nQuestion: {ctx.question}"
        messages = [
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}
        ]
        prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = self.processor(
            text=prompt, images=[Image.fromarray(ctx.observation.image)], return_tensors="pt"
        ).to(self.device)
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        new_tokens = out[0, inputs["input_ids"].shape[1] :]
        return self.processor.decode(new_tokens, skip_special_tokens=True).strip()


QA_BACKENDS: dict[str, Callable[..., QABackend]] = {"mock": MockQA, "local_vlm": LocalVLMQA}


def make_qa(cfg: dict[str, Any] | None) -> QABackend:
    cfg = dict(cfg or {"backend": "mock"})
    name = cfg.pop("backend", "mock")
    if name not in QA_BACKENDS:
        raise KeyError(f"unknown QA backend '{name}'; known: {sorted(QA_BACKENDS)}")
    return QA_BACKENDS[name](**cfg)
