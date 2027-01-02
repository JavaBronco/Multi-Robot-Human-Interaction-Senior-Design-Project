"""Policies that handle *every* embodiment through the shared action log.

All of them answer with the number of one listed legal action, so the same code serves a rover
("1. walk north (soil, energy 1.0)") and a battle ("1. use Surf (Water, power 95, x2 ...)").

| backend      | what it is                                                  | needs           |
|--------------|-------------------------------------------------------------|-----------------|
| joint_random | uniform over the listed legal actions (floor)               | nothing         |
| joint_rules  | hand-written rules per task, reading only the log text      | nothing         |
| joint_llm    | ONE local language model, same prompt format for both tasks | transformers +  |
|              | (the single-model path; fine-tune it on the joint records)  | local weights   |

``joint_rules`` is two rule sets behind one interface, a baseline, not a single model.
"""

import re
import time
from typing import Any

import numpy as np

from core.embodied.agent_policy import register_policy
from core.embodied.types import Decision, Observation

_LINE = re.compile(r"^\s*(\d+)\.\s+(.*)$")
_NUMBER = re.compile(r"\b(\d+)\b")


def candidates(obs: Observation) -> list[tuple[int, str]]:
    """(action index, name) for the listed legal actions, in log order."""
    if not obs.actions:
        raise ValueError("observation has no listed actions; build it with an action log")
    return [(int(c.action), c.name) for c in obs.actions]


def answer_to_decision(text: str, obs: Observation) -> Decision:
    """A model's text answer -> a listed legal action (clamped to option 1 if unusable)."""
    cands = candidates(obs)
    raw = text.strip().lower()
    m = _NUMBER.search(raw)
    if m and 1 <= int(m.group(1)) <= len(cands):
        return Decision(cands[int(m.group(1)) - 1][0], info={"answer": text})
    for a, name in sorted(cands, key=lambda c: -len(c[1])):
        if name.lower() in raw:
            return Decision(a, info={"answer": text})
    return Decision(cands[0][0], illegal_attempt=True, clamped=True, info={"answer": text})


def log_lines(log: str) -> list[tuple[int, str]]:
    return [(int(m.group(1)), m.group(2)) for m in map(_LINE.match, log.splitlines()) if m]


class JointRandom:
    name = "joint_random"

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)

    def reset(self) -> None:
        pass

    def act(self, obs: Observation, legal_mask: np.ndarray) -> Decision:
        cands = candidates(obs)
        return Decision(cands[int(self.rng.integers(len(cands)))][0])


def battle_rule_choice(log: str) -> int:
    """Number of the best-looking battle action from the log text alone.

    Damaging moves score power x effectiveness x STAB x accuracy. If nothing does damage, or
    the turn is a forced replacement, switch to the teammate that takes the least from the
    foe's types (ties: most HP).
    """
    best_move, best_score, switches = None, 0.0, []
    for n, body in log_lines(log):
        if body.startswith("use "):
            power = re.search(r"power (\d+)", body)
            if not power:
                continue
            eff = re.search(r"\bx([\d.]+)", body)  # "x2 super effective", "(x0)"
            acc = re.search(r"accuracy (\d+)", body)
            score = float(power.group(1)) * (float(eff.group(1)) if eff else 1.0)
            score *= 1.5 if "STAB" in body else 1.0
            score *= float(acc.group(1)) / 100 if acc else 1.0
            if score > best_score:
                best_move, best_score = n, score
        elif body.startswith("switch to "):
            hp = re.search(r"HP (\d+)%", body)
            hit = re.search(r"hit it x([\d.]+)", body)
            switches.append((float(hit.group(1)) if hit else 1.0, -float(hp.group(1)) if hp
                             else 0.0, n))  # fmt: skip
    if best_move is not None:
        return best_move
    if switches:
        return min(switches)[2]
    return 1


class JointRules:
    """Rover: the robot ``log_rules``. Battle: ``battle_rule_choice``. Text only."""

    name = "joint_rules"

    def __init__(self) -> None:
        from apps.robot_grid.policies.action_log import LogRulesPolicy

        self.robot = LogRulesPolicy()

    def reset(self) -> None:
        pass

    def act(self, obs: Observation, legal_mask: np.ndarray) -> Decision:
        if obs.embodiment.startswith("pokemon"):
            n = battle_rule_choice(obs.action_log)
        else:
            n = int(self.robot.choose(obs.action_log))
        return answer_to_decision(str(n), obs)


SYSTEM_PROMPT = (
    "You are one agent that can control a planetary rover or a Pokémon trainer. The message "
    "describes the situation and lists the legal actions. Reply with one number only."
)


class JointLLM:
    """One causal language model for both tasks (text in, option number out).

    Never downloads implicitly (``local_files_only=True``). ``adapter`` loads a LoRA adapter
    fine-tuned on the joint records.
    """

    name = "joint_llm"

    def __init__(
        self,
        model: str = "Qwen/Qwen2.5-0.5B-Instruct",
        device: str = "auto",
        adapter: str | None = None,
        max_new_tokens: int = 4,
        local_files_only: bool = True,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if device == "auto":
            device = (
                "cuda"
                if torch.cuda.is_available()
                else "mps"
                if torch.backends.mps.is_available()
                else "cpu"
            )
        self.tok = AutoTokenizer.from_pretrained(model, local_files_only=local_files_only)
        self.model = AutoModelForCausalLM.from_pretrained(
            model, local_files_only=local_files_only
        ).to(device)
        if adapter:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, adapter).to(device)
        self.model.eval()
        self.device, self.max_new_tokens = device, max_new_tokens

    def reset(self) -> None:
        pass

    def prompt(self, obs: Observation) -> str:
        msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": obs.action_log},
        ]
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def act(self, obs: Observation, legal_mask: np.ndarray) -> Decision:
        import torch

        ids = self.tok(self.prompt(obs), return_tensors="pt").to(self.device)
        t0 = time.perf_counter()
        with torch.no_grad():
            out = self.model.generate(
                **ids, max_new_tokens=self.max_new_tokens, do_sample=False,
                pad_token_id=self.tok.eos_token_id,
            )  # fmt: skip
        text = self.tok.decode(out[0, ids["input_ids"].shape[1] :], skip_special_tokens=True)
        d = answer_to_decision(text, obs)
        d.info["latency_ms"] = 1000 * (time.perf_counter() - t0)
        return d


@register_policy("joint_random")
def make_joint_random(seed: int = 0, **_: Any) -> JointRandom:
    return JointRandom(seed)


@register_policy("joint_rules")
def make_joint_rules(**_: Any) -> JointRules:
    return JointRules()


@register_policy("joint_llm")
def make_joint_llm(
    model: str = "Qwen/Qwen2.5-0.5B-Instruct",
    device: str = "auto",
    adapter: str | None = None,
    max_new_tokens: int = 4,
    local_files_only: bool = True,
    **_: Any,
) -> JointLLM:
    return JointLLM(model, device, adapter, max_new_tokens, local_files_only)
