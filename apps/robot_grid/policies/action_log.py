"""Text-only ``AgentPolicy`` backends that read nothing but the shared action log.

| backend    | needs                              | use                                          |
|------------|------------------------------------|----------------------------------------------|
| log_rules  | nothing (CPU)                      | proves the log alone is enough to act on     |
| log_llm    | transformers + a local text model  | the language-model path shared with Pokémon  |

Both ignore ``obs.image`` and ``obs.raw``: if they succeed, the action log carries everything
the decision needs. Answers go through ``ActionLogMapper``, so they can never be illegal.
"""

import re
import time
from typing import Any

import numpy as np

from apps.robot_grid.rules import ACTION_NAMES
from core.embodied.action_log import ActionLogMapper
from core.embodied.agent_policy import register_policy
from core.embodied.types import Decision, Observation

_LINE = re.compile(r"^\s*(\d+)\.\s+(.*)$")
_NUM = r"(-?\d+(?:\.\d+)?)"


def parse_log_actions(log: str) -> list[dict[str, Any]]:
    """Numbered action lines -> [{"number", "name", "energy", "damage", "goal_distance"}]."""
    out = []
    for line in log.splitlines():
        m = _LINE.match(line)
        if not m:
            continue
        body = m.group(2)
        name = body.split(" (")[0]

        def field(key: str, default: float, body: str = body) -> float:
            f = re.search(rf"{key} {_NUM}", body)
            return float(f.group(1)) if f else default

        out.append(
            {
                "number": int(m.group(1)),
                "name": name,
                "energy": field("energy", 0.0),
                "damage": field("damage", 0.0),
                "goal_distance": field("goal distance", np.inf),
            }
        )
    return out


class LogRulesPolicy:
    """Reads the log text, picks the action that most shortens the goal distance.

    Ties go to the cheapest action (energy + ``damage_weight`` * damage). Waiting is chosen
    only when nothing gets closer, so the policy does not stall in front of a wall forever:
    it then takes the cheapest move that keeps the distance.
    """

    name = "log_rules"

    def __init__(self, damage_weight: float = 4.0) -> None:
        self.damage_weight = damage_weight
        self.mapper = ActionLogMapper(ACTION_NAMES)

    def reset(self) -> None:
        pass

    def choose(self, log: str) -> str:
        acts = parse_log_actions(log)
        moves = [a for a in acts if a["name"] != "wait"]
        pool = moves or acts
        best = min(
            pool,
            key=lambda a: (a["goal_distance"], a["energy"] + self.damage_weight * a["damage"]),
        )
        return str(best["number"])

    def act(self, obs: Observation, legal_mask: np.ndarray) -> Decision:
        if not obs.action_log:
            raise ValueError("log_rules needs obs.action_log; build observations with a log")
        return self.mapper.to_env_action(self.choose(obs.action_log), legal_mask)


class LogLLMPolicy:
    """Any local causal language model, prompted with the action log, answers a number.

    The same prompt format is used by the Pokémon side, so one fine-tuned model can serve both.
    Weights are never downloaded implicitly (``local_files_only=True`` by default).
    """

    name = "log_llm"

    def __init__(
        self,
        model: str = "Qwen/Qwen2.5-0.5B-Instruct",
        device: str = "cpu",
        max_new_tokens: int = 6,
        local_files_only: bool = True,
    ) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer  # optional dependency

        self.tok = AutoTokenizer.from_pretrained(model, local_files_only=local_files_only)
        self.model = AutoModelForCausalLM.from_pretrained(
            model, local_files_only=local_files_only
        ).to(device)
        self.device, self.max_new_tokens = device, max_new_tokens
        self.mapper = ActionLogMapper(ACTION_NAMES)

    def reset(self) -> None:
        pass

    def act(self, obs: Observation, legal_mask: np.ndarray) -> Decision:
        msgs = [
            {"role": "system", "content": "You control an agent. Reply with one number only."},
            {"role": "user", "content": obs.action_log},
        ]
        prompt = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = self.tok(prompt, return_tensors="pt").to(self.device)
        t0 = time.perf_counter()
        out = self.model.generate(**ids, max_new_tokens=self.max_new_tokens, do_sample=False)
        text = self.tok.decode(out[0, ids["input_ids"].shape[1] :], skip_special_tokens=True)
        d = self.mapper.to_env_action(text, legal_mask)
        d.info["latency_ms"] = (time.perf_counter() - t0) * 1000
        return d


@register_policy("log_rules")
def make_log_rules(damage_weight: float = 4.0, **_) -> LogRulesPolicy:
    return LogRulesPolicy(damage_weight)


@register_policy("log_llm")
def make_log_llm(
    model: str = "Qwen/Qwen2.5-0.5B-Instruct",
    device: str = "cpu",
    max_new_tokens: int = 6,
    local_files_only: bool = True,
    **_,
) -> LogLLMPolicy:
    return LogLLMPolicy(model, device, max_new_tokens, local_files_only)
