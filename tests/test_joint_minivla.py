"""MiniVLA prompt / answer format, with a fake tokenizer: no download, no GPU, no prismatic."""

import numpy as np
import pytest

from apps.joint.minivla import (
    IGNORE_INDEX,
    IM_END,
    MAX_OPTIONS,
    chat_prompt,
    choose,
    encode_text,
    option_token,
)
from core.embodied.records import DecisionRecord


class FakeTokenizer:
    """One id per whitespace-free chunk; special tokens get their own id."""

    def __init__(self) -> None:
        self.vocab: dict[str, int] = {}

    def __call__(self, text, add_special_tokens=False):
        import re

        parts = re.findall(r"<\|[^|]+\|>|\S+", text)

        class Out:
            input_ids = [self.vocab.setdefault(p, len(self.vocab)) for p in parts]

        return Out()


def rec(answer: int = 3) -> DecisionRecord:
    cands = [{"action": i, "name": f"a{i}"} for i in range(5)]
    return DecisionRecord("pokemon_battle", "e", 0, "train", "Task: Win.\n 1. a0", cands,
                          answer, answer - 1, "npc_ai", 10)  # fmt: skip


def test_option_tokens():
    assert option_token(1) == "<|extra_0|>" and option_token(16) == "<|extra_15|>"
    with pytest.raises(ValueError):
        option_token(MAX_OPTIONS + 1)


def test_chat_prompt_matches_qwen_turn():
    p = chat_prompt("  Task: Win.\n")
    assert p.startswith("<|im_start|>system\n") and p.endswith("<|im_start|>assistant\n")
    assert "<|im_start|>user\nTask: Win.<|im_end|>\n" in p


def test_encode_supervises_only_the_answer():
    tok = FakeTokenizer()
    ids, labels = encode_text(rec(answer=3), tok)
    assert len(ids) == len(labels)
    assert labels[-2:] == [tok.vocab["<|extra_2|>"], tok.vocab[IM_END]] == ids[-2:]
    assert set(labels[:-2]) == {IGNORE_INDEX}


def test_choose_is_constrained_to_listed_options():
    s = np.zeros(MAX_OPTIONS)
    s[7], s[2] = 5.0, 1.0
    assert choose(s, 4) == (2, True)
    assert choose(s, 9) == (7, False)


def test_unified_base_answers_with_letters_not_arm_action_tokens():
    class Tok:
        def __call__(self, text, add_special_tokens=False):
            return type("E", (), {"input_ids": [text]})

    ids, labels = encode_text(rec(answer=3), Tok(), answers=list("ABCDEFGHIJKLMNOP"))
    assert ids[-1] == "C<|im_end|>" and labels[-1] == ids[-1]
    assert encode_text(rec(answer=3), Tok())[0][-1] == "<|extra_2|><|im_end|>"
