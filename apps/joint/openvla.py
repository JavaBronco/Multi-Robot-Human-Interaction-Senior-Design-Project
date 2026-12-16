"""OpenVLA as the ONE model for both tasks: image + action-log text in, option number out.

Every decision (a rover's move, a battle turn) is posed the same way::

    image   the rover's camera, or the rendered battle screen (224x224)
    prompt  "In: <action log: task, status, numbered legal actions>\\nOut:"
    answer  one reserved token per option number 1..MAX_OPTIONS

Option ``k`` (1-based) is token ``vocab_size - k``: the same reserved-token trick as the
single-robot pipeline (``apps.robot_grid.action_mapping.TokenActionMapper``), but over the
*listed options* rather than a fixed action space, so one output head serves any task. Decoding
is constrained to the options actually listed, so the model can never pick an unlisted action;
whether its unconstrained choice was out of range is still recorded.

Without a fine-tuned adapter the pretrained model was never trained on these tokens, so its
choices are a "before training" baseline only. Train with ``apps.joint.finetune_openvla``.

Hardware: see ``apps.robot_grid.policies.openvla`` (bf16 7B needs ~15 GB; fine-tuning needs a
CUDA GPU with >= ~27 GB, or QLoRA on a 24 GB card).
"""

import time
from pathlib import Path
from typing import Any

import numpy as np

from core.embodied.agent_policy import register_policy
from core.embodied.records import DecisionRecord, load_image, read_records
from core.embodied.types import Decision, Observation

MAX_OPTIONS = 16  # the joint dataset lists at most 13 (rovers) and 9 (battles)
IMAGE_SIZE = 224
IGNORE_INDEX = -100
PROMPT = "In: {log}\nOut:"


def format_joint_prompt(action_log: str) -> str:
    return PROMPT.format(log=action_log.strip())


def blank_image(size: int = IMAGE_SIZE) -> np.ndarray:
    return np.full((size, size, 3), 128, dtype=np.uint8)


class OptionTokenMapper:
    """Option number k (1-based) <-> reserved token ``vocab_size - k``."""

    def __init__(self, vocab_size: int, max_options: int = MAX_OPTIONS) -> None:
        self.vocab_size, self.max_options = vocab_size, max_options
        self.token_ids = np.array([vocab_size - k for k in range(1, max_options + 1)])

    def token_for(self, option_index: int) -> int:
        """0-based option index -> token id."""
        if not 0 <= option_index < self.max_options:
            raise ValueError(f"option {option_index + 1} is outside 1..{self.max_options}")
        return int(self.token_ids[option_index])

    def mask(self, n_options: int) -> np.ndarray:
        if n_options > self.max_options:
            raise ValueError(f"{n_options} options listed; MAX_OPTIONS is {self.max_options}")
        m = np.zeros(self.max_options, dtype=np.int8)
        m[:n_options] = 1
        return m

    def choose(self, scores: np.ndarray, n_options: int) -> tuple[int, bool]:
        """Scores over the option tokens -> (0-based option, unconstrained choice was unlisted)."""
        free = int(np.argmax(scores))
        masked = np.where(self.mask(n_options).astype(bool), scores, -np.inf)
        return int(np.argmax(masked)), free >= n_options


# ------------------------------------------------------------------ training data


def encode_example(
    rec: DecisionRecord, image: np.ndarray | None, processor, mapper: OptionTokenMapper
) -> dict[str, Any]:
    """One record -> input_ids / labels / pixel_values / legal_mask / action (torch tensors).

    Sequence: ``<s> In: <log>\\nOut: ▁ <option token> </s>``; loss only on the option token
    and EOS, as in the official OpenVLA fine-tuning script.
    """
    import torch
    from PIL import Image

    from apps.robot_grid.policies.openvla import EMPTY_TOKEN_ID

    tok = processor.tokenizer
    ids = list(tok(format_joint_prompt(rec.action_log), add_special_tokens=True).input_ids)
    if ids[-1] != EMPTY_TOKEN_ID:
        ids.append(EMPTY_TOKEN_ID)
    option = rec.answer - 1
    ids += [mapper.token_for(option), tok.eos_token_id]
    labels = [IGNORE_INDEX] * (len(ids) - 2) + ids[-2:]
    img = Image.fromarray(image if image is not None else blank_image())
    pixels = processor.image_processor(img, return_tensors="pt")["pixel_values"][0]
    return {
        "input_ids": torch.tensor(ids),
        "labels": torch.tensor(labels),
        "pixel_values": pixels,
        "legal_mask": torch.tensor(mapper.mask(len(rec.candidates))),
        "action": option,
    }


class JointRecordDataset:
    """DecisionRecords of one split (both tasks mixed) as OpenVLA training examples."""

    def __init__(
        self,
        records_dir: str | Path,
        split: str,
        processor,
        mapper: OptionTokenMapper,
        embodiments: list[str] | None = None,
        max_records: int | None = None,
    ) -> None:
        self.dir, self.processor, self.mapper = Path(records_dir), processor, mapper
        recs = [
            r
            for r in read_records(records_dir, split)
            if embodiments is None or r.embodiment in embodiments
        ]
        if max_records:
            rng = np.random.default_rng(0)
            idx = rng.permutation(len(recs))[:max_records]
            recs = [recs[i] for i in sorted(idx)]
        if not recs:
            raise ValueError(f"no {split} records in {records_dir}")
        self.records = recs

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, i: int) -> dict[str, Any]:
        rec = self.records[i]
        return encode_example(rec, load_image(self.dir, rec), self.processor, self.mapper)


# ------------------------------------------------------------------ policy


class JointOpenVLA:
    """One OpenVLA (optionally + LoRA adapter) answering every rover and battle prompt."""

    name = "joint_openvla"

    def __init__(
        self,
        model_path: str = "openvla/openvla-7b",
        adapter_path: str | None = None,
        device: str = "auto",
        dtype: str = "bf16",
        quantization: str | None = None,
        local_files_only: bool = True,
        _loaded: tuple | None = None,  # (processor, model, device): tests inject a fake
    ) -> None:
        import torch

        from apps.robot_grid.policies.openvla import load_openvla

        self.torch = torch
        if _loaded is None:
            if adapter_path is None:
                print("warning: no adapter: the pretrained model never saw the option tokens")
            _loaded = load_openvla(
                model_path, adapter_path, device, dtype, quantization, None, local_files_only
            )
        self.processor, self.model, self.device = _loaded
        self.dtype = next(self.model.parameters()).dtype
        self.mapper = OptionTokenMapper(self.processor.tokenizer.vocab_size)
        if adapter_path:
            self.name = f"joint_openvla[{Path(adapter_path).name}]"

    def reset(self) -> None:
        pass

    def scores(self, obs: Observation) -> np.ndarray:
        """Logits of the option tokens at the answer position."""
        from PIL import Image

        from apps.robot_grid.policies.openvla import EMPTY_TOKEN_ID

        torch = self.torch
        image = obs.image if obs.image is not None else blank_image()
        inputs = self.processor(format_joint_prompt(obs.action_log), Image.fromarray(image))
        inputs = inputs.to(self.device, dtype=self.dtype)
        ids = inputs["input_ids"]
        if not bool((ids[:, -1] == EMPTY_TOKEN_ID).all()):
            empty = torch.full((ids.shape[0], 1), EMPTY_TOKEN_ID, device=ids.device)
            inputs["input_ids"] = torch.cat([ids, empty], dim=1)
            if "attention_mask" in inputs:
                am = inputs["attention_mask"]
                inputs["attention_mask"] = torch.cat([am, torch.ones_like(empty)], 1)
        with torch.inference_mode():
            logits = self.model(**inputs).logits[0, -1].float().cpu().numpy()
        return logits[self.mapper.token_ids]

    def act(self, obs: Observation, legal_mask: np.ndarray) -> Decision:
        if not obs.actions:
            raise ValueError("joint_openvla needs an observation with an action log")
        start = time.perf_counter()
        option, unlisted = self.mapper.choose(self.scores(obs), len(obs.actions))
        return Decision(
            int(obs.actions[option].action),
            illegal_attempt=unlisted,
            clamped=unlisted,
            info={"option": option + 1, "latency_ms": 1000 * (time.perf_counter() - start)},
        )


@register_policy("joint_openvla")
def make_joint_openvla(**cfg: Any) -> JointOpenVLA:
    cfg.pop("role", None)
    cfg.pop("seed", None)
    return JointOpenVLA(**cfg)
