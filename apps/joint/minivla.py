"""MiniVLA (~1B: OpenVLA's DINOv2+SigLIP vision + Qwen2.5-0.5B) as the ONE model for both tasks.

MiniVLA (Stanford ILIAD, https://github.com/Stanford-ILIAD/openvla-mini) is OpenVLA with the 7B
Llama-2 swapped for Qwen2.5-0.5B: 7x smaller, so it runs and LoRA-trains on an Apple Silicon Mac.
We start from its base VLM (``prism-qwen25-extra-dinosiglip-224px-0_5b``, trained on LLaVA data,
not on robot actions), since our answers are option numbers, not arm motions.

Same task format as ``apps.joint.openvla``::

    image   rover camera / battle screen        -> DINOv2 + SigLIP patches
    prompt  Qwen chat turn with the action log  (numbered legal actions)
    answer  <|extra_{k-1}|> for option k, then <|im_end|>

Input mode (``apps.joint.inputs``): "text", "image" or "text+image"; "auto" uses whatever the
observation has. Text-only examples skip the vision encoders (Prismatic's unimodal path).

The base model already reserves 256 ``<|extra_i|>`` tokens; options 1..16 use the first 16.
Decoding is constrained to the listed options.

Environment: MiniVLA pins transformers 4.40.1 / timm 0.9.10, so it lives in its own venv::

    python3.11 -m venv .venv-minivla
    .venv-minivla/bin/pip install torch==2.5.1 torchvision==0.20.1 transformers==4.40.1 \\
        tokenizers==0.19.1 timm==0.9.10 peft==0.11.1 draccus==0.8.0 einops jsonlines rich \\
        sentencepiece accelerate huggingface_hub pillow "numpy<2" pyyaml pytest
    # for live rover missions and battles in eval_joint
    .venv-minivla/bin/pip install gymnasium==1.3.0 pettingzoo tensorboard \\
        poke-env==0.16.1 mujoco==4.1.0
    git clone https://github.com/Stanford-ILIAD/openvla-mini ../openvla-mini
    .venv-minivla/bin/pip install --no-deps -e ../openvla-mini -e .

Their package imports its TensorFlow/RLDS data pipeline at import time; we never use it, so those
modules are stubbed (``import_prismatic``) instead of installing TensorFlow.

Downloads on first use (~7 GB in the HF cache): the checkpoint (2.6 GB), DINOv2-L (1.1 GB) and
SigLIP-SO400M (3.3 GB incl. its unused text tower). Inference ~0.35 s/decision, ~2.8 GB on MPS.
"""

import importlib.abc
import importlib.machinery
import os
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from apps.joint.inputs import AUTO, BOTH, TEXT, ModalityMix, render, resolve_mode
from core.embodied.agent_policy import register_policy
from core.embodied.records import DecisionRecord, load_image, read_records
from core.embodied.types import Decision, Observation

REPO = "Stanford-ILIAD/prism-qwen25-extra-dinosiglip-224px-0_5b"
CHECKPOINT = "checkpoints/step-020792-epoch-01-loss=0.5268.pt"  # final step of their run
MAX_OPTIONS = 16
IGNORE_INDEX = -100
SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."  # their prompter
IM_START, IM_END = "<|im_start|>", "<|im_end|>"

_STUB = ("dlimp", "tensorflow", "tensorflow_datasets", "tensorflow_graphics", "json_numpy",
         "wandb", "absl")  # fmt: skip


def option_token(k: int) -> str:
    """Option number k (1-based) -> its answer token."""
    if not 1 <= k <= MAX_OPTIONS:
        raise ValueError(f"option {k} is outside 1..{MAX_OPTIONS}")
    return f"<|extra_{k - 1}|>"


def chat_prompt(action_log: str) -> str:
    """Qwen chat format exactly as MiniVLA's ``QwenPromptBuilder`` builds one human turn."""
    return (
        f"{IM_START}system\n{SYSTEM}{IM_END}\n"
        f"{IM_START}user\n{action_log.strip()}{IM_END}\n{IM_START}assistant\n"
    )


def encode_text(
    rec: DecisionRecord, tokenizer, mode: str = BOTH, answers: list[str] | None = None
) -> tuple[list[int], list[int]]:
    """input_ids / labels for one record: loss only on the option token and <|im_end|>."""
    token = answers[rec.answer - 1] if answers else option_token(rec.answer)
    prompt = tokenizer(chat_prompt(render(rec.action_log, mode)), add_special_tokens=False)
    prompt = prompt.input_ids
    answer = tokenizer(token + IM_END, add_special_tokens=False).input_ids
    ids = list(prompt) + list(answer)
    return ids, [IGNORE_INDEX] * len(prompt) + list(answer)


# ------------------------------------------------------------------ loading


class _StubFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, name, path, target=None):
        if name.split(".")[0] in _STUB:
            return importlib.machinery.ModuleSpec(name, self, is_package=True)
        return None

    def create_module(self, spec):
        from unittest import mock

        module = mock.MagicMock(name=spec.name)
        module.__path__, module.__spec__ = [], spec
        return module

    def exec_module(self, module) -> None:
        pass


def import_prismatic() -> None:
    """Make ``prismatic`` importable without its TensorFlow data pipeline."""
    if "prismatic" in sys.modules:
        return
    os.environ.setdefault("PRISMATIC_DATA_ROOT", tempfile.gettempdir())  # unused here
    if not any(isinstance(f, _StubFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _StubFinder())
    sibling = Path(__file__).resolve().parents[3] / "openvla-mini"
    if sibling.exists() and str(sibling) not in sys.path:
        sys.path.append(str(sibling))
    import prismatic  # noqa: F401


def resolve_device(device: str = "auto") -> str:
    import torch

    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda:0"
    return "mps" if torch.backends.mps.is_available() else "cpu"


@dataclass
class MiniVLA:
    vlm: Any
    tokenizer: Any
    image_transform: Any
    device: str
    option_ids: list[int]
    answers: list[str] | None = None  # answer token per option; None = <|extra_k|>
    dtype: Any = None  # model precision; None = bfloat16

    def pixels(self, image: np.ndarray | None) -> dict:
        """Image -> {"dino": (1,3,224,224), "siglip": ...} on the device."""
        import torch
        from PIL import Image

        if image is None:
            image = np.full((224, 224, 3), 128, dtype=np.uint8)
        px = self.image_transform(Image.fromarray(image))
        dtype = self.dtype or torch.bfloat16
        return {k: v[None].to(self.device, dtype) for k, v in px.items()}


OPTION_SEEDS = "ABCDEFGHIJKLMNOP"  # one distinct ordinary token per option


def init_option_rows(llm, tokenizer) -> None:
    """Give the 16 option tokens distinct embeddings (copies of the letters A..P).

    The base checkpoint never trained the ``<|extra_k|>`` rows, so they are all but
    identical (max difference ~1e-4) and the model cannot express which option it
    prefers; LoRA leaves the tied embedding frozen, so training cannot fix that.
    The copy is deterministic, so training and inference see the same rows.
    """
    import torch

    seeds = tokenizer.convert_tokens_to_ids(list(OPTION_SEEDS))
    options = tokenizer.convert_tokens_to_ids([option_token(k) for k in range(1, 17)])
    with torch.no_grad():
        for emb in {
            id(e): e for e in (llm.get_input_embeddings(), llm.get_output_embeddings())
        }.values():
            emb.weight[options] = emb.weight[seeds].clone()


def load_minivla(
    checkpoint: str | None = None,
    adapter: str | None = None,
    device: str = "auto",
    local_files_only: bool = True,
    base: str = "vlm",
) -> MiniVLA:
    """Build MiniVLA (vision + Qwen + projector), optionally with our LoRA adapter.

    ``base="vlm"`` is the plain vision-language model. ``base="libero90"`` is the unified model:
    Stanford's LIBERO-90 weights stay frozen and drive the robot arm, and the adapter adds battles
    (``arm_weights`` switches it off for LIBERO).
    """
    if base == "libero90":
        return _load_on_libero90(adapter, device)
    if base != "vlm":
        raise ValueError(f"unknown base {base!r}")
    import json

    import torch
    from huggingface_hub import hf_hub_download

    import_prismatic()
    from prismatic.models.materialize import (
        get_llm_backbone_and_tokenizer,
        get_vision_backbone_and_transform,
    )
    from prismatic.models.vlms import PrismaticVLM

    if checkpoint is None:
        checkpoint = hf_hub_download(REPO, CHECKPOINT, local_files_only=local_files_only)
    config = Path(checkpoint).parents[1] / "config.json"
    if not config.exists():
        config = hf_hub_download(REPO, "config.json", local_files_only=local_files_only)
    cfg = json.loads(Path(config).read_text(encoding="utf-8"))["model"]
    vision, transform = get_vision_backbone_and_transform(
        cfg["vision_backbone_id"], cfg["image_resize_strategy"], 1
    )
    llm, tokenizer = get_llm_backbone_and_tokenizer(
        cfg["llm_backbone_id"], llm_max_length=2048, inference_mode=True
    )
    vlm = PrismaticVLM.from_pretrained(
        checkpoint, cfg["model_id"], vision, llm, arch_specifier=cfg["arch_specifier"]
    )
    init_option_rows(vlm.llm_backbone.llm, tokenizer)
    if adapter:
        from peft import PeftModel

        vlm.llm_backbone.llm = PeftModel.from_pretrained(vlm.llm_backbone.llm, adapter)
    device = resolve_device(device)
    vlm = vlm.to(device, dtype=torch.bfloat16).eval()
    option_ids = tokenizer.convert_tokens_to_ids([option_token(k) for k in range(1, 17)])
    return MiniVLA(vlm, tokenizer, transform, device, option_ids)


def _load_on_libero90(adapter: str | None, device: str) -> MiniVLA:
    """LIBERO-90 weights + optional battle adapter. Options are answered with the letters A..P:
    the <|extra_k|> tokens used elsewhere are this checkpoint's arm-action tokens."""
    import torch

    from apps.libero.eval_libero import load_libero_vla

    vla, device, _ = load_libero_vla(device, "bfloat16")
    if adapter:
        from peft import PeftModel

        llm = PeftModel.from_pretrained(vla.llm_backbone.llm, adapter)
        vla.llm_backbone.llm = llm.to(device, dtype=torch.bfloat16).eval()
    tok = vla.llm_backbone.tokenizer
    letters = list(OPTION_SEEDS)
    return MiniVLA(vla, tok, vla.vision_backbone.get_image_transform(), device,
                   tok.convert_tokens_to_ids(letters), letters)  # fmt: skip


def arm_weights(m: MiniVLA):
    """Context manager: the exact LIBERO-90 weights, with the battle adapter switched off."""
    from contextlib import nullcontext

    llm = m.vlm.llm_backbone.llm
    return llm.disable_adapter() if hasattr(llm, "disable_adapter") else nullcontext()


# ------------------------------------------------------------------ inference


# Text is padded to a multiple of this, so a Mac compiles a few GPU graphs, not one per length.
PAD_TO = 64


def padded_length(n: int) -> int:
    return -(-n // PAD_TO) * PAD_TO


def option_scores(
    m: MiniVLA, action_log: str, image: np.ndarray | None, mode: str = AUTO
) -> np.ndarray:
    """Logits of the 16 option tokens at the answer position, in the given input mode."""
    import torch

    mode = resolve_mode(mode, has_image=image is not None, has_text=bool(action_log.strip()))
    text = chat_prompt(render(action_log, mode))
    ids = m.tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids
    n = ids.shape[1]
    pad = padded_length(n) - n
    mask = torch.nn.functional.pad(torch.ones_like(ids), (0, pad)).to(m.device)
    ids = torch.nn.functional.pad(ids, (0, pad), value=m.tokenizer.pad_token_id).to(m.device)
    extra = {}
    if mode == TEXT:  # empty multimodal_indices -> Prismatic runs the LLM alone, no patches
        extra["multimodal_indices"] = torch.zeros(0, dtype=torch.long, device=m.device)
    with torch.inference_mode():
        out = m.vlm(
            input_ids=ids,
            attention_mask=mask,
            pixel_values=m.pixels(image),
            **extra,
        )
    last = out.logits.shape[1] - 1 - pad  # padding is on the right, after the answer position
    return out.logits[0, last, m.option_ids].float().cpu().numpy()


def choose(scores: np.ndarray, n_options: int) -> tuple[int, bool]:
    """(0-based listed option with the best score, unconstrained favourite was unlisted)."""
    if not 1 <= n_options <= MAX_OPTIONS:
        raise ValueError(f"{n_options} options; supported 1..{MAX_OPTIONS}")
    return int(np.argmax(scores[:n_options])), int(np.argmax(scores)) >= n_options


class JointMiniVLA:
    """One MiniVLA (optionally + our LoRA adapter) answering every rover and battle prompt."""

    name = "joint_minivla"

    def __init__(
        self,
        adapter: str | None = None,
        device: str = "auto",
        input_mode: str = AUTO,
        **kw: Any,
    ) -> None:
        self.m = load_minivla(adapter=adapter, device=device, **kw)
        self.input_mode = input_mode
        if adapter:
            self.name = f"joint_minivla[{Path(adapter).name}]"
        if input_mode != AUTO:
            self.name += f"[{input_mode}]"

    def reset(self) -> None:
        pass

    def act(self, obs: Observation, legal_mask: np.ndarray) -> Decision:
        if not obs.actions:
            raise ValueError("joint_minivla needs an observation with an action log")
        start = time.perf_counter()
        option, unlisted = choose(
            option_scores(self.m, obs.action_log, obs.image, self.input_mode), len(obs.actions)
        )
        return Decision(
            int(obs.actions[option].action),
            illegal_attempt=unlisted,
            clamped=unlisted,
            info={
                "option": option + 1,
                "input_mode": self.input_mode,
                "latency_ms": 1000 * (time.perf_counter() - start),
            },
        )


@register_policy("joint_minivla")
def make_joint_minivla(**cfg: Any) -> JointMiniVLA:
    cfg.pop("role", None)
    cfg.pop("seed", None)
    return JointMiniVLA(**cfg)


# ------------------------------------------------------------------ training data


class MiniVLADataset:
    """Joint DecisionRecords of one split -> (input_ids, labels, pixel dict) examples.

    ``modality_mix`` picks each example's input mode (text+image / text / image) at random,
    so one adapter learns all three; the default is always text+image.
    """

    def __init__(
        self,
        m: MiniVLA,
        records_dir: str | Path,
        split: str,
        embodiments: list[str] | None = None,
        max_records: int | None = None,
        seed: int = 0,
        modality_mix: ModalityMix | None = None,
    ) -> None:
        self.m, self.dir = m, Path(records_dir)
        self.mix = modality_mix or ModalityMix.parse(None)
        self.rng = np.random.default_rng(seed + 1)
        recs = [
            r
            for r in read_records(records_dir, split)
            if embodiments is None or r.embodiment in embodiments
        ]
        if max_records and max_records < len(recs):
            idx = np.random.default_rng(seed).permutation(len(recs))[:max_records]
            recs = [recs[i] for i in sorted(idx)]
        if not recs:
            raise ValueError(f"no {split} records in {records_dir}")
        self.records = recs

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, i: int) -> dict[str, Any]:
        import torch
        from PIL import Image

        rec = self.records[i]
        img = load_image(self.dir, rec)
        mode = self.mix.sample(self.rng, has_image=img is not None)
        ids, labels = encode_text(rec, self.m.tokenizer, mode, self.m.answers)
        if img is None:
            img = np.full((224, 224, 3), 128, dtype=np.uint8)
        px = self.m.image_transform(Image.fromarray(img))
        return {"input_ids": torch.tensor(ids), "labels": torch.tensor(labels), "pixels": px,
                "has_image": mode != TEXT}  # fmt: skip


def collate(batch: list[dict[str, Any]], pad_id: int) -> dict[str, Any]:
    import torch
    from torch.nn.utils.rnn import pad_sequence

    ids = pad_sequence([b["input_ids"] for b in batch], batch_first=True, padding_value=pad_id)
    labels = pad_sequence(
        [b["labels"] for b in batch], batch_first=True, padding_value=IGNORE_INDEX
    )
    pad = padded_length(ids.shape[1]) - ids.shape[1]
    ids = torch.nn.functional.pad(ids, (0, pad), value=pad_id)
    labels = torch.nn.functional.pad(labels, (0, pad), value=IGNORE_INDEX)
    mask = torch.zeros_like(ids, dtype=torch.bool)
    for i, b in enumerate(batch):
        mask[i, : len(b["input_ids"])] = True
    pixels = {k: torch.stack([b["pixels"][k] for b in batch]) for k in batch[0]["pixels"]}
    out = {"input_ids": ids, "labels": labels, "attention_mask": mask, "pixel_values": pixels}
    with_image = [i for i, b in enumerate(batch) if b.get("has_image", True)]
    if len(with_image) < len(batch):  # text-only rows: Prismatic skips their patches
        out["multimodal_indices"] = torch.tensor(with_image, dtype=torch.long)
    return out
