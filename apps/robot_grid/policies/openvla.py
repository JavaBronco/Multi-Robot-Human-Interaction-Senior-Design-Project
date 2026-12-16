"""``OpenVLAPolicy``: OpenVLA-7B (pretrained or LoRA fine-tuned) via Hugging Face transformers.

API details follow the official README / model card (checked 2026-12): ``AutoProcessor`` and
``AutoModelForVision2Seq`` with ``trust_remote_code=True``, prompt
``"In: What action should the robot take to {instruction}?\\nOut:"``, and
``vla.predict_action(**inputs, unnorm_key=..., do_sample=False)`` returning a 7-DoF action.
The repo pins transformers==4.40.1, tokenizers==0.19.1, timm==0.9.10 (``pip install -e .[vla]``).

Two action modes (``action_mode`` in config):

* ``tokens`` (main path, needs a fine-tuned adapter): one forward pass, then constrained
  decoding of the next token over our 17 reserved action tokens with the rule-filter mask.
* ``zero_shot`` (baseline): ``predict_action`` on the pretrained model, projected onto our
  actions by ``ZeroShotActionMapper`` and clamped to the nearest legal action.

Hardware: the official code targets CUDA. bf16 weights are ~15 GB; 4-bit/8-bit quantization
uses bitsandbytes and is CUDA-only. ``device: mps`` (Apple Silicon) is attempted but untested
by the OpenVLA authors and needs >= ~16 GB free unified memory.
"""

import time
from pathlib import Path

import numpy as np

from apps.robot_grid.action_mapping import TokenActionMapper, ZeroShotActionMapper
from core.embodied.agent_policy import register_policy
from core.embodied.types import Decision, Observation

PROMPT = "In: What action should the robot take to {instruction}?\nOut:"
EMPTY_TOKEN_ID = 29871  # "▁": OpenVLA's predict_action appends it after "Out:" before decoding


def resolve_device(device: str = "auto") -> str:
    import torch

    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda:0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def format_prompt(instruction: str) -> str:
    """OpenVLA wraps the task in a question; drop the trailing period so it reads naturally."""
    return PROMPT.format(instruction=instruction.strip().rstrip(".").lower())


def load_openvla(
    model_path: str = "openvla/openvla-7b",
    adapter_path: str | None = None,
    device: str = "auto",
    dtype: str = "bf16",
    quantization: str | None = None,
    attn_implementation: str | None = None,
    local_files_only: bool = False,
):
    """Return (processor, model, device). Downloads ~15 GB on first use unless cached."""
    import torch
    from transformers import AutoModelForVision2Seq, AutoProcessor

    device = resolve_device(device)
    torch_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype]
    kwargs = dict(
        torch_dtype=torch_dtype,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
        local_files_only=local_files_only,
    )
    if attn_implementation:
        kwargs["attn_implementation"] = attn_implementation  # "flash_attention_2" needs flash-attn
    if quantization:
        if not device.startswith("cuda"):
            raise RuntimeError("4/8-bit quantization uses bitsandbytes and needs a CUDA GPU")
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=quantization == "4bit",
            load_in_8bit=quantization == "8bit",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
        )
    processor = AutoProcessor.from_pretrained(
        model_path, trust_remote_code=True, local_files_only=local_files_only
    )
    model = AutoModelForVision2Seq.from_pretrained(model_path, **kwargs)
    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path)
    if not quantization:
        model = model.to(device)
    model.eval()
    return processor, model, device


class OpenVLAPolicy:
    name = "openvla"

    def __init__(
        self,
        model_path: str = "openvla/openvla-7b",
        adapter_path: str | None = None,
        action_mode: str = "tokens",
        device: str = "auto",
        dtype: str = "bf16",
        quantization: str | None = None,
        unnorm_key: str = "bridge_orig",
        attn_implementation: str | None = None,
        local_files_only: bool = False,
        zero_shot_thresholds: dict | None = None,
    ) -> None:
        if action_mode not in ("tokens", "zero_shot"):
            raise ValueError("action_mode must be 'tokens' or 'zero_shot'")
        if action_mode == "tokens" and adapter_path is None:
            print(
                "warning: action_mode=tokens without a fine-tuned adapter; the pretrained "
                "model was never trained on our action tokens"
            )
        import torch

        self.torch = torch
        self.processor, self.model, self.device = load_openvla(
            model_path,
            adapter_path,
            device,
            dtype,
            quantization,
            attn_implementation,
            local_files_only,
        )
        self.dtype = next(self.model.parameters()).dtype
        self.action_mode, self.unnorm_key = action_mode, unnorm_key
        self.token_mapper = TokenActionMapper(self.processor.tokenizer.vocab_size)
        from apps.robot_grid.action_mapping import ZeroShotThresholds

        self.zero_shot_mapper = ZeroShotActionMapper(
            ZeroShotThresholds(**(zero_shot_thresholds or {}))
        )
        if Path(str(adapter_path or "")).exists():
            self.name = f"openvla[{Path(adapter_path).name}]"

    def reset(self) -> None:
        pass

    def _inputs(self, obs: Observation):
        from PIL import Image

        inputs = self.processor(format_prompt(obs.instruction), Image.fromarray(obs.image))
        return inputs.to(self.device, dtype=self.dtype)

    def act(self, obs: Observation, legal_mask: np.ndarray) -> Decision:
        torch = self.torch
        start = time.perf_counter()
        inputs = self._inputs(obs)
        with torch.inference_mode():
            if self.action_mode == "zero_shot":
                action7 = self.model.predict_action(
                    **inputs, unnorm_key=self.unnorm_key, do_sample=False
                )
                decision = self.zero_shot_mapper.to_env_action(np.asarray(action7), legal_mask)
            else:
                ids = inputs["input_ids"]
                if not bool((ids[:, -1] == EMPTY_TOKEN_ID).all()):
                    empty = torch.full((ids.shape[0], 1), EMPTY_TOKEN_ID, device=ids.device)
                    inputs["input_ids"] = torch.cat([ids, empty], dim=1)
                    if "attention_mask" in inputs:
                        am = inputs["attention_mask"]
                        inputs["attention_mask"] = torch.cat([am, torch.ones_like(empty)], 1)
                logits = self.model(**inputs).logits[0, -1].float().cpu().numpy()
                decision = self.token_mapper.to_env_action(logits, legal_mask)
        decision.info["latency_ms"] = 1000 * (time.perf_counter() - start)
        return decision


@register_policy("openvla")
def make_openvla(**cfg) -> OpenVLAPolicy:
    cfg.pop("role", None)
    cfg.pop("seed", None)
    return OpenVLAPolicy(**cfg)
