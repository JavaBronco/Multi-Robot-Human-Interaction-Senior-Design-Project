"""The models that move the arm on CALVIN. FrameMorph's core decides; one of these carries it out.

vla-adapter   VLA-Adapter/CALVIN-ABC-Pro (MIT, 3 GB): MiniVLA's own backbone (Qwen2.5-0.5B with
              DINOv2 and SigLIP) with a different action head, trained on CALVIN's scenes A, B, C.
              The test is in scene D. Run alone it is the CALVIN baseline.
minivla       Our LIBERO baseline as it is. It has never seen CALVIN, so expect about 0.

Another model only needs ``reset()``, ``act(obs, text)`` and ``units``:
"calvin" = CALVIN's relative action (gripper 1 = open), "hand" = LIBERO's (gripper 1 = closed).
"""

from __future__ import annotations

import io
import sys
import types
from pathlib import Path

import numpy as np

SIBLING = Path(__file__).resolve().parents[3] / "VLA-Adapter"
REPO = "VLA-Adapter/CALVIN-ABC-Pro"
STATS = "calvin_abc_rlds"
SIZE, CROP = 224, 0.9
PROMPT = ("<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant."
          "<|im_end|>\n<|im_start|>user\nWhat action should the robot take to {}?<|im_end|>\n"
          "<|im_start|>assistant\n")  # fmt: skip


def import_vla_adapter(folder: Path = SIBLING) -> None:
    """Make VLA-Adapter's model code importable without its TensorFlow training pipeline, which its
    package files would load. openvla-mini uses the same package name, so only one fits a run."""
    have = sys.modules.get("prismatic")
    if have is not None:
        if str(folder / "prismatic") not in list(getattr(have, "__path__", [])):
            raise RuntimeError("another 'prismatic' is loaded: run one arm model per command")
        return
    if not (folder / "prismatic").exists():
        raise SystemExit(f"VLA-Adapter's code is missing: expected it in {folder}")
    for name in ("prismatic", "prismatic.models", "prismatic.vla", "prismatic.training",
                 "prismatic.extern", "prismatic.extern.hf"):  # fmt: skip
        package = types.ModuleType(name)
        package.__path__ = [str(folder.joinpath(*name.split(".")))]
        sys.modules[name] = package


def prepare_image(image: np.ndarray) -> np.ndarray:
    """A camera picture as the model was trained on it: saved as JPEG, resized to 224, the middle
    90% of its area cut out and enlarged again. VLA-Adapter does this with TensorFlow."""
    from PIL import Image

    jpeg = io.BytesIO()
    Image.fromarray(image).save(jpeg, "JPEG", quality=95)
    resized = Image.open(jpeg).resize((SIZE, SIZE), Image.Resampling.LANCZOS)
    x = np.asarray(resized, dtype=np.float32)
    edge = (1 - CROP**0.5) / 2
    at = np.linspace(edge, 1 - edge, SIZE) * (SIZE - 1)
    low = np.floor(at).astype(int)
    part = (at - low).astype(np.float32)
    rows = x[low] * (1 - part)[:, None, None] + x[low + 1] * part[:, None, None]
    out = rows[:, low] * (1 - part)[:, None] + rows[:, low + 1] * part[:, None]
    return (np.clip(out / 255, 0, 1) * 255.5).astype(np.uint8)


class Smoother:
    """VLA-Adapter's published way to act: ask the model at the first 3 of every 10 steps, for 8
    moves each time, and average the moves that overlap. Copied move for move, including that
    step 3 repeats the moves of step 2, because the published score was measured with it."""

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.i, self.plans = 0, []

    def next(self, ask) -> np.ndarray:
        i, self.i = self.i, (self.i + 1) % 10
        if i == 0:
            self.plans = []
        if i < 3:
            self.plans.append(ask())
        at = i if i < 3 or i > 7 else i - 1
        moves = [p[at - k] for k, p in enumerate(self.plans) if 0 <= at - k < 8]
        return np.mean(moves, axis=0)


class VLAAdapter:
    units = "calvin"

    def __init__(self, device: str = "auto", model=None):
        from apps.joint.minivla import resolve_device

        self.device = resolve_device(device)
        self.model, self.head, self.proprio, self.processor, self.stats = model or load(self.device)
        self.smoother = Smoother()

    def reset(self) -> None:
        self.smoother.reset()

    def act(self, obs: dict, text: str) -> np.ndarray:
        a = np.array(self.smoother.next(lambda: self.plan(obs, text)))
        a[6] = 1.0 if a[6] > 0.5 else -1.0  # the model's own scale: 1 = open
        return a

    def plan(self, obs: dict, text: str) -> np.ndarray:
        """The next 8 moves."""
        import torch
        from PIL import Image

        prompt = PROMPT.format(text.lower())
        views = [prepare_image(np.flipud(obs["agentview_image"])),
                 prepare_image(obs["wrist_image"])]  # fmt: skip
        inputs = [self.processor(prompt, Image.fromarray(v)) for v in views]
        pixels = torch.cat([i["pixel_values"] for i in inputs], dim=1)
        arm = np.concatenate([obs["robot_obs"][:7], obs["robot_obs"][-1:]])
        low, high = (np.array(self.stats["proprio"][q]) for q in ("q01", "q99"))
        arm = np.clip(2 * (arm - low) / (high - low + 1e-8) - 1, -1, 1)
        with torch.inference_mode():
            moves, _ = self.model.predict_action(
                input_ids=inputs[0]["input_ids"].to(self.device),
                attention_mask=inputs[0]["attention_mask"].to(self.device),
                pixel_values=pixels.to(self.device, torch.bfloat16), unnorm_key=STATS,
                proprio=arm, proprio_projector=self.proprio, action_head=self.head,
            )  # fmt: skip
        return np.asarray(moves)


def build(folder: Path, device: str, weights: bool = True):
    """The model from a downloaded folder; `weights` False gives the same model, untrained."""
    import contextlib
    import json

    import torch

    import_vla_adapter()
    with contextlib.redirect_stdout(io.StringIO()):  # it prints its constants
        from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
        from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction
        from prismatic.models.action_heads import L1RegressionActionHead
        from prismatic.models.projectors import ProprioProjector
        from prismatic.vla import constants
    if (constants.NUM_ACTIONS_CHUNK, constants.ACTION_DIM, constants.PROPRIO_DIM) != (8, 7, 8):
        raise RuntimeError("VLA-Adapter chose the settings of another robot")
    if weights:
        model = OpenVLAForActionPrediction.from_pretrained(folder, torch_dtype=torch.bfloat16)
    else:
        config = OpenVLAConfig.from_pretrained(folder)
        model = OpenVLAForActionPrediction(config)
    model.set_version("Pro")
    model.vision_backbone.set_num_images_in_input(2)
    model.norm_stats = json.loads((folder / "dataset_statistics.json").read_text("utf-8"))
    width = model.llm_dim
    head = L1RegressionActionHead(input_dim=width, hidden_dim=width, action_dim=7,
                                  use_pro_version=True)  # fmt: skip
    proprio = ProprioProjector(llm_dim=width, proprio_dim=8)
    if weights:
        for part, name in ((head, "action_head"), (proprio, "proprio_projector")):
            state = torch.load(folder / f"{name}--checkpoint.pt", weights_only=True,
                               map_location="cpu")  # fmt: skip
            part.load_state_dict({k.removeprefix("module."): v for k, v in state.items()})
    return [m.to(device, dtype=torch.bfloat16).eval() for m in (model, head, proprio)]


def load_processor(folder: Path):
    import_vla_adapter()
    from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor, PrismaticProcessor
    from transformers import AutoTokenizer

    images = PrismaticImageProcessor.from_pretrained(folder)
    return PrismaticProcessor(images, AutoTokenizer.from_pretrained(folder))


def load(device: str):
    from huggingface_hub import snapshot_download

    try:
        folder = Path(snapshot_download(REPO, local_files_only=True))
    except FileNotFoundError:
        raise SystemExit(f"{REPO} is not downloaded: see docs/calvin_setup.md") from None
    model, head, proprio = build(folder, device)
    return model, head, proprio, load_processor(folder), model.norm_stats[STATS]


class MiniVLAMover:
    units = "hand"

    def __init__(self, device: str = "auto"):
        from apps.libero.eval_libero import load_libero_vla

        self.vla, self.device, self.dtype = load_libero_vla(device, "float32")

    def reset(self) -> None:
        pass

    def act(self, obs: dict, text: str) -> np.ndarray:
        from apps.libero.eval_libero import env_gripper, libero_image, predict

        return env_gripper(predict(self.vla, self.device, self.dtype, libero_image(obs), text))


MOVERS = {"vla-adapter": VLAAdapter, "minivla": MiniVLAMover}
