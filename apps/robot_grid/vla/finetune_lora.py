"""LoRA fine-tuning of OpenVLA-7B on robot demos, with one reserved token per action.

``python -m apps.robot_grid.vla.finetune_lora --config configs/robot_vla.yaml``

Mirrors the official ``vla-scripts/finetune.py`` (LoRA ``r=32``, ``lora_alpha=min(r, 16)``,
``target_modules="all-linear"``, ``init_lora_weights="gaussian"``; optional 4-bit nf4 QLoRA;
loss only on the action token(s) and EOS), but reads our ``demos.py`` shards with a plain
PyTorch Dataset instead of RLDS, and each step has exactly ONE action token (17 classes).

Sequence per sample::

    <s> In: What action should the robot take to {instruction}?\\nOut: ▁ <action_token> </s>
    labels: -100 ...................................................... a_tok       eos

Validation accuracy uses constrained decoding with the legal mask, as at inference.

GPU memory (official numbers, 7B, bf16, LoRA r=32): ~72 GB at batch 16; "at least ~27 GB" with a
smaller batch plus gradient accumulation; 48 GB fits batch 12. QLoRA (use_quantization) needs
less but is CUDA-only and hurts quality. An 18 GB Apple Silicon laptop cannot fine-tune 7B:
use a CUDA machine (A100/H100 40-80 GB, or a 24 GB card with QLoRA + batch 1-2).
"""

import argparse
import json
import time
from pathlib import Path
from typing import Any

from apps.robot_grid.action_mapping import TokenActionMapper
from apps.robot_grid.policies.openvla import EMPTY_TOKEN_ID, format_prompt, resolve_device
from apps.robot_grid.vla.demos import load_split
from core.utils.config import load_config

IGNORE_INDEX = -100


class DemoDataset:
    """Shards -> dicts of input_ids / labels / pixel_values / legal_mask (torch tensors)."""

    def __init__(self, data_dir: str | Path, split: str, processor, mapper: TokenActionMapper):
        self.data = load_split(data_dir, split)
        self.processor, self.mapper = processor, mapper

    def __len__(self) -> int:
        return len(self.data["actions"])

    def __getitem__(self, i: int) -> dict[str, Any]:
        import torch
        from PIL import Image

        tok = self.processor.tokenizer
        ids = tok(
            format_prompt(str(self.data["instructions"][i])), add_special_tokens=True
        ).input_ids
        if ids[-1] != EMPTY_TOKEN_ID:
            ids = ids + [EMPTY_TOKEN_ID]
        action = int(self.data["actions"][i])
        ids = ids + [self.mapper.token_for(action), tok.eos_token_id]
        labels = [IGNORE_INDEX] * (len(ids) - 2) + ids[-2:]
        pixels = self.processor.image_processor(
            Image.fromarray(self.data["images"][i]), return_tensors="pt"
        )["pixel_values"][0]
        return {
            "input_ids": torch.tensor(ids),
            "labels": torch.tensor(labels),
            "pixel_values": pixels,
            "legal_mask": torch.tensor(self.data["legal_masks"][i]),
            "action": action,
        }


def collate(batch: list[dict[str, Any]], pad_id: int) -> dict[str, Any]:
    import torch
    from torch.nn.utils.rnn import pad_sequence

    input_ids = pad_sequence(
        [b["input_ids"] for b in batch], batch_first=True, padding_value=pad_id
    )
    labels = pad_sequence(
        [b["labels"] for b in batch], batch_first=True, padding_value=IGNORE_INDEX
    )
    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": input_ids.ne(pad_id),
        "pixel_values": torch.stack([b["pixel_values"] for b in batch]),
        "legal_mask": torch.stack([b["legal_mask"] for b in batch]),
        "action": torch.tensor([b["action"] for b in batch]),
    }


def action_predictions(model, logits, labels, mapper: TokenActionMapper, legal_mask):
    """(unconstrained, constrained) action predictions at each sample's action-token position."""
    import torch

    num_patches = model.vision_backbone.featurizer.patch_embed.num_patches
    text_logits = logits[:, num_patches:-1]  # aligned with labels[:, 1:] (official finetune.py)
    targets = labels[:, 1:]
    token_ids = torch.as_tensor(mapper.token_ids, device=logits.device)
    is_action = torch.isin(targets, token_ids)
    pos = is_action.float().argmax(dim=1)  # exactly one action token per sample
    scores = text_logits[torch.arange(len(pos)), pos][:, token_ids].float()
    unconstrained = scores.argmax(-1)
    constrained = scores.masked_fill(~legal_mask.bool().to(scores.device), -torch.inf).argmax(-1)
    return unconstrained, constrained


def finetune(
    cfg: dict[str, Any],
    allow_non_cuda: bool = False,
    make_dataset=None,
    make_mapper=None,
) -> Path:
    """LoRA fine-tune. ``make_dataset(split, processor, mapper)`` and ``make_mapper(vocab_size)``
    swap in another dataset / answer-token set (the joint model uses them); defaults are the
    robot_grid demos and its 17 action tokens."""
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from torch.utils.data import DataLoader
    from transformers import AutoModelForVision2Seq, AutoProcessor, BitsAndBytesConfig

    fcfg, vcfg = cfg["finetune"], cfg.get("openvla", {})
    device = resolve_device(vcfg.get("device", "auto"))
    if not device.startswith("cuda") and not allow_non_cuda:
        raise SystemExit(
            f"device is {device}: fine-tuning 7B needs a CUDA GPU with >= ~27 GB "
            "(see module docstring). Pass --allow-non-cuda to try anyway."
        )
    torch.manual_seed(cfg.get("seed", 0))
    out_dir = Path(fcfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    model_path = vcfg.get("model_path", "openvla/openvla-7b")
    local = vcfg.get("local_files_only", True)  # set false in the config to allow the download
    processor = AutoProcessor.from_pretrained(
        model_path, trust_remote_code=True, local_files_only=local
    )
    quant = None
    if fcfg.get("use_quantization"):
        quant = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4"
        )
    model = AutoModelForVision2Seq.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        quantization_config=quant,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
        local_files_only=local,
    )
    if quant is not None:
        model = prepare_model_for_kbit_training(model)
    else:
        model = model.to(device)
    rank = fcfg.get("lora_rank", 32)
    model = get_peft_model(
        model,
        LoraConfig(
            r=rank,
            lora_alpha=min(rank, 16),
            lora_dropout=fcfg.get("lora_dropout", 0.0),
            target_modules="all-linear",
            init_lora_weights="gaussian",
        ),
    )
    model.print_trainable_parameters()

    mapper = (make_mapper or TokenActionMapper)(processor.tokenizer.vocab_size)
    pad_id = processor.tokenizer.pad_token_id
    if pad_id is None:
        pad_id = processor.tokenizer.eos_token_id

    def loader(split: str, shuffle: bool) -> DataLoader:
        if make_dataset is not None:
            ds = make_dataset(split, processor, mapper)
        else:
            ds = DemoDataset(fcfg["data_dir"], split, processor, mapper)
        return DataLoader(
            ds,
            batch_size=fcfg.get("batch_size", 8),
            shuffle=shuffle,
            collate_fn=lambda b: collate(b, pad_id),
            num_workers=0,
        )

    train_dl, val_dl = loader("train", True), loader("val", False)
    params = [p for p in model.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(params, lr=fcfg.get("learning_rate", 5e-4))
    accum = fcfg.get("grad_accumulation_steps", 1)
    max_steps = fcfg.get("max_steps", 5000)
    log = open(out_dir / "train_log.jsonl", "a", encoding="utf-8")

    def to_dev(batch):
        return {k: (v.to(device) if hasattr(v, "to") else v) for k, v in batch.items()}

    def evaluate() -> dict[str, float]:
        model.eval()
        n = correct = correct_c = illegal = 0
        with torch.no_grad():
            for batch in val_dl:
                b = to_dev(batch)
                out = model(
                    input_ids=b["input_ids"],
                    attention_mask=b["attention_mask"],
                    pixel_values=b["pixel_values"].to(torch.bfloat16),
                )
                unc, con = action_predictions(
                    model, out.logits, b["labels"], mapper, b["legal_mask"]
                )
                act = b["action"]
                n += len(act)
                correct += int((unc == act).sum())
                correct_c += int((con == act).sum())
                legal = b["legal_mask"].bool()
                illegal += int((~legal[torch.arange(len(unc)), unc]).sum())
        model.train()
        return {
            "val/acc": correct / n,
            "val/acc_constrained": correct_c / n,
            "val/illegal_rate": illegal / n,
        }

    model.train()
    step, micro, start = 0, 0, time.time()
    while step < max_steps:
        for batch in train_dl:
            b = to_dev(batch)
            out = model(
                input_ids=b["input_ids"],
                attention_mask=b["attention_mask"],
                pixel_values=b["pixel_values"].to(torch.bfloat16),
                labels=b["labels"],
            )
            (out.loss / accum).backward()
            micro += 1
            if micro % accum:
                continue
            optim.step()
            optim.zero_grad()
            step += 1
            rec: dict[str, Any] = {
                "step": step,
                "loss": float(out.loss),
                "elapsed_s": time.time() - start,
            }
            if step % fcfg.get("eval_every", 500) == 0 or step == max_steps:
                rec |= evaluate()
            if step % 10 == 0 or len(rec) > 3:
                print(json.dumps(rec))
                log.write(json.dumps(rec) + "\n")
                log.flush()
            if step % fcfg.get("save_every", 1000) == 0 or step == max_steps:
                model.save_pretrained(out_dir / "adapter")
                processor.save_pretrained(out_dir / "adapter")
            if step >= max_steps:
                break
    with open(out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, default=str)
    log.close()
    return out_dir / "adapter"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", nargs="*", default=[])
    parser.add_argument("--allow-non-cuda", action="store_true")
    args = parser.parse_args()
    print(f"adapter saved to {finetune(load_config(args.config, args.set), args.allow_non_cuda)}")


if __name__ == "__main__":
    main()
