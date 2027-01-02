"""LoRA fine-tuning of the MiniVLA LIBERO-90 checkpoint on LIBERO-Long demonstrations.

    .venv-libero/bin/python -m apps.libero.finetune --out runs/libero_long_lora --max-minutes 60

This is the "context off" training: one camera frame and the instruction in, one arm action out,
in Stanford's own prompt and action-token format. LoRA goes on the Qwen2.5-0.5B language model; the
vision encoders and projector stay frozen. Evaluate with ``eval_libero --adapter <out>/adapter``.

Pausing works as in apps.joint.finetune_minivla: Ctrl+C saves, ``--resume`` continues.
``--time-only`` measures speed: it trains ``--max-steps`` steps and skips validation and the
resumable state.
"""

import argparse
import json
import signal
import time
from pathlib import Path

import numpy as np

from apps.libero.demos import Episode, normalize, read_episodes, split
from apps.libero.eval_libero import UNNORM_KEY, load_libero_vla


class LiberoDemos:
    """One example per demonstration frame, encoded by Stanford's own batch transform."""

    def __init__(self, vla, episodes: list[Episode]):
        from prismatic.vla.datasets.datasets import RLDSBatchTransform

        self.episodes = episodes
        self.index = [(e, t) for e, ep in enumerate(episodes) for t in range(len(ep))]
        self.stats = vla.get_action_stats(UNNORM_KEY)
        self.encode = RLDSBatchTransform(
            vla.action_tokenizer,
            vla.llm_backbone.tokenizer,
            vla.vision_backbone.get_image_transform(),
            vla.llm_backbone.prompt_builder_fn,
        )

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i: int) -> dict:
        e, t = self.index[i]
        ep = self.episodes[e]
        return self.encode({
            "dataset_name": "libero_10",
            "action": normalize(ep.actions[t], self.stats)[None],
            "task": {"language_instruction": ep.instruction.encode()},
            "observation": {"image_primary": ep.image(t)[None]},
        })  # fmt: skip


def collate(items: list[dict], pad: int, device: str, dtype) -> dict:
    import torch
    from torch.nn.utils.rnn import pad_sequence

    ids = pad_sequence([x["input_ids"] for x in items], batch_first=True, padding_value=pad)
    labels = pad_sequence([x["labels"] for x in items], batch_first=True, padding_value=-100)
    lengths = torch.tensor([len(x["input_ids"]) for x in items])
    mask = torch.arange(ids.shape[1])[None] < lengths[:, None]
    pixels = {
        k: torch.stack([x["pixel_values"][k] for x in items]).to(device, dtype)
        for k in items[0]["pixel_values"]
    }
    return {"input_ids": ids.to(device), "labels": labels.to(device),
            "attention_mask": mask.to(device), "pixel_values": pixels}  # fmt: skip


def action_hits(logits, labels, action_ids: tuple[int, int]) -> tuple[int, int]:
    """Correct and total action tokens. Image patches come right after the first token, so the
    text part of the logits is the tail."""
    pred = logits[:, -labels.shape[1] : -1].argmax(-1)
    gold = labels[:, 1:]
    mask = (gold > action_ids[0]) & (gold < action_ids[1])
    return int(((pred == gold) & mask).sum()), int(mask.sum())


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--data", default="data/libero_rlds/libero_10_no_noops")
    p.add_argument("--out", default="runs/libero_long_lora")
    p.add_argument("--device", default="auto")
    p.add_argument("--precision", default="float32", choices=["bfloat16", "float32"])
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--accum", type=int, default=4)
    p.add_argument("--max-steps", type=int, default=5000)
    p.add_argument("--max-minutes", type=float, default=None)
    p.add_argument("--val-frames", type=int, default=200)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--time-only", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    import torch
    from peft import (
        LoraConfig,
        get_peft_model,
        get_peft_model_state_dict,
        set_peft_model_state_dict,
    )

    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    state_path = out / "state.pt"
    if args.resume and not state_path.exists():
        raise SystemExit(f"--resume: no {state_path}")
    if not args.resume and state_path.exists():
        raise SystemExit(f"{state_path} exists: add --resume, or pick another --out")
    if not args.resume:
        (out / "args.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")

    train_eps, val_eps = split(read_episodes(args.data))
    vla, device, dtype = load_libero_vla(args.device, args.precision)
    vla.requires_grad_(False)
    llm = get_peft_model(
        vla.llm_backbone.llm,
        LoraConfig(r=args.rank, lora_alpha=min(args.rank, 16), lora_dropout=0.0,
                   target_modules="all-linear", init_lora_weights="gaussian"),
    )  # fmt: skip
    vla.llm_backbone.llm = llm
    vla.to(device, dtype=dtype)
    llm.print_trainable_parameters()
    train, val = LiberoDemos(vla, train_eps), LiberoDemos(vla, val_eps)
    print(f"train {len(train_eps)} episodes / {len(train)} frames, "
          f"val {len(val_eps)} / {len(val)}; {device} {dtype}", flush=True)  # fmt: skip
    pad = vla.llm_backbone.tokenizer.pad_token_id
    tok = vla.action_tokenizer
    action_ids = (tok.action_token_begin_idx, tok.action_token_end_idx)
    params = [q for q in vla.parameters() if q.requires_grad]
    optim = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    picks = np.random.default_rng(args.seed).permutation(len(val))[: args.val_frames]

    def batch_of(ds, idx):
        return collate([ds[int(j)] for j in idx], pad, device, dtype)

    def validate() -> dict:
        vla.eval()
        losses, hit, n = [], 0, 0
        with torch.no_grad():
            for i in range(0, len(picks), args.batch):
                b = batch_of(val, picks[i : i + args.batch])
                o = vla(**b)
                h, k = action_hits(o.logits, b["labels"], action_ids)
                losses.append(float(o.loss) * len(b["labels"]))
                hit, n = hit + h, n + k
        return {"val/loss": sum(losses) / len(picks), "val/token_acc": hit / n}

    log = open(out / "train_log.jsonl", "a", encoding="utf-8")  # noqa: SIM115

    def write(rec: dict) -> None:
        print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()

    step, past, best = 0, 0.0, float("inf")
    if args.resume:
        st = torch.load(state_path, map_location="cpu", weights_only=False)
        set_peft_model_state_dict(llm, st["lora"])
        optim.load_state_dict(st["optim"])
        step, past, best = st["step"], st["minutes"], st["best"]
    elif not args.time_only:
        v = validate()
        best = v["val/loss"]
        write({"step": 0, **v})

    stop = {"now": False}
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.update(now=True))

    per_step = args.batch * args.accum
    start, times = time.time(), []
    order, order_epoch = None, None
    done = step >= args.max_steps
    while not done:
        t0 = time.time()
        epoch, k = divmod(step, len(train) // per_step)
        if epoch != order_epoch:  # fixed shuffle per epoch, so a resumed run continues in place
            order = np.random.default_rng(args.seed + epoch).permutation(len(train))
            order_epoch = epoch
        idx, total = order[k * per_step : (k + 1) * per_step], 0.0
        vla.train()
        for i in range(0, per_step, args.batch):
            loss = vla(**batch_of(train, idx[i : i + args.batch])).loss
            (loss / args.accum).backward()
            total += float(loss) / args.accum
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optim.step()
        optim.zero_grad()
        step += 1
        times.append(time.time() - t0)
        minutes = past + (time.time() - start) / 60
        over_time = args.max_minutes is not None and minutes - past >= args.max_minutes
        done = stop["now"] or step >= args.max_steps or over_time
        rec = {"step": step, "loss": round(total, 4), "seconds": round(times[-1], 2),
               "minutes": round(minutes, 2)}  # fmt: skip
        if not args.time_only and (step % args.eval_every == 0 or (done and not stop["now"])):
            rec |= validate()
            if rec["val/loss"] < best:
                best = rec["val/loss"]
                llm.save_pretrained(out / "best")
        if step % args.save_every == 0 or done:
            llm.save_pretrained(out / "adapter")
            if not args.time_only:
                state = {"lora": get_peft_model_state_dict(llm), "optim": optim.state_dict(),
                         "step": step, "minutes": minutes, "best": best}  # fmt: skip
                torch.save(state, state_path)
        if args.time_only or step % 10 == 0 or "val/loss" in rec or done:
            write(rec)
    log.close()
    if args.time_only:
        per_ex = float(np.median(times[2:] or times)) / per_step  # first steps include warm-up
        mem = torch.mps.driver_allocated_memory() / 1e9 if device == "mps" else float("nan")
        print(f"TIMING batch {args.batch} {args.precision}: {per_ex:.3f} s/example, "
              f"{per_ex * len(train) / 3600:.1f} h per epoch, {mem:.1f} GB on the GPU")  # fmt: skip


if __name__ == "__main__":
    main()
