"""LoRA fine-tuning of MiniVLA as one model for both tasks, on an Apple Silicon Mac (or CUDA).

    .venv-minivla/bin/python -m apps.joint.finetune_minivla --records data/joint \\
        --out runs/joint_minivla_lora --max-minutes 120

Vision encoders frozen; LoRA (r=32, alpha=16, all linear layers, as in OpenVLA's recipe) on the
Qwen2.5-0.5B language model; loss only on the option token and ``<|im_end|>``. Both tasks are
mixed in every batch. Every ``--eval-every`` steps, agreement with the experts is measured per
task on a fixed validation subset, and the adapter is saved (``adapter/`` = latest,
``best/`` = highest mean validation agreement). ``train_log.jsonl`` has every logged step.

Pausing: progress (LoRA weights, optimizer, step, data position) is saved to ``state.pt`` every
``--save-every`` steps and when the run is stopped (Ctrl+C / kill), so it can be trained in
sessions: rerun the same command with ``--resume``. ``--max-minutes`` limits one session.

Input modes: ``--modality-mix 0.6,0.2,0.2`` trains on text+image / text / image examples in
those proportions (``apps.joint.inputs``), and validation is then reported for every mode.
Without it every example is text+image, as in earlier runs.
"""

import argparse
import json
import random
import signal
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from apps.joint.inputs import BOTH, MODES, TEXT, ModalityMix
from apps.joint.minivla import (
    MiniVLADataset,
    choose,
    collate,
    load_minivla,
    option_scores,
)
from core.embodied.records import load_image


def free_cached_memory(device: str) -> None:
    """Return unused GPU memory. On a Mac the cache grows with every new text length and swaps."""
    if str(device).startswith("mps"):
        import torch

        torch.mps.empty_cache()


def validate(m, dataset: MiniVLADataset, modes: tuple[str, ...] = (BOTH,)) -> dict[str, float]:
    """Agreement per task (and per input mode when several); val/mean averages them all."""
    m.vlm.eval()
    hits, n = defaultdict(int), defaultdict(int)
    for i, rec in enumerate(dataset.records):
        if i % 8 == 0:
            free_cached_memory(m.device)
        img = load_image(dataset.dir, rec)
        for mode in modes:
            if mode != TEXT and img is None:
                continue
            option, _ = choose(option_scores(m, rec.action_log, img, mode), len(rec.candidates))
            key = rec.embodiment if len(modes) == 1 else f"{rec.embodiment}/{mode}"
            n[key] += 1
            hits[key] += int(option + 1 == rec.answer)
    out = {f"val/{k}": hits[k] / n[k] for k in sorted(n)}
    out["val/mean"] = float(np.mean(list(out.values())))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--records", default="data/joint")
    p.add_argument("--out", default="runs/joint_minivla_lora")
    p.add_argument("--device", default="auto")
    p.add_argument("--base", default="vlm", choices=["vlm", "libero90"],
                   help="libero90: add battles on top of the LIBERO-90 robot weights")  # fmt: skip
    p.add_argument("--tasks", nargs="+", default=None, help="embodiments to train on (all)")
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--accum", type=int, default=8)
    p.add_argument("--max-steps", type=int, default=3000)
    p.add_argument("--max-minutes", type=float, default=None)
    p.add_argument("--max-train-records", type=int, default=None)
    p.add_argument("--val-per-task", type=int, default=100)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument("--resume", action="store_true", help="continue from <out>/state.pt")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--modality-mix",
        default=None,
        help="fractions of text+image,text,image training examples, e.g. 0.6,0.2,0.2",
    )
    args = p.parse_args()

    import torch
    from peft import (
        LoraConfig,
        get_peft_model,
        get_peft_model_state_dict,
        set_peft_model_state_dict,
    )

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    state_path = out / "state.pt"
    if args.resume and not state_path.exists():
        raise SystemExit(f"--resume: no {state_path}")
    if not args.resume:
        (out / "args.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")

    m = load_minivla(device=args.device, base=args.base)
    m.vlm.requires_grad_(False)
    llm = get_peft_model(
        m.vlm.llm_backbone.llm,
        LoraConfig(
            r=args.rank,
            lora_alpha=min(args.rank, 16),
            lora_dropout=0.0,
            target_modules="all-linear",
            init_lora_weights="gaussian",
        ),
    )
    m.vlm.llm_backbone.llm = llm
    m.vlm.to(m.device, dtype=torch.bfloat16)
    llm.print_trainable_parameters()

    mix = ModalityMix.parse(args.modality_mix)
    val_modes = tuple(md for md in MODES if mix.weights.get(md, 0) > 0)
    train = MiniVLADataset(
        m, args.records, "train", max_records=args.max_train_records, seed=args.seed,
        modality_mix=mix, embodiments=args.tasks,
    )  # fmt: skip
    val = MiniVLADataset(m, args.records, "val", embodiments=args.tasks)
    by_task = defaultdict(list)
    for r in val.records:
        by_task[r.embodiment].append(r)
    rng = np.random.default_rng(args.seed)
    val.records = [
        r
        for recs in by_task.values()
        for r in (recs if len(recs) <= args.val_per_task else
                  [recs[i] for i in sorted(rng.permutation(len(recs))[: args.val_per_task])])
    ]  # fmt: skip
    pad = m.tokenizer.pad_token_id
    params = [q for q in m.vlm.parameters() if q.requires_grad]
    optim = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    sizes = {k: len(v) for k, v in by_task.items()}
    print(f"train {len(train)} records, val {len(val)} {sizes}")

    log = open(out / "train_log.jsonl", "a", encoding="utf-8")  # noqa: SIM115

    def write(rec: dict) -> None:
        print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()

    if args.resume:
        st = torch.load(state_path, map_location="cpu", weights_only=False)
        set_peft_model_state_dict(llm, st["lora"])
        optim.load_state_dict(st["optim"])
        step, pos, best, before, past = (
            st["step"],
            st["pos"],
            st["best"],
            st["before"],
            st["minutes"],
        )
        write({"resumed_at_step": step, "total_minutes": round(past, 2)})
    else:
        before = validate(m, val, val_modes)
        write({"step": 0, **before})
        step, pos, best, past = 0, 0, before["val/mean"], 0.0

    def save_state() -> None:
        torch.save(
            {"lora": get_peft_model_state_dict(llm), "optim": optim.state_dict(), "step": step,
             "pos": pos, "best": best, "before": before,
             "minutes": past + (time.time() - start) / 60},
            state_path,
        )  # fmt: skip
        llm.save_pretrained(out / "adapter")

    stop = {"now": False}

    def request_stop(*_) -> None:
        stop["now"] = True
        print("stopping after this step; progress will be saved", flush=True)

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    def order(epoch: int) -> np.ndarray:
        """Fixed shuffle per epoch, so a resumed run continues where it left off."""
        return np.random.default_rng(args.seed + epoch).permutation(len(train))

    per_step = args.batch * args.accum
    micro, start, losses = 0, time.time(), []
    done = False
    while not done:
        epoch, offset = divmod(pos, len(train))
        idx = order(epoch)[offset:]
        for i in range(0, len(idx), args.batch):
            batch = collate([train[int(j)] for j in idx[i : i + args.batch]], pad)
            m.vlm.train()
            b = {
                k: (
                    {kk: vv.to(m.device, torch.bfloat16) for kk, vv in v.items()}
                    if isinstance(v, dict)
                    else v.to(m.device)
                )
                for k, v in batch.items()
            }
            loss = m.vlm(**b).loss
            (loss / args.accum).backward()
            losses.append(float(loss))
            micro += 1
            if micro % args.accum:
                continue
            optim.step()
            optim.zero_grad()
            free_cached_memory(m.device)
            step += 1
            pos = offset + i + args.batch + epoch * len(train)
            minutes = (time.time() - start) / 60
            done = (
                stop["now"]
                or step >= args.max_steps
                or (args.max_minutes is not None and minutes >= args.max_minutes)
            )
            rec = {"step": step, "loss": float(np.mean(losses)),
                   "minutes": round(past + minutes, 2),
                   "epoch": round(step * per_step / len(train), 3)}  # fmt: skip
            losses = []
            if step % args.eval_every == 0 or (done and not stop["now"]):
                rec |= validate(m, val, val_modes)
                if rec["val/mean"] > best:
                    best = rec["val/mean"]
                    llm.save_pretrained(out / "best")
            if step % args.save_every == 0 or done:
                save_state()
            if step % 10 == 0 or len(rec) > 4:
                write(rec)
            if done:
                break
        else:
            pos = (epoch + 1) * len(train)  # epoch finished; partial accumulation is dropped
    log.close()
    how = "paused (rerun with --resume)" if stop["now"] else "done"
    print(f"{how}: step {step}; val before {before['val/mean']:.3f}, best {best:.3f}; in {out}")


if __name__ == "__main__":
    main()
