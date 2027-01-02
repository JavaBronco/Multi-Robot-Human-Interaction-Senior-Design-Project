"""Pooled training: one set of weights for the robot arm and Pokemon battles.

    .venv-libero/bin/python -m apps.joint.finetune_pooled --out runs/pooled_lora --max-minutes 60

One LoRA on the Qwen2.5-0.5B language model, on top of the frozen MiniVLA LIBERO-90 checkpoint.
Training alternates battle, arm, battle, arm, ... and every weight update averages over an equal
number of both, so neither task is trained for long without the other. Nothing is switched at test
time: ``eval_libero --adapter <out>/best`` and ``eval_joint`` with ``{"base": "libero90",
"adapter": "<out>/best"}`` use the same weights.

Data: battle decisions of the cartridge AI (data/joint) and human LIBERO-Long demonstrations.
Each task is validated on its own. ``best/`` is only written when neither task is worse than
before training. ``--resume`` and Ctrl+C work as in the other trainers. ``--time-only`` runs
``--max-steps`` steps to measure speed, without validation or a saved state.
"""

import argparse
import json
import signal
import time
from pathlib import Path

import numpy as np

TASKS = ("battle", "arm")


def picks(task: str, step: int, per_task: int, size: int, seed: int) -> list[int]:
    """Which examples of `task` weight update `step` uses. Depends only on the arguments, so a
    resumed run continues in place. Each task has its own epochs: a new shuffle once used up."""
    out = []
    for n in range(step * per_task, (step + 1) * per_task):
        epoch, k = divmod(n, size)
        rng = np.random.default_rng([seed, TASKS.index(task), epoch])
        out.append(int(rng.permutation(size)[k]))
    return out


def gain(now: dict, before: dict) -> float | None:
    """Relative improvement summed over both tasks, or None if either is worse than before.

    The arm is judged by movement error, not loss: the LIBERO-90 checkpoint is so sure of itself
    that loss starts near 8 and falls as soon as it is less sure, without moving any better."""
    arm = (before["arm/error"] - now["arm/error"]) / before["arm/error"]
    battle = (now["battle/agreement"] - before["battle/agreement"]) / before["battle/agreement"]
    return None if arm < 0 or battle < 0 else arm + battle


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--records", default="data/joint")
    p.add_argument("--demos", default="data/libero_rlds/libero_10_no_noops")
    p.add_argument("--out", default="runs/pooled_lora")
    p.add_argument("--device", default="auto")
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--per-task", type=int, default=4, help="examples of each task per update")
    p.add_argument("--max-steps", type=int, default=3000)
    p.add_argument("--max-minutes", type=float, default=None)
    p.add_argument("--val-per-task", type=int, default=100)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--save-every", type=int, default=25)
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

    from apps.joint import minivla as jm
    from apps.joint.finetune_minivla import free_cached_memory
    from apps.libero import finetune as arm
    from apps.libero.demos import read_episodes, split
    from apps.libero.eval_libero import load_libero_vla
    from core.embodied.records import load_image

    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    state_path = out / "state.pt"
    if args.resume != state_path.exists():
        raise SystemExit(f"{state_path}: use --resume if it exists, a new --out otherwise")
    if not args.resume:
        (out / "args.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")

    vla, device, dtype = load_libero_vla(args.device, "float32")
    vla.requires_grad_(False)
    llm = get_peft_model(
        vla.llm_backbone.llm,
        LoraConfig(r=args.rank, lora_alpha=min(args.rank, 16), lora_dropout=0.0,
                   target_modules="all-linear", init_lora_weights="gaussian"),
    )  # fmt: skip
    vla.llm_backbone.llm = llm
    vla.to(device, dtype=dtype)
    tok = vla.llm_backbone.tokenizer
    letters = list(jm.OPTION_SEEDS)
    transform = vla.vision_backbone.get_image_transform()
    m = jm.MiniVLA(vla, tok, transform, device, tok.convert_tokens_to_ids(letters), letters, dtype)

    train_eps, val_eps = split(read_episodes(args.demos))
    battles = {"embodiments": ["pokemon_battle"], "seed": args.seed}
    train = {"battle": jm.MiniVLADataset(m, args.records, "train", **battles),
             "arm": arm.LiberoDemos(vla, train_eps)}  # fmt: skip
    val = {"battle": jm.MiniVLADataset(m, args.records, "val", **battles),
           "arm": arm.LiberoDemos(vla, val_eps)}  # fmt: skip
    rng = np.random.default_rng(args.seed)
    chosen = {t: rng.permutation(len(val[t]))[: args.val_per_task] for t in TASKS}
    print({t: f"train {len(train[t])}, val {len(chosen[t])} of {len(val[t])}" for t in TASKS},
          device, dtype, flush=True)  # fmt: skip
    params = [q for q in vla.parameters() if q.requires_grad]
    optim = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    ids = vla.action_tokenizer.action_token_begin_idx, vla.action_tokenizer.action_token_end_idx

    def batch(task: str, ds, i: int) -> dict:
        if task == "arm":
            return arm.collate([ds[int(i)]], tok.pad_token_id, device, dtype)
        b = jm.collate([ds[int(i)]], tok.pad_token_id)
        return {k: {kk: x.to(device, dtype) for kk, x in v.items()} if isinstance(v, dict)
                else v.to(device) for k, v in b.items()}  # fmt: skip

    def validate() -> dict:
        vla.eval()
        losses, errors, hit, n, right = [], [], 0, 0, 0
        with torch.no_grad():
            for i in chosen["arm"]:
                b = batch("arm", val["arm"], i)
                o = vla(**b)
                h, k = arm.action_hits(o.logits, b["labels"], ids)
                losses.append(float(o.loss))
                gold = b["labels"][0, 1:]
                at = (gold > ids[0]) & (gold < ids[1])
                pred = o.logits[0, -len(gold) - 1 : -1].argmax(-1)
                a, g = (vla.action_tokenizer.decode_token_ids_to_actions(x[at].cpu().numpy())
                        for x in (pred, gold))  # fmt: skip
                errors.append(np.abs(a - g)[:6].mean())  # movement only, in normalized units
                hit, n = hit + h, n + k
        for j, i in enumerate(chosen["battle"]):
            if j % 8 == 0:
                free_cached_memory(device)
            r = val["battle"].records[int(i)]
            scores = jm.option_scores(m, r.action_log, load_image(args.records, r))
            right += jm.choose(scores, len(r.candidates))[0] + 1 == r.answer
        return {"arm/loss": float(np.mean(losses)), "arm/error": float(np.mean(errors)),
                "arm/token_acc": hit / n,
                "battle/agreement": right / len(chosen["battle"])}  # fmt: skip

    log = open(out / "train_log.jsonl", "a", encoding="utf-8")  # noqa: SIM115

    def write(rec: dict) -> None:
        print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()

    step, past, best, before = 0, 0.0, 0.0, None
    if args.resume:
        st = torch.load(state_path, map_location="cpu", weights_only=False)
        set_peft_model_state_dict(llm, st["lora"])
        optim.load_state_dict(st["optim"])
        step, past, best, before = st["step"], st["minutes"], st["best"], st["before"]
    elif not args.time_only:
        before = validate()
        write({"step": 0, **before})

    stop = {"now": False}
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.update(now=True))

    start, times = time.time(), {t: [] for t in TASKS}
    done = step >= args.max_steps
    while not done:
        todo = {t: picks(t, step, args.per_task, len(train[t]), args.seed) for t in TASKS}
        total = dict.fromkeys(TASKS, 0.0)
        vla.train()
        for k in range(args.per_task):
            for t in TASKS:  # battle, arm, battle, arm, ...
                t0 = time.time()
                loss = vla(**batch(t, train[t], todo[t][k])).loss
                (loss / (args.per_task * len(TASKS))).backward()
                total[t] += float(loss) / args.per_task
                times[t].append(time.time() - t0)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optim.step()
        optim.zero_grad()
        free_cached_memory(device)
        step += 1
        minutes = (time.time() - start) / 60
        over = args.max_minutes is not None and minutes >= args.max_minutes
        done = stop["now"] or step >= args.max_steps or over
        rec = {"step": step, "minutes": round(past + minutes, 2),
               **{f"{t}/train_loss": round(v, 4) for t, v in total.items()}}  # fmt: skip
        checked = not args.time_only and (
            step % args.eval_every == 0 or (done and not stop["now"])
        )
        if checked:
            now = validate()
            rec |= now
            g = gain(now, before)
            if g is not None and g > best:
                best = g
                llm.save_pretrained(out / "best")
        if not args.time_only and (step % args.save_every == 0 or done):
            llm.save_pretrained(out / "adapter")
            torch.save({"lora": get_peft_model_state_dict(llm), "optim": optim.state_dict(),
                        "step": step, "minutes": past + (time.time() - start) / 60, "best": best,
                        "before": before}, state_path)  # fmt: skip
        if args.time_only or checked or step % 10 == 0 or done:
            write(rec)
    log.close()
    if args.time_only:
        s = {t: float(np.median(v[2 * args.per_task :] or v)) for t, v in times.items()}
        per_step = args.per_task * sum(s.values())
        mem = torch.mps.driver_allocated_memory() / 1e9 if device == "mps" else float("nan")
        print(f"TIMING seconds per example {s}; {per_step:.1f} s per update, "
              f"{3600 / per_step:.0f} updates per hour, {mem:.1f} GB on the GPU")  # fmt: skip


if __name__ == "__main__":
    main()
