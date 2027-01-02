"""Trains the core on practice attempts (``eval_libero --context collect``).

For each recorded decision the core learns to predict: does a step of the task get finished before
the next decision? In a test it then picks the option with the highest prediction. Whether a step is
finished comes from the simulator's goal checks, used here as the training answer only; the core
never sees them. The test's start layouts (trials 0-4) are refused.

    python -m apps.libero.train_core RECORDS --features    # once per folder; needs MiniVLA
    python -m apps.libero.train_core RECORDS --check       # can it learn from these? saves nothing
    python -m apps.libero.train_core RECORDS --out weights/libero_core.pt

``--check`` leaves out one round of start layouts at a time, trains on the rest, and compares its
predictions for the round left out with two simple guesses.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from apps.libero.subsets import TEST_TRIALS
from core.embodied.tokens import Token

EPOCHS, BATCH, RATE, DECAY = 12, 8, 1e-3, 0.05  # set before the first check, not tuned on it
VARIANTS = {  # name: (dataset knowledge, camera, decoder also trained)
    "core": (True, True, False),
    "core, no dataset knowledge": (False, True, False),
    "core, no camera": (True, False, False),
    "core, no camera, no dataset knowledge": (False, False, False),
    "core, decoder also trained": (True, True, True),
}


@dataclass(frozen=True)
class Example:
    text: str
    seen: list[Token]
    options: list[Token]
    pick: int
    finished: bool  # a step was finished before the next decision
    first: bool  # the decision at the start of an attempt
    trial: int
    frame: str  # folder/name of its camera picture


def finished_steps(r: dict) -> list[int]:
    """When each step was finished. Older records lack step 1's time if it was finished last."""
    one = r["step1_done_at"]
    if one is None and r["success"]:
        one = r["steps"]
    return [t for t in (one, r["step2_first_at"]) if t is not None]


def calvin_examples(r: dict, folder: str) -> list[Example]:
    """A CALVIN chain: the step is the current instruction, finished when its task was solved."""
    if r["split"] != "practice":
        raise SystemExit(f"chain {r['chain']} is a test chain: refusing to train on it")
    out, frames = [], iter(r["frames"])
    for s in r["subtasks"]:
        end, ds = s["started_at"] + s["steps"], s["decisions"]
        for i, d in enumerate(ds):
            last = i + 1 == len(ds)
            solved = s["success"] and (last or ds[i + 1]["t"] >= end)
            frame = f"{folder}/{next(frames)}"
            out.append(_example(s["instruction"], d, solved, r["trial"], frame))
    return out


def _example(text: str, d: dict, finished: bool, trial: int, frame: str) -> Example:
    can = [Token("action", n, p) for n, p in zip(d["options"], d["previews"], strict=True)]
    return Example(text, [Token(*s) for s in d["seen"]], can, d["options"].index(d["choice"]),
                   finished, d["why"] == "start", trial, frame)  # fmt: skip


def examples(r: dict, folder: str = "") -> list[Example]:
    from apps.libero.self_context import split_instruction

    if r.get("dataset") == "calvin":
        return calvin_examples(r, folder)
    if r["trial"] < TEST_TRIALS:
        raise SystemExit(f"trial {r['trial']} is a test layout: refusing to train on it")
    out, done, ds = [], finished_steps(r), r["decisions"]
    for i, d in enumerate(ds):
        end = ds[i + 1]["t"] if i + 1 < len(ds) else r["steps"]
        out.append(_example(" and ".join(split_instruction(r["task"])), d,
                            any(d["t"] < t <= end for t in done), r["trial"],
                            f"{folder}/{r['frames'][i]}"))  # fmt: skip
    return out


def load(folders: list[Path]) -> list[Example]:
    out = []
    for f in folders:
        for line in (f / "episodes.jsonl").read_text(encoding="utf-8").splitlines():
            out += examples(json.loads(line), str(f))
    return out


def dataset_of(folders: list[Path]) -> str:
    """The dataset whose knowledge applies. One at a time: each has its own facts."""
    found = set()
    for f in folders:
        with open(f / "episodes.jsonl", encoding="utf-8") as lines:
            found |= {json.loads(line).get("dataset", "libero") for line in lines}
    if len(found) != 1:
        raise SystemExit(f"records of one dataset at a time, please: found {sorted(found)}")
    return found.pop()


def save_features(folders: list[Path]) -> None:
    """Runs MiniVLA's vision encoders once over the saved pictures and keeps the 16 averages the
    core uses (see policy.IMAGE_TOKENS)."""
    import torch
    from PIL import Image

    from apps.libero.core_control import see
    from apps.libero.eval_libero import libero_image, load_libero_vla
    from apps.libero.policy import IMAGE_TOKENS

    vla, device, dtype = load_libero_vla("auto", "float32")
    for f in folders:
        feats = {}
        for p in sorted((f / "frames").glob("*.png")):
            image = libero_image({"agentview_image": np.array(Image.open(p))})
            x = see(vla, device, dtype, image)
            x = torch.nn.functional.adaptive_avg_pool1d(x.T[None], IMAGE_TOKENS)[0].T
            feats[p.name] = x.clone()
        torch.save(feats, f / "features.pt")
        print(f"{len(feats)} pictures encoded in {f}")


def load_features(folders: list[Path]) -> dict:
    import torch

    out = {}
    for f in folders:
        if not (f / "features.pt").exists():
            raise SystemExit(f"{f}/features.pt is missing: run with --features first")
        for k, v in torch.load(f / "features.pt", weights_only=True).items():
            out[f"{f}/{k}"] = v
    return out


def build(knowledge: bool = True, camera: bool = True, decoder: bool = False, seed: int = 0,
          dataset: str = "libero", core: str = "random"):  # fmt: skip
    import torch

    from apps.libero.core_control import CAMERA_WIDTH, load_core
    from apps.libero.policy import LiberoPolicy
    from core.embodied.knowledge import DatasetKnowledge, knowledge_for

    if dataset == "calvin":
        import apps.calvin.knowledge  # noqa: F401  (registers it)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        facts = knowledge_for(dataset) if knowledge else DatasetKnowledge()
        return LiberoPolicy(load_core(core), facts,
                            CAMERA_WIDTH if camera else None, freeze_core=not decoder)  # fmt: skip


def fit(data: list[Example], feats: dict, seed: int = 0, epochs: int = EPOCHS, **parts):
    import torch

    policy = build(seed=seed, **parts).train()
    params = [p for p in policy.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=RATE, weight_decay=DECAY)
    order = np.random.default_rng(seed)
    for _ in range(epochs):
        for i in range(0, len(idx := order.permutation(len(data))), BATCH):
            batch = [data[j] for j in idx[i : i + BATCH]]
            logits = torch.stack([_logit(policy, e, feats) for e in batch])
            y = torch.tensor([float(e.finished) for e in batch])
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
    return policy.eval()


def _logit(policy, e: Example, feats: dict):
    camera = feats[e.frame] if policy.image is not None else None
    return policy(e.text, e.seen, e.options, camera)[e.pick]


def predict(policy, data: list[Example], feats: dict) -> list[float]:
    import torch

    with torch.inference_mode():
        return [float(torch.sigmoid(_logit(policy, e, feats))) for e in data]


def simple_guess(train: list[Example], data: list[Example], by_choice: bool) -> list[float]:
    """How often a step got finished in training; `by_choice`: separately per kind of decision."""

    def key(e):
        return (e.first, e.options[e.pick].subject.split()[0]) if by_choice else 0

    rate = np.mean([e.finished for e in train])
    seen = defaultdict(list)
    for e in train:
        seen[key(e)].append(e.finished)
    return [(sum(seen[key(e)]) + 2 * rate) / (len(seen[key(e)]) + 2) for e in data]


def log_loss(p: list[float], y: list[bool]) -> float:
    return -float(np.mean([math.log(max(q if t else 1 - q, 1e-6))
                           for q, t in zip(p, y, strict=True)]))  # fmt: skip


def ranking(p: list[float], y: list[bool]) -> float:
    """Chance that a decision that finished a step is rated above one that did not (0.5 = coin)."""
    good = [q for q, t in zip(p, y, strict=True) if t]
    bad = [q for q, t in zip(p, y, strict=True) if not t]
    if not good or not bad:
        return float("nan")
    return float(np.mean([(g > b) + 0.5 * (g == b) for g in good for b in bad]))


def _job(args):
    import torch

    torch.set_num_threads(1)
    folders, variant, trial, seed, core = args
    data, dataset = load(folders), dataset_of(folders)
    train = [e for e in data if e.trial != trial]
    test = [e for e in data if e.trial == trial]
    knowledge, camera, decoder = VARIANTS[variant]
    feats = load_features(folders) if camera else {}
    policy = fit(train, feats, seed, knowledge=knowledge, camera=camera, decoder=decoder,
                 dataset=dataset, core=core)  # fmt: skip
    fit_loss = log_loss(predict(policy, train, feats), [e.finished for e in train])
    return variant, trial, predict(policy, test, feats), fit_loss


def check(folders: list[Path], core: str = "random", seeds: int = 3, workers: int = 6) -> dict:
    data = load(folders)
    variants = [v for v, parts in VARIANTS.items()
                if dataset_of(folders) == "libero" or not parts[1]]  # CALVIN: no camera yet
    trials = sorted({e.trial for e in data})
    where = {t: [i for i, e in enumerate(data) if e.trial == t] for t in trials}
    scores = {v: np.zeros(len(data)) for v in variants}
    fits = defaultdict(list)
    for name, by in (("guess: same for all", False), ("guess: per kind of choice", True)):
        scores[name] = np.zeros(len(data))
        for t in trials:
            train = [e for e in data if e.trial != t]
            scores[name][where[t]] = simple_guess(train, [data[i] for i in where[t]], by)
    jobs = [(folders, v, t, s, core) for v in variants for t in trials for s in range(seeds)]
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        for v, t, p, loss in pool.map(_job, jobs):
            scores[v][where[t]] += np.array(p) / seeds
            fits[v].append(loss)
    y = [e.finished for e in data]
    later = [i for i, e in enumerate(data) if not e.first]
    print(f"{len(data)} decisions, {sum(y)} finished a step; {len(later)} after the start, "
          f"{sum(y[i] for i in later)} finished a step. "
          f"{len(trials)} rounds, each left out once.")  # fmt: skip
    print("| | Error (lower is better) | Ranking | Ranking after the start | Error in training |")
    print("|---|---|---|---|---|")
    result = {}
    for name in sorted(scores, key=lambda n: n in VARIANTS):
        p = list(scores[name])
        row = (log_loss(p, y), ranking(p, y), ranking([p[i] for i in later], [y[i] for i in later]))
        fitted = f"{np.mean(fits[name]):.3f}" if name in fits else ""
        print(f"| {name} | " + " | ".join(f"{x:.3f}" for x in row) + f" | {fitted} |")
        result[name] = {"p": p, "error": row[0], "ranking": row[1], "ranking_later": row[2]}
    return result


def save(policy, path: Path, info: dict) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": policy.state_dict(), "info": info}, path)


def load_policy(path: Path, dataset: str | None = None):
    """`dataset`: whose knowledge to use, if not the one it was trained on."""
    import torch

    kept = torch.load(path, weights_only=True, map_location="cpu")
    parts = kept["info"]["parts"]
    policy = build(**parts | ({"dataset": dataset} if dataset else {}))
    policy.load_state_dict(kept["state"])
    return policy.eval()


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("records", type=Path, nargs="+", help="folders written by --context collect")
    what = p.add_mutually_exclusive_group(required=True)
    what.add_argument("--features", action="store_true", help="encode the camera pictures")
    what.add_argument("--check", action="store_true", help="can the core learn from these?")
    what.add_argument("--out", type=Path, help="train on everything and save the weights here")
    p.add_argument("--no-knowledge", action="store_true", help="train without dataset knowledge")
    p.add_argument("--no-camera", action="store_true", help="train without the camera picture")
    p.add_argument("--random-core", action="store_true",
                   help="a random core, to measure what the battle training adds")  # fmt: skip
    args = p.parse_args()
    from apps.libero.core_control import RANDOM, core_name

    core = RANDOM if args.random_core else core_name()
    dataset = dataset_of(args.records)
    if dataset == "calvin" and not args.check and not args.no_camera:
        p.error("the camera is not connected for CALVIN yet: use --no-camera")
    if args.features:
        save_features(args.records)
    elif args.check:
        print(f"core: {core}")
        result = check(args.records, core)
        path = args.records[0] / f"learning_check_{core}.json"
        path.write_text(json.dumps(result), encoding="utf-8")
    else:
        data = load(args.records)
        parts = {"knowledge": not args.no_knowledge, "camera": not args.no_camera, "decoder": False,
                 "dataset": dataset, "core": core}  # fmt: skip
        print(f"core: {core}")
        feats = {} if args.no_camera else load_features(args.records)
        policy = fit(data, feats, **parts)
        save(policy, args.out, {"parts": parts, "decisions": len(data)})
        print(f"trained on {len(data)} decisions; saved {args.out}")


if __name__ == "__main__":
    main()
