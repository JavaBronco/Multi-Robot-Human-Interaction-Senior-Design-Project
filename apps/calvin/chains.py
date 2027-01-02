"""CALVIN's test: 1,000 chains of five instructions, each from a fixed start scene.

``chains.json`` holds the official chains and start scenes, in the official order, made by CALVIN's
own generator, plus practice chains that are not in the test. It is stored because the generator
needs packages that no longer install (pyhash) and starts one process per CPU core.

    python -m apps.calvin.chains ../calvin      # writes the file again; the result must not change
"""

from __future__ import annotations

import contextlib
import json
import sys
import types
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

FILE = Path(__file__).with_name("chains.json")
TEST, PRACTICE = "test", "practice"
N_TEST, N_PRACTICE = 1000, 300
PRACTICE_SEED = 100_000  # the official chains use seeds 0 to about 300
ROUNDS = 5  # practice chains are split into this many groups, for apps.libero.train_core --check

# the arm's neutral pose at the start of every chain (calvin_agent/evaluation/utils.py)
ROBOT_START = np.array([
    0.02586889, -0.2313129, 0.5712808, 3.09045411, -0.02908596, 1.50013585, 0.07999963,
    -1.21779124, 1.03987629, 2.11978254, -2.34205014, -0.87015899, 1.64119093, 0.55344928, 1.0,
])  # fmt: skip


@dataclass(frozen=True)
class Chain:
    split: str
    index: int
    scene: tuple[float, ...]  # CALVIN's 24 scene numbers: door, drawer, lights, three blocks
    tasks: tuple[str, ...]


@lru_cache
def _data() -> dict:
    return json.loads(FILE.read_text(encoding="utf-8"))


def chains(split: str) -> list[Chain]:
    d = _data()
    return [Chain(split, i, tuple(d["scenes"][s]), tuple(d["tasks"][t] for t in ts))
            for i, (s, ts) in enumerate(d[split])]  # fmt: skip


def instruction(task: str) -> str:
    """The one sentence CALVIN's test uses for this task."""
    return _data()["instructions"][task]


# ------------------------------------------------------------------ making the file


def fnv1(text: str) -> int:
    """pyhash.fnv1_32() as CALVIN calls it."""
    h = 0
    for b in text.encode():
        h = (h * 0x01000193) & 0xFFFFFFFF ^ b
    return h


@contextlib.contextmanager
def temp_seed(seed: int):
    state = np.random.get_state()
    np.random.seed(seed)
    try:
        yield
    finally:
        np.random.set_state(state)


def start_scene(state: dict, variant: int = 0) -> list[float]:
    """calvin_agent's get_env_state_for_initial_condition, without pyhash. `variant` > 0 gives the
    blocks other positions and angles, for practice."""
    turn = (np.pi / 2 - np.pi / 8, np.pi / 2 + np.pi / 8)
    shelf = {"slider_left": [-2.40851662e-01, 9.24044687e-02, 4.60990009e-01],
             "slider_right": [7.03416330e-02, 9.24044687e-02, 4.60990009e-01]}  # fmt: skip
    table = [np.array([5.00000896e-02, -1.20000177e-01, 4.59990009e-01]),
             np.array([2.29995412e-01, -1.19995140e-01, 4.59990010e-01])]  # fmt: skip
    with temp_seed((fnv1(str(state.values())) + variant) % 2**32):
        np.random.shuffle(table)
        s = np.zeros(24)
        s[0] = 0.28 * (state["slider"] == "left")
        s[1] = 0.22 * (state["drawer"] == "open")
        s[3] = 0.088 * (state["lightbulb"] == 1)
        s[4], s[5] = state["lightbulb"], state["led"]
        spots = {"red_block": table[0],
                 "blue_block": table[state["red_block"] == "table"],
                 "pink_block": table[1]}  # fmt: skip
        for i, (block, spot) in enumerate(spots.items()):
            at = 6 + 6 * i
            s[at : at + 3] = shelf.get(state[block], spot)
            s[at + 5] = np.random.uniform(*turn)
    return s.tolist()


def load_generator(calvin: Path):
    """CALVIN's own multistep_sequences.py, with the one helper it needs and without processes."""
    name = "calvin_agent.evaluation.utils"
    helper = types.ModuleType(name)
    helper.temp_seed = temp_seed
    parents = {n: types.ModuleType(n) for n in ("calvin_agent", "calvin_agent.evaluation")}
    file = calvin / "calvin_models/calvin_agent/evaluation/multistep_sequences.py"
    module = types.ModuleType("calvin_sequences")
    before = {n: sys.modules.get(n) for n in (*parents, name)}
    sys.modules.update(parents | {name: helper})
    try:
        exec(compile(file.read_text(encoding="utf-8"), str(file), "exec"), module.__dict__)
    finally:
        for n, m in before.items():
            sys.modules.pop(n) if m is None else sys.modules.__setitem__(n, m)

    class InThisProcess:
        """Their workers reseed numpy; in a process of their own that stays there."""

        def __init__(self, max_workers=None):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def map(self, f, jobs):
            with temp_seed(0):
                return [f(j) for j in jobs]

    module.ProcessPoolExecutor = InThisProcess
    return module


def make(calvin: Path) -> dict:
    import yaml

    gen = load_generator(calvin)
    notes = calvin / "calvin_models/conf/annotations/new_playtable_validation.yaml"
    said = yaml.safe_load(notes.read_text(encoding="utf-8"))
    tasks, scenes, where = list(gen.tasks), [], {}

    def add(state: dict, seq, variant: int = 0) -> list:
        key = (*state.values(), variant)
        if key not in where:
            where[key] = len(scenes)
            scenes.append(start_scene(state, variant))
        return [where[key], [tasks.index(t) for t in seq]]

    official = gen.get_sequences(N_TEST)
    test = [add(s, seq) for s, seq in official]
    used = {(tuple(s.values()), tuple(seq)) for s, seq in official}
    states = list({tuple(s.values()): s for s, _ in official}.values())
    practice, i = [], 0
    while len(practice) < N_PRACTICE:
        state = states[i % len(states)]
        with temp_seed(0):
            [seq] = gen.get_sequences_for_state2((state, 1, PRACTICE_SEED + i))
        i += 1
        if (tuple(state.values()), tuple(seq.tolist())) not in used:
            practice.append(add(state, seq.tolist(), variant=i))
    return {"source": "github.com/mees/calvin (MIT), get_sequences(1000)", "tasks": tasks,
            "instructions": {t: said[t][0] for t in tasks}, "scenes": scenes,
            TEST: test, PRACTICE: practice}  # fmt: skip


def main() -> None:
    data = make(Path(sys.argv[1]))
    rows = {k: json.dumps(v) for k, v in data.items()}
    rows["scenes"] = "[\n" + ",\n".join(json.dumps(s) for s in data["scenes"]) + "]"
    lines = [f"{json.dumps(k)}: {v}" for k, v in rows.items()]
    FILE.write_text("{" + ",\n".join(lines) + "}\n", encoding="utf-8")
    print(f"{len(data[TEST])} test chains, {len(data[PRACTICE])} practice chains, "
          f"{len(data['scenes'])} start scenes")  # fmt: skip


if __name__ == "__main__":
    main()
