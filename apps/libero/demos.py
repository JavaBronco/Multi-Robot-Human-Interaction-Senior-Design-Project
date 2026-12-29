"""LIBERO human demonstrations from OpenVLA's RLDS files, read without TensorFlow.

Source: ``openvla/modified_libero_rlds`` on Hugging Face (idle "no-op" frames already removed).
Each TFRecord holds whole episodes. We index where every camera JPEG sits in the files and decode
frames on demand, so nothing is copied and memory use stays small. Frames keep their episode and
time step, which a context module needs.
"""

from __future__ import annotations

import io
import re
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SIZE = 224
TFRECORD = re.compile(r"\.tfrecord(-\d+-of-\d+)?$")


def _varint(b: memoryview, i: int) -> tuple[int, int]:
    x = shift = 0
    while True:
        c = b[i]
        i += 1
        x |= (c & 0x7F) << shift
        if c < 0x80:
            return x, i
        shift += 7


def _fields(b: memoryview, start: int, end: int):
    """(field number, value start, value end) of each length-delimited field in a protobuf message.

    tf.train.Example only nests length-delimited fields down to the value lists, so any other wire
    type at these levels means the file is not what we expect.
    """
    i = start
    while i < end:
        key, i = _varint(b, i)
        if key & 7 != 2:
            raise ValueError(f"unexpected protobuf wire type {key & 7}")
        n, i = _varint(b, i)
        yield key >> 3, i, i + n
        i += n


def parse_example(b: memoryview) -> dict[str, tuple[int, list[tuple[int, int]]]]:
    """tf.train.Example -> {feature: (kind, [(start, end), ...])}. Kinds: 1 bytes, 2 float."""
    out = {}
    for _, fs, fe in _fields(b, 0, len(b)):  # Example.features
        for _, es, ee in _fields(b, fs, fe):  # one map entry
            name, value = "", None
            for num, s, e in _fields(b, es, ee):
                if num == 1:
                    name = bytes(b[s:e]).decode()
                else:
                    value = (s, e)
            if value is None:
                continue
            for kind, s, e in _fields(b, *value):
                out[name] = (kind, [(s2, e2) for _, s2, e2 in _fields(b, s, e)])
    return out


@dataclass(frozen=True)
class Episode:
    path: Path
    instruction: str
    actions: np.ndarray  # (T, 7), gripper already 1 = open, 0 = close
    frames: np.ndarray  # (T, 2) byte offset and length of each camera JPEG in `path`
    states: np.ndarray | None = None  # (T, 8) arm position, rotation vector, two finger positions

    def __len__(self) -> int:
        return len(self.actions)

    def image(self, t: int) -> np.ndarray:
        """Agent-view frame as the LIBERO-90 checkpoint expects it (see `upright`)."""
        from PIL import Image

        off, n = self.frames[t]
        with open(self.path, "rb") as f:
            f.seek(int(off))
            return upright(Image.open(io.BytesIO(f.read(int(n)))))


def upright(img) -> np.ndarray:
    """OpenVLA stored frames rotated by 180 degrees; MiniVLA's LIBERO-90 frames are only flipped
    vertically. The two differ by a left-right mirror, so undo it, then resize as in evaluation."""
    from PIL import Image

    img = img.convert("RGB").transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    return np.array(img.resize((SIZE, SIZE), Image.Resampling.LANCZOS))


def read_episodes(root: str | Path) -> list[Episode]:
    """Every episode under `root` (searched for .tfrecord files), in file order."""
    # the full-name match skips the .metadata / .lock files Hugging Face leaves beside downloads
    files = sorted(p for p in Path(root).rglob("*") if TFRECORD.search(p.name))
    if not files:
        raise FileNotFoundError(f"no .tfrecord files under {root}")
    episodes = []
    for path in files:
        with open(path, "rb") as f:
            while head := f.read(12):  # u64 length + its checksum
                (n,) = struct.unpack("<Q", head[:8])
                base = f.tell()
                raw = f.read(n)
                if len(raw) != n or len(f.read(4)) != 4:
                    raise ValueError(f"{path} is truncated")
                episodes.append(_episode(path, base, memoryview(raw)))
    return episodes


def _episode(path: Path, base: int, b: memoryview) -> Episode:
    ex = parse_example(b)
    kind, spans = ex["steps/action"]
    assert kind == 2
    actions = np.concatenate([np.frombuffer(b[s:e], "<f4") for s, e in spans])
    actions = actions.reshape(-1, 7).copy()
    actions[:, 6] = 1.0 - np.clip(actions[:, 6], 0, 1)  # as Stanford: -1/+1 -> 1 open / 0 close
    frames = np.array([(base + s, e - s) for s, e in ex["steps/observation/image"][1]], np.int64)
    if len(frames) != len(actions):
        raise ValueError(f"{path}: {len(frames)} frames but {len(actions)} actions")
    s, e = ex["steps/language_instruction"][1][0]
    states = None
    if "steps/observation/state" in ex:
        spans = ex["steps/observation/state"][1]
        states = np.concatenate([np.frombuffer(b[i:j], "<f4") for i, j in spans]).reshape(-1, 8)
    return Episode(path, bytes(b[s:e]).decode(), actions, frames, states)


def normalize(actions: np.ndarray, stats: dict) -> np.ndarray:
    """To [-1, 1] with the checkpoint's own q01/q99 (inverse of eval_libero.predict)."""
    lo, hi = np.array(stats["q01"]), np.array(stats["q99"])
    mask = np.array(stats.get("mask", np.ones_like(lo, dtype=bool)))
    return np.where(mask, np.clip(2 * (actions - lo) / (hi - lo + 1e-8) - 1, -1, 1), actions)


def split(episodes: list[Episode], val_every: int = 10) -> tuple[list[Episode], list[Episode]]:
    """Whole episodes per split: within each task, every `val_every`-th one is validation."""
    train, val, seen = [], [], {}
    for ep in episodes:
        k = seen[ep.instruction] = seen.get(ep.instruction, 0) + 1
        (val if k % val_every == 0 else train).append(ep)
    return train, val
