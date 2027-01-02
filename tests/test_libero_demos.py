"""LIBERO demo reader on a tiny hand-made TFRecord. No downloads, no simulator, no model."""

import io
import struct

import numpy as np
import pytest

from apps.libero.demos import SIZE, normalize, read_episodes, split


def _ld(num: int, payload: bytes) -> bytes:
    n, head = len(payload), b""
    while n >= 0x80:
        head += bytes([n & 0x7F | 0x80])
        n >>= 7
    return bytes([num << 3 | 2]) + head + bytes([n]) + payload


def _feature(name: str, kind: int, values: list[bytes]) -> bytes:
    lst = b"".join(_ld(1, v) for v in values)
    return _ld(1, _ld(1, name.encode()) + _ld(2, _ld(kind, lst)))


def _record(actions: np.ndarray, text: str) -> bytes:
    from PIL import Image

    img = np.zeros((256, 256, 3), np.uint8)
    img[:, :128, 0] = 255  # stored frame: left half red
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, "JPEG", quality=95)
    n = len(actions)
    body = _ld(1, _feature("steps/action", 2, [actions.astype("<f4").tobytes()])
               + _feature("steps/observation/image", 1, [buf.getvalue()] * n)
               + _feature("steps/language_instruction", 1, [text.encode()] * n))  # fmt: skip
    return struct.pack("<Q", len(body)) + b"\0" * 4 + body + b"\0" * 4


def test_reads_episodes_actions_and_mirrored_frames(tmp_path):
    a = np.zeros((3, 7))
    a[:, 0], a[:, 6] = [0.1, 0.2, 0.3], [-1, 1, 1]
    (tmp_path / "x.tfrecord-00000-of-00001").write_bytes(_record(a, "one") + _record(a[:2], "two"))
    note = tmp_path / "x.tfrecord-00000-of-00001.metadata"
    note.write_text("left by the downloader", encoding="utf-8")
    eps = read_episodes(tmp_path)
    assert [(e.instruction, len(e)) for e in eps] == [("one", 3), ("two", 2)]
    np.testing.assert_allclose(eps[0].actions[:, 0], [0.1, 0.2, 0.3], atol=1e-6)
    np.testing.assert_array_equal(eps[0].actions[:, 6], [1, 0, 0])  # -1 open -> 1, +1 close -> 0
    img = eps[1].image(1)
    assert img.shape == (SIZE, SIZE, 3)
    assert img[100, 20, 0] < 50 and img[100, 200, 0] > 200  # mirrored back: red on the right


def test_truncated_file_is_an_error(tmp_path):
    (tmp_path / "x.tfrecord").write_bytes(_record(np.zeros((2, 7)), "one")[:-10])
    with pytest.raises(ValueError, match="truncated"):
        read_episodes(tmp_path)


def test_normalize_uses_quantiles_and_leaves_the_gripper():
    stats = {"q01": [-0.5] * 6 + [0], "q99": [0.5] * 6 + [1], "mask": [True] * 6 + [False]}
    got = normalize(np.array([0.5, -0.5, 0, 0.25, 9, -9, 1]), stats)
    np.testing.assert_allclose(got, [1, -1, 0, 0.5, 1, -1, 1], atol=1e-6)


def test_split_holds_out_whole_episodes_of_every_task(tmp_path):
    raw = b"".join(_record(np.zeros((1, 7)), t) for t in "ab" for _ in range(10))
    (tmp_path / "x.tfrecord").write_bytes(raw)
    train, val = split(read_episodes(tmp_path), val_every=5)
    assert len(train) == 16 and sorted(e.instruction for e in val) == ["a", "a", "b", "b"]
