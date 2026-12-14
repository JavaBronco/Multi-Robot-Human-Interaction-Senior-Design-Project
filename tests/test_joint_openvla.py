"""Joint OpenVLA wiring with a fake tokenizer / processor / model: no download, no GPU."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("PIL")

from apps.joint.openvla import (  # noqa: E402
    IGNORE_INDEX,
    MAX_OPTIONS,
    JointOpenVLA,
    JointRecordDataset,
    OptionTokenMapper,
    encode_example,
    format_joint_prompt,
)
from apps.robot_grid.policies.openvla import EMPTY_TOKEN_ID  # noqa: E402
from core.embodied.records import (  # noqa: E402
    DecisionRecord,
    RecordWriter,
    read_records,
    record_observation,
)

VOCAB = 32000
LOG = "Embodiment: pokemon_battle\nTask: Win.\nLegal actions:\n 1. use Tackle\n 2. use Howl\n"


class FakeTokenizer:
    vocab_size, eos_token_id, pad_token_id = VOCAB, 2, 0

    def __call__(self, text, add_special_tokens=True):
        class Out:
            input_ids = [1] + [100 + (ord(c) % 50) for c in text[:20]]

        return Out()


class FakeImageProcessor:
    def __call__(self, img, return_tensors="pt"):
        return {"pixel_values": torch.zeros(1, 3, 224, 224)}


class FakeInputs(dict):
    def to(self, device, dtype=None):
        return self


class FakeProcessor:
    tokenizer, image_processor = FakeTokenizer(), FakeImageProcessor()

    def __call__(self, prompt, image):
        ids = self.tokenizer(prompt).input_ids
        return FakeInputs(input_ids=torch.tensor([ids]), attention_mask=torch.ones(1, len(ids)))


class FakeModel(torch.nn.Module):
    """Logits that favour one chosen option token at the last position."""

    def __init__(self, favour_option: int) -> None:
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))
        self.favour = favour_option
        self.seen_ids = None

    def forward(self, input_ids, attention_mask=None, **_):
        self.seen_ids = input_ids
        logits = torch.zeros(1, input_ids.shape[1], VOCAB)
        logits[0, -1, VOCAB - self.favour] = 10.0

        class Out:
            pass

        out = Out()
        out.logits = logits
        return out


def record(answer=2, n=2, split="test"):
    cands = [{"action": 4 + i, "name": f"option {i + 1}"} for i in range(n)]
    return DecisionRecord(
        "pokemon_battle",
        "ep",
        0,
        split,
        LOG,
        cands,
        answer,
        cands[answer - 1]["action"],
        "npc_ai",
        10,
    )


def test_option_tokens_and_constrained_choice():
    m = OptionTokenMapper(VOCAB)
    assert m.token_for(0) == VOCAB - 1 and m.token_for(MAX_OPTIONS - 1) == VOCAB - MAX_OPTIONS
    assert m.mask(3).tolist()[:4] == [1, 1, 1, 0] and len(m.mask(3)) == MAX_OPTIONS
    scores = np.zeros(MAX_OPTIONS)
    scores[5], scores[1] = 3.0, 1.0  # favourite is option 6, but only 3 are listed
    assert m.choose(scores, 3) == (1, True)
    assert m.choose(scores, 9) == (5, False)
    with pytest.raises(ValueError):
        m.mask(MAX_OPTIONS + 1)


def test_encode_example_supervises_only_the_answer():
    m = OptionTokenMapper(VOCAB)
    ex = encode_example(record(answer=2), None, FakeProcessor(), m)
    ids, labels = ex["input_ids"].tolist(), ex["labels"].tolist()
    assert ids[-3:] == [EMPTY_TOKEN_ID, VOCAB - 2, FakeTokenizer.eos_token_id]
    assert labels[-2:] == ids[-2:] and set(labels[:-2]) == {IGNORE_INDEX}
    assert ex["action"] == 1 and ex["legal_mask"].sum() == 2
    assert format_joint_prompt(LOG).startswith(
        "In: Embodiment"
    ) and "\nOut:" in format_joint_prompt(LOG)


def test_dataset_mixes_tasks_and_filters(tmp_path):
    with RecordWriter(tmp_path) as w:
        w.write(record(split="train"), np.zeros((8, 8, 3), np.uint8))
        r = record(split="train")
        r.embodiment, r.episode_id = "robot_sim3d_team", "ep2"
        w.write(r)
    m = OptionTokenMapper(VOCAB)
    assert len(JointRecordDataset(tmp_path, "train", FakeProcessor(), m)) == 2
    only = JointRecordDataset(tmp_path, "train", FakeProcessor(), m, ["pokemon_battle"])
    assert len(only) == 1 and only[0]["pixel_values"].shape == (3, 224, 224)
    with pytest.raises(ValueError):
        JointRecordDataset(tmp_path, "test", FakeProcessor(), m)


def test_policy_picks_listed_option(tmp_path):
    with RecordWriter(tmp_path) as w:
        w.write(record(n=2))
    obs = record_observation(next(read_records(tmp_path)))
    model = FakeModel(favour_option=2)
    pol = JointOpenVLA(_loaded=(FakeProcessor(), model, "cpu"))
    d = pol.act(obs, np.ones(10))
    assert d.action == 5 and d.info["option"] == 2 and not d.illegal_attempt
    assert int(model.seen_ids[0, -1]) == EMPTY_TOKEN_ID
    pol.model.favour = 7  # favourite not listed -> clamped to a listed option, flagged
    d = pol.act(obs, np.ones(10))
    assert d.action in (4, 5) and d.illegal_attempt
