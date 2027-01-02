"""The LIBERO section and dataset knowledge on the TrainerAI core. No downloads, no simulator."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from apps.libero.knowledge import OBJECT, Step, libero_knowledge, noun, parse_step
from apps.libero.observation import observation, options
from apps.libero.self_context import SelfContext, split_instruction
from core.embodied.context import Event
from core.embodied.knowledge import DatasetKnowledge, Group, knowledge_for

TASK = "turn on the stove and put the moka pot on it"
THEIRS = Path(__file__).resolve().parents[2] / "Poke-Battle-Sim"


def _obs(pos=(0.1, 0, 0.9), width=0.08):
    return {"robot0_eef_pos": np.array(pos, float), "robot0_eef_quat": np.array([1.0, 0, 0, 0]),
            "robot0_gripper_qpos": np.array([width / 2, -width / 2])}  # fmt: skip


def _ctx(events=()):
    c = SelfContext(TASK, _obs())
    for t, kind in enumerate(events):
        c.t = t + 1
        c._event(kind)
    return c


@pytest.mark.parametrize("text, step", [
    ("turn on the stove", Step("turn", "stove")),
    ("close the bottom drawer of the cabinet", Step("close", "cabinet drawer")),
    ("put both moka pots on the stove", Step("move", "moka pot", "on", "stove")),
    ("pick up the book and place it in the back compartment of the caddy",
     Step("move", "book", "in", "caddy compartment")),
    ("pick up the red mug and place it to the right compartment of the caddy",
     Step("move", "red mug", "in", "caddy compartment")),
    ("put the chocolate pudding to the right of the plate",
     Step("move", "chocolate pudding", "beside", "plate")),
    ("put the black bowl at the front on the plate", Step("move", "black bowl", "on", "plate")),
    ("pick up the black bowl between the plate and the ramekin and place it on the plate",
     Step("move", "black bowl", "on", "plate")),
    ("pick the akita black bowl in the top layer of the wooden cabinet and place it on the plate",
     Step("move", "black bowl", "on", "plate")),
    ("pick up the book on the right and place it under the cabinet shelf",
     Step("move", "book", "under", "cabinet shelf")),
    ("push the plate to the front of the stove", Step("push", "plate", "beside", "stove")),
    ("open the middle layer of the drawer", Step("open", "cabinet drawer")),
    ("sing a song", None),
])  # fmt: skip
def test_parse_step(text, step):
    assert parse_step(text) == step


def test_split_names_the_drawer_not_the_first_instruction():
    assert split_instruction("open the top drawer of the cabinet and put the bowl in it")[1] == (
        "put the bowl in the top drawer of the cabinet"
    )
    assert split_instruction("open the top drawer and put the bowl inside")[1] == (
        "put the bowl in the top drawer"
    )


def test_knowledge_is_learned_from_training_instructions():
    k = libero_knowledge()
    assert "can be picked up" in k.text("object", "ketchup")
    assert "holds things inside" in k.text("object", "basket")
    assert "seen in training" in k.text("step", "close the microwave")
    assert "seen in training" not in k.text("step", "put the yellow and white mug in the microwave")
    assert "seen in training" not in k.text("step", "put both moka pots on the stove")
    assert k.text("object", "teapot") == "teapot: unknown"
    assert k.about("object")[0].vector("teapot") == [0.0] * (len(OBJECT) + 1)
    assert noun("right moka pot") == "moka pot"


def test_any_dataset_can_bring_its_own_groups():
    g = Group("speed", "pokemon", ("fast",), {"jolteon": {"fast": 1.0}}.get)
    assert DatasetKnowledge([g]).about("pokemon")[0].vector("jolteon") == [1.0, 1.0]
    assert knowledge_for("a dataset nobody registered").groups == ()
    with pytest.raises(ValueError, match="undeclared"):
        Group("bad", "pokemon", (), lambda s: {"typo": 1.0}).vector("x")


def test_observation_stays_bounded_and_uses_no_simulator_truth():
    c = _ctx()
    for t in range(600):
        c.t = t
        c.memory.add(Event(t, "missed", f"thing {t}"))
    assert len(observation(c, _obs(), 520)) < 110  # arm, objects, steps, 32 facts, 48 groups
    # only the arm's own sensors are needed: no object position, no goal state
    kinds = {t.kind for t in observation(_ctx(["missed"]), _obs(), 520)}
    assert kinds == {"arm", "object", "step", "fact", "event"}


def test_options_offer_letting_go_only_while_holding():
    c = _ctx()
    assert [o.subject for o in options(c)] == [
        "carry on", "start turn on the stove", "start put the moka pot on the stove"]  # fmt: skip
    c.holding = True
    assert "let go" in [o.subject for o in options(c)]


def _small_core(kind: str):
    torch = pytest.importorskip("torch")
    tf = pytest.importorskip("transformers")
    size = dict(vocab_size=300, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                num_key_value_heads=2, max_position_embeddings=1024)  # fmt: skip
    if kind == "qwen":
        lm, width = tf.Qwen2Model(tf.Qwen2Config(hidden_size=896, **size)), 896
    else:
        lm, width = tf.LlamaModel(tf.LlamaConfig(hidden_size=64, **size)), 64
    core = torch.nn.Module()
    core.language_model, core.decision_token = lm, torch.nn.Parameter(torch.randn(1, width))
    core.processor = SimpleNamespace(
        tokenizer=lambda s: {"input_ids": [1, *(b + 4 for b in s.encode())]}
    )
    return core


def _real_core(monkeypatch):
    if not (THEIRS / "openvla" / "modeling_battle.py").exists():
        pytest.skip("Poke-Battle-Sim (phase-2) is not next to this repo")
    pytest.importorskip("torch"), pytest.importorskip("poke_env")
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    monkeypatch.syspath_prepend(str(THEIRS))
    from openvla.modeling_battle import BattlePolicy

    return BattlePolicy.tiny()


@pytest.mark.parametrize("kind", ["small llama", "qwen", "their core"])
def test_libero_section_runs_and_learns_on_the_core(kind, monkeypatch):
    torch = pytest.importorskip("torch")
    from apps.libero.policy import LiberoPolicy

    torch.manual_seed(0)
    core = _real_core(monkeypatch) if kind == "their core" else _small_core(kind)
    before = {k: v.clone() for k, v in core.state_dict().items()}
    p = LiberoPolicy(core, image_width=2176)
    c = _ctx(["grasped", "released", "missed"])
    see, can = observation(c, _obs(), 520), options(c)
    plain = LiberoPolicy(core, DatasetKnowledge(), image_width=2176)
    plain.load_state_dict(p.state_dict(), strict=False)
    scores = p(TASK, see, can, torch.randn(256, 2176))
    assert scores.shape == (len(can),) and torch.isfinite(scores).all()
    # knowledge changes nothing until it is trained
    assert torch.allclose(p(TASK, see, can), plain(TASK, see, can))

    opt = torch.optim.Adam([w for w in p.parameters() if w.requires_grad], 1e-3)
    want = torch.tensor([2])  # "start step 2"
    losses = []
    for _ in range(25):
        loss = torch.nn.functional.cross_entropy(p(TASK, see, can)[None], want)
        opt.zero_grad(), loss.backward(), opt.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0] / 2
    assert p.encoder.facts["group_step_rules"].weight.abs().sum() > 0  # the knowledge is being used
    assert all(torch.equal(before[k], v) for k, v in core.state_dict().items())  # battles unchanged


def test_input_check_picks_few_tasks_and_flags_what_it_does_not_know():
    from apps.libero.verify_inputs import sensor_role, smallest_cover, token_problems
    from core.embodied.tokens import Token

    assert smallest_cover({1: {"a"}, 2: {"a", "b"}, 3: {"c"}}) == [2, 3]
    objects = {"moka_pot_1"}
    assert sensor_role("robot0_eef_pos", objects) == "used"
    assert sensor_role("moka_pot_1_to_robot0_eef_pos", objects) == "forbidden"
    assert sensor_role("robot0_touch", objects) == "UNKNOWN"
    assert len(token_problems([Token("arm", "", {"holding": float("nan"), "typo": 1.0})])) == 2


def test_input_check_notices_an_input_that_is_cut_off():
    torch = pytest.importorskip("torch")
    from apps.libero.policy import LiberoPolicy
    from apps.libero.verify_inputs import inputs_that_do_nothing

    torch.manual_seed(0)
    p = LiberoPolicy(_small_core("small llama"), image_width=8).eval()
    c = _ctx(["grasped", "missed"])
    see, can, patches = observation(c, _obs(), 520), options(c), torch.randn(256, 8)
    assert inputs_that_do_nothing(p, TASK, see, can, patches) == []

    def broken(text, tokens, can, patches):  # loses the camera and the memory's facts
        return p(text, [t for t in tokens if t.kind != "fact"], can, None)

    assert inputs_that_do_nothing(broken, TASK, see, can, patches) == [
        "fact does not reach the model", "camera does not reach the model"]  # fmt: skip
