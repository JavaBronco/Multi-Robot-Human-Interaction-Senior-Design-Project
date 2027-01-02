"""LIBERO's dataset knowledge, read from the instructions of the LIBERO-90 training suite.

"put the ketchup in the top drawer of the cabinet" says ketchup can be picked up and the drawer
holds things. Nothing is typed in per object, so another suite only needs its own instructions:

    python -m apps.libero.knowledge ../LIBERO/libero/libero/bddl_files/libero_90

Uses instructions only: no goal conditions, no object positions, nothing from the tested suite.
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from core.embodied.knowledge import DatasetKnowledge, Group, register_knowledge

FILE = Path(__file__).with_name("dataset_knowledge.json")
OBJECT = ("can_be_picked_up", "holds_things_inside", "holds_things_on_top", "opens_and_closes",
          "turns_on_and_off", "used_as_a_landmark")  # fmt: skip
RELATIONS = {"in": "goes_inside", "on": "goes_on_top", "beside": "goes_beside",
             "under": "goes_under"}  # fmt: skip
STEP = ("needs_a_grasp", "ends_by_letting_go", "opens_something", "closes_something",
        "presses_or_turns", "pushes_without_lifting", *RELATIONS.values(),
        "seen_in_training")  # fmt: skip

_WHERE = r"(?: (?:at|in|on) the (?:front|back|middle|left|right))"
_PLACE = (r"(?P<rel>to the (?:left|right|front) of|to(?= the \w+ compartment)|on the top of"
          r"|on top of|under|in|on) the (?P<target>.+)")  # fmt: skip
# "pick up the bowl [on the stove] and place it on the plate": the bracket says where it is now
_PICK = re.compile(
    r"pick(?: up)? the (?P<obj>.+?)(?: (?:between|next to|from|at|in|on) .+?)?"
    rf" and (?:put|place) it {_PLACE}"
)
_PUT = re.compile(rf"(?P<verb>put|place|stack|push) (?:the )?(?P<obj>.+?{_WHERE}?) {_PLACE}")


@dataclass(frozen=True)
class Step:
    verb: str  # move | push | open | close | turn | lift
    obj: str
    relation: str = ""  # in | on | beside | under
    target: str = ""


def noun(phrase: str) -> str:
    """The object without words that only say which one or where: 'right moka pot' -> 'moka pot'.
    'top drawer of the cabinet' and 'middle layer of the drawer' -> 'cabinet drawer'."""
    phrase = phrase.strip().removeprefix("both ").removeprefix("the ")
    phrase = re.sub(rf"{_WHERE}$", "", phrase)
    if re.fullmatch(r"(?:\w+ )?(?:drawer|layer) of the .*(?:cabinet|drawer)", phrase):
        return "cabinet drawer"
    if m := re.fullmatch(r"(?:\w+ )?compartment of the (\w+)", phrase):
        return f"{m[1]} compartment"
    phrase = re.sub(r"^(?:left|right|middle|front|back|top|bottom) ", "", phrase)
    phrase = phrase.removeprefix("akita ").removeprefix("wooden ")
    return re.sub(r"\bpots\b", "pot", phrase).removesuffix(" box")


def parse_step(text: str) -> Step | None:
    """One single-step instruction as verb, object and place, or None if it is not understood."""
    text = text.strip().lower()
    if m := re.fullmatch(r"(open|close) the (.+)", text):
        return Step(m[1], noun(m[2]))
    if m := re.fullmatch(r"turn (?:on|off) the (.+)", text):
        return Step("turn", noun(m[1]))
    if m := _PICK.fullmatch(text) or _PUT.fullmatch(text):
        rel = m["rel"]
        if "compartment" in m["target"]:
            rel = "in"
        elif rel.startswith("on"):
            rel = "on"
        elif rel.startswith("to"):
            rel = "beside"
        verb = "push" if text.startswith("push") else "move"
        return Step(verb, noun(m["obj"]), rel, noun(m["target"]))
    return None


def learn(instructions: Iterable[str]) -> dict:
    """What a suite's instructions say about its objects, and which steps it practises."""
    from apps.libero.self_context import split_instruction

    objects: dict[str, set[str]] = defaultdict(set)
    practiced, skipped = set(), []
    for text in instructions:
        for part in split_instruction(text):
            s = parse_step(part)
            if s is None:
                skipped.append(part)
                continue
            practiced.add(" ".join(filter(None, (s.verb, s.obj, s.relation, s.target))))
            trait = {"move": OBJECT[0], "turn": OBJECT[4], "open": OBJECT[3], "close": OBJECT[3]}
            if s.verb in trait:
                objects[s.obj].add(trait[s.verb])
            if s.target:
                objects[s.target].add({"in": OBJECT[1], "on": OBJECT[2]}.get(s.relation, OBJECT[5]))
    return {"objects": {k: sorted(v) for k, v in sorted(objects.items())},
            "practiced": sorted(practiced), "not_understood": sorted(set(skipped))}  # fmt: skip


def object_facts(data: dict, name: str) -> dict[str, float] | None:
    name = noun(name)
    known = data["objects"].get(name)
    if known is None:  # "rack" when training only said "wine rack", if that is the only match
        same = [v for k, v in data["objects"].items() if k.endswith(" " + name)]
        known = same[0] if len(same) == 1 else None
    return None if known is None else dict.fromkeys(known, 1.0)


def step_facts(data: dict, text: str, parse=parse_step) -> dict[str, float] | None:
    s = parse(text)
    if s is None:
        return None
    facts = {"open": ["opens_something"], "close": ["closes_something"],
             "turn": ["presses_or_turns"], "lift": ["needs_a_grasp"],  # lift: CALVIN, holds on
             "push": ["pushes_without_lifting", RELATIONS.get(s.relation, "")],
             "move": ["needs_a_grasp", "ends_by_letting_go", RELATIONS.get(s.relation, "")],
             }[s.verb]  # fmt: skip
    same = " ".join(filter(None, (s.verb, s.obj, s.relation, s.target))) in data["practiced"]
    if same and " both " not in text:
        facts = [*facts, "seen_in_training"]  # the wording; perhaps in another scene
    return dict.fromkeys(filter(None, facts), 1.0)


def libero_knowledge(path: Path = FILE) -> DatasetKnowledge:
    data = json.loads(path.read_text(encoding="utf-8"))
    return DatasetKnowledge([
        Group("object_traits", "object", OBJECT, partial(object_facts, data)),
        Group("step_rules", "step", STEP, partial(step_facts, data)),
    ])


register_knowledge("libero", libero_knowledge)


def main() -> None:
    files = sorted(Path(sys.argv[1]).glob("*.bddl"))
    texts = [f.read_text(encoding="utf-8") for f in files]
    texts = [re.search(r"\(:language ([^)]*)", t)[1].strip().lower() for t in texts]
    data = {"source": f"{len(texts)} instructions from {Path(sys.argv[1]).name}", **learn(texts)}
    FILE.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    print(data["source"], "|", len(data["objects"]), "objects |", len(data["practiced"]), "steps")
    print("not understood:", data["not_understood"])


if __name__ == "__main__":
    main()
