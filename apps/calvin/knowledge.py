"""CALVIN's dataset knowledge: the same kinds of fact as LIBERO's, read from CALVIN's own training
instructions. The groups and fields are LIBERO's, so a core trained on one can be loaded for the
other.

    python -m apps.calvin.knowledge ../calvin/calvin_models/conf/annotations/new_playtable.yaml

Uses the training sentences only, not the test's sentences, goal checks or block positions.
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from collections.abc import Iterable
from functools import partial
from pathlib import Path

from apps.libero.knowledge import OBJECT, STEP, Step, object_facts, step_facts
from core.embodied.knowledge import DatasetKnowledge, Group, register_knowledge

FILE = Path(__file__).with_name("dataset_knowledge.json")
_BLOCK = r"(?:(?P<color>red|blue|pink) )?(?:blocks?|object)"
_HOLDERS = dict.fromkeys(("sliding cabinet", "cabinet", "slider", "shelf"), "sliding cabinet")
_HOLDERS["drawer"] = "drawer"


def parse_step(text: str) -> Step | None:
    """One CALVIN instruction as verb, object and place, or None if it is not understood."""
    t = re.sub(r"[,.]", "", text.strip().lower())
    if re.search(r"\b(?:switch|button|light|lamp|led|bulb|lightbulb)\b", t):
        return Step("turn", "led" if re.search(r"\b(?:button|led|green)\b", t) else "light bulb")
    if re.search(r"\bdoor\b", t) and re.search(r"\b(?:left|right)\b", t):
        return Step("push", "sliding door")
    block = re.search(rf"\b{_BLOCK}\b", t)
    if not block:
        if re.search(r"\b(?:open|pull)\b", t) and "drawer" in t:
            return Step("open", "drawer")
        if re.search(r"\b(?:close|push)\b", t) and "drawer" in t:
            return Step("close", "drawer")
        if m := re.fullmatch(r"(?:place|put it) in (?:the )?(slider|drawer)", t):
            return Step("move", "block", "in", _HOLDERS[m[1]])
        return None
    obj = f"{block['color']} block" if block["color"] else "block"
    held = re.search(r"\b(sliding cabinet|cabinet|slider|shelf|drawer)\b", t)
    if re.search(r"\b(?:unstack|collapse|remove|take off)\b", t):
        return Step("lift", obj)
    if re.search(r"\bstack\b|\bon top of\b", t):
        return Step("move", obj, "on", "block")
    if re.search(r"\b(?:rotate|turn)\b", t):
        return Step("lift", obj)
    if re.search(r"\b(?:push|slide|sweep)\b", t):
        return Step("push", obj, *(("in", "drawer") if held else ()))
    if re.search(r"\b(?:place|put|store)\b", t) and held:
        return Step("move", obj, "in", _HOLDERS[held[1]])
    if re.search(r"\b(?:lift|pick|grasp|take)\b", t):
        return Step("lift", obj)
    return None


def is_placing(text: str) -> bool:
    """Steps that start with the block already in the gripper."""
    s = parse_step(text)
    return s is not None and s.verb == "move"


def is_grasping(text: str) -> bool:
    s = parse_step(text)
    return s is not None and s.verb == "lift"


def key(s: Step) -> str:
    return " ".join(filter(None, (s.verb, s.obj, s.relation, s.target)))


def learn(instructions: Iterable[str]) -> dict:
    """What the instructions say about CALVIN's objects, and which steps were practised."""
    objects: dict[str, set[str]] = defaultdict(set)
    practiced, skipped = set(), set()
    trait = {"move": OBJECT[0], "lift": OBJECT[0], "turn": OBJECT[4],
             "open": OBJECT[3], "close": OBJECT[3]}  # fmt: skip
    for text in instructions:
        s = parse_step(text)
        if s is None:
            skipped.add(text)
            continue
        practiced.add(key(s))
        if s.obj == "sliding door":  # pushed left or right rather than "opened"
            objects[s.obj].add(OBJECT[3])
        if s.verb in trait:
            objects[s.obj].add(trait[s.verb])
        if s.target:
            objects[s.target].add({"in": OBJECT[1], "on": OBJECT[2]}[s.relation])
    return {"objects": {k: sorted(v) for k, v in sorted(objects.items())},
            "practiced": sorted(practiced), "not_understood": sorted(skipped)}  # fmt: skip


def calvin_knowledge(path: Path = FILE) -> DatasetKnowledge:
    data = json.loads(path.read_text(encoding="utf-8"))
    return DatasetKnowledge([
        Group("object_traits", "object", OBJECT, partial(object_facts, data)),
        Group("step_rules", "step", STEP, partial(step_facts, data, parse=parse_step)),
    ])


register_knowledge("calvin", calvin_knowledge)


def main() -> None:
    import yaml

    said = yaml.safe_load(Path(sys.argv[1]).read_text(encoding="utf-8"))
    texts = [t for ts in said.values() for t in ts]
    data = {"source": f"{len(texts)} training instructions of CALVIN", **learn(texts)}
    FILE.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    print(data["source"], "|", data["objects"], "|", data["practiced"])
    print("not understood:", data["not_understood"])


if __name__ == "__main__":
    main()
