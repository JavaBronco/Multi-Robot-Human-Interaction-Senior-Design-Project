"""Train / val / test scenario seeds. Splitting by seed keeps evaluation on unseen maps.

train seeds lie in ``TRAIN_SEED_RANGE`` (where PPO also trained), val in a separate block, and
test starts at ``EVAL_SEED_START`` like every other evaluation in this repo.
"""

from core.interfaces.env_api import EVAL_SEED_START, TRAIN_SEED_RANGE

SPLIT_STARTS = {"train": TRAIN_SEED_RANGE.start, "val": 500_000_000, "test": EVAL_SEED_START}


def split_seeds(split: str, n: int) -> list[int]:
    seeds = list(range(SPLIT_STARTS[split], SPLIT_STARTS[split] + n))
    if split == "train":
        assert seeds[-1] in TRAIN_SEED_RANGE, "too many train seeds"
    else:
        assert not any(s in TRAIN_SEED_RANGE for s in seeds), f"{split} seeds overlap training"
    if split == "val":
        assert seeds[-1] < EVAL_SEED_START, "val seeds overlap test seeds"
    return seeds
