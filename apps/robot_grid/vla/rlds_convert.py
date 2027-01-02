"""Convert demo shards to the per-episode ``.npy`` layout used by the RLDS dataset builder.

``python -m apps.robot_grid.vla.rlds_convert --data data/robot_vla_demos --out data/robot_vla_rlds``

Each episode becomes ``<out>/<split>/episode_<i>.npy``: a list of step dicts in the format of
kpertsch/rlds_dataset_builder's example (``observation.image``, ``observation.state``,
``action``, ``language_instruction``, ``is_first``/``is_last``/``is_terminal``, ``reward``).
Build the TFDS dataset with that repo, then register it in OpenVLA's
``prismatic/vla/datasets/rlds/oxe/configs.py`` and ``transforms.py``.

Actions are stored as ONE value per step: ``action_to_bin_center(a)``, which OpenVLA's
``ActionTokenizer`` maps to exactly our reserved token for action ``a``. Configure the dataset
with no action normalization (otherwise q01/q99 rescaling moves values across bins).

Our own ``finetune_lora.py`` reads the shards directly and does not need this conversion.
"""

import argparse
from pathlib import Path

import numpy as np

from apps.robot_grid.action_mapping import action_to_bin_center
from apps.robot_grid.vla.demos import load_split


def convert(data_dir: Path, out_dir: Path, splits: tuple[str, ...] = ("train", "val")) -> int:
    n = 0
    for split in splits:
        data = load_split(data_dir, split)
        (out_dir / split).mkdir(parents=True, exist_ok=True)
        for ep in np.unique(data["episode"]):
            idx = np.flatnonzero(data["episode"] == ep)
            steps = []
            for j, i in enumerate(idx):
                last = j == len(idx) - 1
                steps.append(
                    {
                        "observation": {
                            "image": data["images"][i],
                            "state": data["status"][i].astype(np.float32),
                        },
                        "action": np.array(
                            [action_to_bin_center(int(data["actions"][i]))], dtype=np.float32
                        ),
                        "discrete_action": int(data["actions"][i]),
                        "legal_mask": data["legal_masks"][i],
                        "language_instruction": str(data["instructions"][i]),
                        "reward": float(last),
                        "discount": 1.0,
                        "is_first": j == 0,
                        "is_last": last,
                        "is_terminal": last,
                    }
                )
            np.save(out_dir / split / f"episode_{int(ep)}.npy", steps, allow_pickle=True)
            n += 1
    return n


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/robot_vla_demos"))
    parser.add_argument("--out", type=Path, default=Path("data/robot_vla_rlds"))
    args = parser.parse_args()
    print(f"wrote {convert(args.data, args.out)} episodes to {args.out}")


if __name__ == "__main__":
    main()
