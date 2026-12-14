"""LoRA fine-tuning of OpenVLA-7B as one model for both tasks (rovers + Pokémon battles).

``python -m apps.joint.finetune_openvla --config configs/joint_openvla.yaml``

Same recipe as ``apps.robot_grid.vla.finetune_lora`` (LoRA r=32 on all linear layers, loss only
on the answer token and EOS), but the data is the joint ``DecisionRecord`` set (both tasks mixed,
image + action log) and the answer is the option number (``apps.joint.openvla``). Validation
accuracy is over both tasks together; per-task numbers come from ``apps.joint.eval_joint``.

Needs a CUDA GPU (>= ~27 GB bf16, or a 24 GB card with ``use_quantization: true``) and the
OpenVLA weights (~15 GB, set ``openvla.local_files_only: false`` once to download them).
"""

import argparse
from functools import partial

from apps.joint.openvla import JointRecordDataset, OptionTokenMapper
from apps.robot_grid.vla.finetune_lora import finetune
from core.utils.config import load_config


def make_dataset(split: str, processor, mapper, fcfg: dict):
    limit = fcfg.get("max_train_records") if split == "train" else fcfg.get("max_val_records")
    return JointRecordDataset(
        fcfg["data_dir"], split, processor, mapper, fcfg.get("embodiments"), limit
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/joint_openvla.yaml")
    parser.add_argument("--set", nargs="*", default=[])
    parser.add_argument("--allow-non-cuda", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config, args.set)
    adapter = finetune(
        cfg,
        args.allow_non_cuda,
        make_dataset=partial(make_dataset, fcfg=cfg["finetune"]),
        make_mapper=OptionTokenMapper,
    )
    print(f"adapter saved to {adapter}")


if __name__ == "__main__":
    main()
