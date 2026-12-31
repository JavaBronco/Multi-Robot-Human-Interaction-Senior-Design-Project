"""Gets LIBERO's simulator ready on macOS, Windows or Linux. Call ``prepare()`` before importing it.

    python -m apps.libero.simulator        # checks this computer: packages, GPU, camera, model

Handles what otherwise stops a first run:
- LIBERO asks a yes/no question on its first import; its path file is written here instead, and
  rewritten if it came from another computer.
- robosuite 1.4.1 on Windows asks for a Linux-only graphics mode and expects mujoco.dll in its own
  folder. The mode is switched to the normal window system and the file copied from ``mujoco``.
"""

from __future__ import annotations

import importlib.util
import os
import platform
import shutil
import sys
import types
from pathlib import Path

SIBLING = Path(__file__).resolve().parents[3] / "LIBERO"


def package_dir(name: str) -> Path:
    spec = importlib.util.find_spec(name)
    if spec is None or not spec.submodule_search_locations:
        raise ModuleNotFoundError(f"{name} is not installed (see docs/libero_setup.md)")
    return Path(list(spec.submodule_search_locations)[0])


def write_config(folder: Path, root: Path) -> None:
    """LIBERO's own default paths, for `root` on this computer."""
    import yaml

    file = folder / "config.yaml"
    if file.exists():
        old = yaml.safe_load(file.read_text(encoding="utf-8")) or {}
        if Path(old.get("benchmark_root", "")) == root and root.exists():
            return
    paths = {"benchmark_root": root, "bddl_files": root / "bddl_files",
             "init_states": root / "init_files", "datasets": root.parent / "datasets",
             "assets": root / "assets"}  # fmt: skip
    folder.mkdir(parents=True, exist_ok=True)
    # ASCII with escapes: LIBERO reads this file back with the system's own encoding
    file.write_text(yaml.safe_dump({k: str(v) for k, v in paths.items()}), encoding="ascii")


def fix_robosuite_on_windows() -> None:
    if platform.system() != "Windows":
        return
    if "robosuite.macros" in sys.modules:
        raise RuntimeError("call prepare() before anything imports robosuite")
    settings = types.ModuleType("robosuite.macros_private")  # robosuite's own override hook
    settings.MUJOCO_GPU_RENDERING = False  # True forces MUJOCO_GL=egl, which Windows rejects
    sys.modules["robosuite.macros_private"] = settings
    if os.environ.get("MUJOCO_GL", "").lower() in ("egl", "osmesa", "glx"):
        del os.environ["MUJOCO_GL"]
    target = package_dir("robosuite") / "utils" / "mujoco.dll"
    if not target.exists():
        shutil.copyfile(package_dir("mujoco") / "mujoco.dll", target)


def prepare() -> None:
    if importlib.util.find_spec("libero") is None and SIBLING.exists():
        sys.path.append(str(SIBLING))
    folder = os.environ.setdefault(
        "LIBERO_CONFIG_PATH", str(Path(sys.prefix).resolve() / "libero_config")
    )
    write_config(Path(folder), package_dir("libero").resolve() / "libero")
    fix_robosuite_on_windows()


def main() -> None:
    import numpy as np
    import torch

    from apps.joint.minivla import resolve_device
    from apps.libero.eval_libero import CHECKPOINT, REPO, libero_image

    device = resolve_device("auto")
    name = torch.cuda.get_device_name(0) if device.startswith("cuda") else device
    print(f"{platform.system()} | Python {platform.python_version()} | torch {torch.__version__}")
    print(f"model will run on: {name}")
    if device.startswith("cuda"):
        torch.zeros(1, device=device).add_(1)  # fails here if this torch does not support the GPU
        print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    elif device == "cpu":
        print("WARNING: no GPU found; a test run would be very slow")

    prepare()
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    suite = benchmark.get_benchmark_dict()["libero_10"]()
    task = suite.get_task(2)
    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=224, camera_widths=224)
    env.seed(0)
    env.reset()
    frame = libero_image(env.set_init_state(suite.get_task_init_states(2)[0]))
    env.close()
    if np.std(frame) < 5:
        raise SystemExit("the camera image is blank: graphics are not working")
    print(f"simulator and camera work: {task.language!r}")

    from huggingface_hub import try_to_load_from_cache

    files = (CHECKPOINT, "config.json", "dataset_statistics.json")
    missing = [f for f in files if not isinstance(try_to_load_from_cache(REPO, f), str)]
    print("MiniVLA weights: " + (f"MISSING {missing}" if missing else "found"))


if __name__ == "__main__":
    main()
