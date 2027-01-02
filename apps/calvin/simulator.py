"""CALVIN's simulator on macOS, Windows or Linux, with its readings in LIBERO's layout.

    python -m apps.calvin.simulator       # checks this computer: packages, physics, both cameras

- Uses scene D and the official test settings straight from the ``calvin`` folder's own config
  files, so the 166-517 GB dataset is not needed.
- Draws on the CPU. CALVIN normally uses EGL, which Windows and macOS do not have; the picture is
  the same scene with slightly different textures (CALVIN's own FAQ).
- Draws only when a picture is asked for; the physics are the same either way.
"""

from __future__ import annotations

import contextlib
import io
import platform
import sys
import time
import warnings
from pathlib import Path

import numpy as np

from apps.calvin.chains import ROBOT_START

SIBLING = Path(__file__).resolve().parents[3] / "calvin"
MAX_POS, MAX_TURN = 0.02, 0.05  # CALVIN's largest move per command (m, rad), 30 per second
HAND_POS, HAND_TURN = 0.05, 0.5  # LIBERO's, which apps.libero.self_context uses


def env_config(calvin: Path):
    """The settings of CALVIN's validation set, without the touch sensor."""
    from omegaconf import OmegaConf

    conf = calvin / "calvin_env" / "conf"

    def read(name: str):
        return OmegaConf.load(conf / f"{name}.yaml")

    robot = OmegaConf.merge(read("robot/panda"), read("robot/panda_longer_finger"))
    robot.pop("defaults")
    cameras = {c: read(f"cameras/cameras/{c}") for c in ("static", "gripper")}
    cfg = OmegaConf.create({"data_path": "data", "use_vr": False, "cameras": cameras,
                            "scene": read("scene/calvin_scene_D"), "robot": robot,
                            "env": read("env/play_table_env")})  # fmt: skip
    OmegaConf.resolve(cfg)
    return cfg


def add_paths(calvin: Path) -> None:
    if not (calvin / "calvin_env" / "calvin_env").exists():
        raise SystemExit(f"CALVIN is missing or was cloned without --recurse-submodules: {calvin}")
    path = str(calvin / "calvin_env")
    if path not in sys.path:
        sys.path.append(path)


class Readings(dict):
    """The arm's readings; a camera picture is drawn when it is first looked at."""

    def __init__(self, sim: CalvinSim, values: dict):
        super().__init__(values)
        self.sim, self.at = sim, sim.steps

    def __missing__(self, key: str):
        if key not in ("agentview_image", "wrist_image"):
            raise KeyError(key)
        if self.at != self.sim.steps:
            raise RuntimeError("the simulator has moved on since this reading")
        if key == "agentview_image":  # upside down, as LIBERO draws it, so the same code reads it
            self[key] = np.flipud(self.sim.picture("static")).copy()
        else:
            self[key] = self.sim.picture("gripper")
        return self[key]


class CalvinSim:
    def __init__(self, calvin: Path = SIBLING):
        add_paths(calvin)
        warnings.filterwarnings("ignore", message="(?s).*Hydra 1.4")
        import hydra
        import pybullet
        from omegaconf import OmegaConf

        self.p = pybullet
        with contextlib.redirect_stdout(io.StringIO()):
            self.env = hydra.utils.instantiate(
                env_config(calvin).env, show_gui=False, use_egl=False, use_scene_info=True
            )
        rules = calvin / "calvin_models/conf/callbacks/rollout/tasks/new_playtable_tasks.yaml"
        self.checks = hydra.utils.instantiate(OmegaConf.load(rules))
        self.steps = 0

    def reset(self, scene) -> Readings:
        env = self.env
        env.scene.reset(np.array(scene, float))
        env.robot.reset(ROBOT_START.copy())
        self.p.stepSimulation(physicsClientId=env.cid)
        self.steps += 1
        return self.readings()

    def readings(self) -> Readings:
        r, _ = self.env.robot.get_observation()
        return Readings(self, {
            "robot0_eef_pos": r[:3].copy(),
            "robot0_eef_quat": np.array(self.p.getQuaternionFromEuler(r[3:6])),
            "robot0_gripper_qpos": np.array([r[6] / 2, -r[6] / 2]),
            "robot_obs": r.copy(),
        })  # fmt: skip

    def picture(self, camera: str) -> np.ndarray:
        [cam] = [c for c in self.env.cameras if c.name == camera]
        return np.ascontiguousarray(cam.render()[0][..., :3], dtype=np.uint8)

    def info(self) -> dict:
        """Everything about the scene. For the goal checks only; the model must not see it."""
        return self.env.get_info()

    def solved(self, task: str, start: dict) -> bool:
        return bool(self.checks.get_task_info_for_set(start, self.info(), {task}))

    def step(self, action) -> Readings:
        """CALVIN's own step: six relative movements (1 = 2 cm or 0.05 rad), gripper 1 = open."""
        a = np.array(action, float)
        a[6] = 1.0 if a[6] > 0 else -1.0
        self.env.robot.apply_action(a)
        for _ in range(self.env.action_repeat):
            self.p.stepSimulation(physicsClientId=self.env.cid)
        self.env.scene.step()
        self.steps += 1
        return self.readings()

    def move_hand(self, action) -> Readings:
        """One command in LIBERO's units (gripper 1 = closed), measured from where the hand is now
        and not from CALVIN's running target, which can be elsewhere when the arm was blocked."""
        r = self.env.robot
        now, _ = r.get_observation()
        r.target_pos, r.target_orn = now[:3].copy(), now[3:6].copy()
        a = np.array(action, float)
        turn = turn_in_euler(self.p, now[3:6], a[3:6] * HAND_TURN)
        move = np.concatenate([a[:3] * HAND_POS / MAX_POS, turn / MAX_TURN])
        return self.step([*np.clip(move, -1, 1), -a[6]])

    def close(self) -> None:
        with contextlib.redirect_stdout(io.StringIO()):
            self.env.close()
        self.env.close = lambda: None  # it closes itself once more when deleted


def turn_in_euler(p, euler, rotation) -> np.ndarray:
    """The change in euler angles that turns the hand by a rotation vector (world axes)."""
    angle = float(np.linalg.norm(rotation))
    if angle < 1e-9:
        return np.zeros(3)
    q = p.getQuaternionFromAxisAngle((np.array(rotation) / angle).tolist(), angle)
    now = p.getQuaternionFromEuler(list(euler))
    _, new = p.multiplyTransforms([0, 0, 0], q, [0, 0, 0], now)
    d = np.array(p.getEulerFromQuaternion(new)) - np.array(euler)
    return (d + np.pi) % (2 * np.pi) - np.pi


def main() -> None:
    import torch

    from apps.calvin.chains import TEST, chains
    from apps.joint.minivla import resolve_device

    device = resolve_device("auto")
    name = torch.cuda.get_device_name(0) if device.startswith("cuda") else device
    print(f"{platform.system()} | Python {platform.python_version()} | torch {torch.__version__}")
    print(f"model will run on: {name}")
    if device.startswith("cuda"):
        torch.zeros(1, device=device).add_(1)  # fails here if this torch does not support the GPU
        print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    elif device == "cpu":
        print("WARNING: no GPU found; a test run would be very slow")
    sim = CalvinSim()
    obs = sim.reset(chains(TEST)[0].scene)
    for camera in ("agentview_image", "wrist_image"):
        if obs[camera].std() < 5:
            raise SystemExit(f"{camera} is blank: graphics are not working")
    t0 = time.perf_counter()
    for _ in range(30):
        sim.step([0, 0, 0, 0, 0, 0, 1])
    t1 = time.perf_counter()
    for c in ("static", "gripper") * 5:
        sim.picture(c)
    t2 = time.perf_counter()
    sim.close()
    print(f"simulator and both cameras work: {(t1 - t0) / 30 * 1000:.0f} ms per step, "
          f"{(t2 - t1) / 5 * 1000:.0f} ms per pair of pictures")  # fmt: skip


if __name__ == "__main__":
    main()
