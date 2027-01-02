"""Getting LIBERO ready on a new computer, including Windows (simulated here)."""

import os
import sys

import pytest

from apps.libero import simulator

yaml = pytest.importorskip("yaml")


def test_config_is_written_once_and_replaced_when_it_came_from_another_computer(tmp_path):
    root = tmp_path / "Jos\u00e9 folder" / "LIBERO" / "libero" / "libero"  # spaces and accents
    root.mkdir(parents=True)
    simulator.write_config(tmp_path / "cfg", root)
    file = tmp_path / "cfg" / "config.yaml"
    # LIBERO reads it back without naming an encoding: cp1252 on Windows
    paths = yaml.safe_load(file.read_text(encoding="cp1252"))
    assert paths["bddl_files"] == str(root / "bddl_files") and len(paths) == 5
    file.write_text(yaml.safe_dump({**paths, "datasets": "mine"}), encoding="ascii")
    simulator.write_config(tmp_path / "cfg", root)
    assert yaml.safe_load(file.read_text(encoding="ascii"))["datasets"] == "mine"  # left alone
    file.write_text("benchmark_root: /Users/someone/LIBERO\n", encoding="ascii")
    simulator.write_config(tmp_path / "cfg", root)
    assert yaml.safe_load(file.read_text(encoding="ascii"))["benchmark_root"] == str(root)


def test_windows_gets_a_graphics_mode_it_supports_and_the_missing_dll(tmp_path, monkeypatch):
    for d in ("robosuite/utils", "mujoco"):
        (tmp_path / d).mkdir(parents=True)
    (tmp_path / "mujoco" / "mujoco.dll").write_bytes(b"dll")
    monkeypatch.setattr(simulator, "package_dir", lambda name: tmp_path / name)
    monkeypatch.setattr(simulator.platform, "system", lambda: "Windows")
    monkeypatch.setenv("MUJOCO_GL", "egl")
    monkeypatch.delitem(sys.modules, "robosuite.macros", raising=False)
    monkeypatch.setitem(sys.modules, "robosuite.macros_private", None)  # restored afterwards
    simulator.fix_robosuite_on_windows()
    assert sys.modules["robosuite.macros_private"].MUJOCO_GPU_RENDERING is False
    assert "MUJOCO_GL" not in os.environ
    assert (tmp_path / "robosuite" / "utils" / "mujoco.dll").read_bytes() == b"dll"
