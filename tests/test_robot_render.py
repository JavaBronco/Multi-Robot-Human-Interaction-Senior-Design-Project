import numpy as np

from apps.robot_grid.env import RobotGridEnv
from apps.robot_grid.render import (
    GOAL,
    OUT_OF_BOUNDS,
    ROBOT,
    TERRAIN_COLORS,
    render_full_map,
    render_window,
)
from apps.robot_grid.rules import TERRAINS
from core.interfaces.env_api import EVAL_SEED_START, SCENARIO_SEED_KEY


def make_env(seed=EVAL_SEED_START):
    env = RobotGridEnv()
    env.reset(options={SCENARIO_SEED_KEY: seed})
    return env


def test_window_is_224_rgb_uint8_with_robot_in_centre():
    env = make_env()
    img = render_window(env)
    assert img.shape == (224, 224, 3) and img.dtype == np.uint8
    assert tuple(img[112, 112]) == ROBOT


def test_cell_colours_match_terrain():
    env = make_env()
    env.pos = (4, 4)
    env.goal = (0, 0)  # out of the 5x5 window
    img = render_window(env, size=250)  # 50 px per cell
    terrain = TERRAINS[env.grid[2, 2]]  # top-left cell of the window
    assert tuple(img[10, 10]) == TERRAIN_COLORS[terrain]


def test_off_grid_cells_are_black_and_goal_is_marked():
    env = make_env()
    env.pos = (0, 0)
    img = render_window(env, size=250)
    assert tuple(img[10, 10]) == OUT_OF_BOUNDS
    env.goal = (1, 1)  # inside the window (cell 3,3)
    img = render_window(env, size=250)
    assert (img[150:200, 150:200] == GOAL).all(axis=-1).any()


def test_deterministic_and_full_map_shape():
    env = make_env()
    assert np.array_equal(render_window(env), render_window(env))
    full = render_full_map(env, cell_px=10)
    assert full.shape == (env.height * 10, env.width * 10, 3)
