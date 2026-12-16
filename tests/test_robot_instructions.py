import numpy as np

from apps.robot_grid.env import RobotGridEnv
from apps.robot_grid.instructions import InstructionBuilder, compass_direction
from apps.robot_grid.obs_adapter import RobotObsAdapter
from apps.robot_grid.rules import SAND, SOIL
from core.interfaces.env_api import EVAL_SEED_START, SCENARIO_SEED_KEY


def test_compass():
    assert compass_direction(-3, 0) == "north"
    assert compass_direction(-2, 2) == "north-east"
    assert compass_direction(0, 5) == "east"
    assert compass_direction(4, -4) == "south-west"
    assert compass_direction(0, 0) == "here"


def test_default_instruction_matches_spec_format():
    env = RobotGridEnv()
    env.reset(options={SCENARIO_SEED_KEY: EVAL_SEED_START})
    env.grid[:] = SOIL
    env.pos, env.goal = (5, 2), (2, 5)
    env.grid[5, 1] = SAND  # next to the robot, inside its view
    env.energy, env.health = 0.62 * env.max_energy, 0.9 * env.max_health
    text = InstructionBuilder().build(env)
    assert text == "Move toward the goal to the north-east. Energy 62%, health 90%. Avoid sand."


def test_randomized_templates_vary_and_human_task_replaces_task():
    env = RobotGridEnv()
    env.reset(options={SCENARIO_SEED_KEY: EVAL_SEED_START})
    b = InstructionBuilder(randomize=True, seed=1)
    assert len({b.task(env) for _ in range(50)}) > 2
    text = InstructionBuilder().build(env, human_task="Go around the rocks.")
    assert text.startswith("Go around the rocks.") and "Energy" in text


def test_adapter_builds_observation():
    env = RobotGridEnv()
    raw, _ = env.reset(options={SCENARIO_SEED_KEY: EVAL_SEED_START})
    obs = RobotObsAdapter()(env, raw)
    assert obs.image.shape == (224, 224, 3) and obs.embodiment == "robot_grid"
    assert obs.status["goal_drow"] == env.goal[0] - env.pos[0]
    assert np.isclose(obs.status["energy"], 1.0) and obs.raw is raw
