"""Phase 2 robot navigation: 3D terrain with heights, boulders and a MuJoCo-simulated rover.

Same env contract, action set and status vector as Phase 1, so masked PPO, A*, the mock VLA,
the action-log policies and the HCI layer all run on it unchanged.

Two execution modes, chosen by ``physics``:

* ``physics=False`` (training): the rule filter's predicted outcome is applied directly. Fast.
* ``physics=True`` (evaluation, demos): each primitive runs in MuJoCo and the robot's cell is
  read back from the simulated pose. ``info["physics_mismatch"]`` flags any step where the
  simulation ended somewhere other than the rule filter predicted.
"""

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from apps.robot_grid.rules import BIG_ROCK, N_ACTIONS, TERRAINS
from apps.robot_sim3d.rules import Outcome3D, Sim3DCosts, Sim3DRuleFilter
from apps.robot_sim3d.sim import Frame, RobotSim
from apps.robot_sim3d.terrain import Terrain3D, generate_terrain
from core.interfaces.env_api import ACTION_MASK_KEY, SCENARIO_SEED_KEY, TRAIN_SEED_RANGE

N_CHANNELS = len(TERRAINS) + 3  # terrain one-hot, out-of-bounds, goal, relative height


def shortest_cost_path_exists(
    rules: Sim3DRuleFilter, terrain: Terrain3D, start: tuple[int, int], goal: tuple[int, int]
) -> bool:
    """Breadth-first reachability under the rules (used to reject unsolvable maps)."""
    seen, frontier = {start}, [start]
    while frontier:
        nxt = []
        for p in frontier:
            if p == goal:
                return True
            for a in range(N_ACTIONS - 1):
                out = rules.outcome(terrain, p, a)
                if out is not None and out.pos not in seen:
                    seen.add(out.pos)
                    nxt.append(out.pos)
        frontier = nxt
    return False


def candidate_effects(
    rules: Sim3DRuleFilter, terrain: Terrain3D, pos: tuple[int, int], goal: tuple[int, int]
) -> dict[int, dict[str, Any]]:
    effects: dict[int, dict[str, Any]] = {}
    for a in np.flatnonzero(rules.mask((terrain, pos))):
        out = rules.outcome(terrain, pos, int(a))
        if out is None:
            continue
        e: dict[str, Any] = {}
        if out.pos != pos:
            t = TERRAINS[terrain.types[out.pos]]
            e["terrain"] = "boulder" if t == "big_rock" else t
            if abs(out.dh) >= 0.05:
                e["height"] = f"{out.dh:+.2f} m"
        e["energy"] = float(out.energy)
        if out.damage:
            e["damage"] = float(out.damage)
        e["goal_distance"] = abs(goal[0] - out.pos[0]) + abs(goal[1] - out.pos[1])
        effects[int(a)] = e
    return effects


class RobotSim3DEnv(gym.Env):
    """One rover crosses seeded 3D terrain from start to goal.

    Observation:
        window: (7, k, k) terrain one-hot + out-of-bounds + goal + height relative to the robot
            (metres, clipped to [-1, 1]).
        status: [energy frac, health frac, goal drow / H, goal dcol / W].
        action_mask: legal actions from ``Sim3DRuleFilter``.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        height: int = 10,
        width: int = 10,
        view_radius: int = 3,
        terrain_freqs: dict[str, float] | None = None,
        hill_count: int = 4,
        hill_height: float = 0.45,
        min_goal_distance: int | None = None,
        energy: float = 60.0,
        health: float = 5.0,
        max_steps: int | None = None,
        goal_bonus: float = 10.0,
        energy_cost: float = 0.01,
        damage_cost: float = 0.05,
        step_cost: float = 0.01,
        costs: dict[str, float] | None = None,
        physics: bool = False,
    ) -> None:
        self.height, self.width, self.view_radius = height, width, view_radius
        freqs = terrain_freqs or {"soil": 0.5, "bedrock": 0.2, "sand": 0.18, "big_rock": 0.12}
        p = np.array([freqs[t] for t in TERRAINS], dtype=np.float64)
        self.terrain_p = p / p.sum()
        self.hill_count, self.hill_height = hill_count, hill_height
        self.min_goal_distance = min_goal_distance or (height + width) // 2
        self.max_energy, self.max_health = energy, health
        self.max_steps = max_steps or 4 * (height + width)
        self.goal_bonus, self.energy_cost = goal_bonus, energy_cost
        self.damage_cost, self.step_cost = damage_cost, step_cost
        self.rules = Sim3DRuleFilter(Sim3DCosts(**(costs or {})))
        self.physics = physics
        self.sim: RobotSim | None = None
        self.on_frame: Frame | None = None  # set by demos to record video during physics

        k = 2 * view_radius + 1
        self.observation_space = spaces.Dict(
            {
                "window": spaces.Box(-1.0, 1.0, (N_CHANNELS, k, k), np.float32),
                "status": spaces.Box(-1.0, 1.0, (4,), np.float32),
                ACTION_MASK_KEY: spaces.MultiBinary(N_ACTIONS),
            }
        )
        self.action_space = spaces.Discrete(N_ACTIONS)

    # ------------------------------------------------------------- generation
    def _generate(self, scenario_seed: int) -> None:
        rng = np.random.default_rng(scenario_seed)
        while True:
            self.grid = generate_terrain(
                rng, self.height, self.width, self.terrain_p, self.hill_count, self.hill_height
            )
            free = np.argwhere(self.grid.types != BIG_ROCK)
            for _ in range(50):
                start, goal = free[rng.choice(len(free), size=2, replace=False)]
                s, g = (int(start[0]), int(start[1])), (int(goal[0]), int(goal[1]))
                if abs(s[0] - g[0]) + abs(s[1] - g[1]) < self.min_goal_distance:
                    continue
                if shortest_cost_path_exists(self.rules, self.grid, s, g):
                    self.pos, self.goal = s, g
                    return

    @property
    def terrain(self) -> Terrain3D:
        return self.grid

    def build_sim(self) -> RobotSim:
        self.sim = RobotSim(self.grid, 1)
        self.sim.place(0, self.pos)
        self.sim.set_goal(0, self.goal)
        return self.sim

    # ------------------------------------------------------------ observation
    def _obs(self) -> dict[str, np.ndarray]:
        r = self.view_radius
        window = np.zeros(self.observation_space["window"].shape, dtype=np.float32)
        here = self.grid.top(self.pos)
        n_t = len(TERRAINS)
        for i in range(2 * r + 1):
            for j in range(2 * r + 1):
                cell = (self.pos[0] + i - r, self.pos[1] + j - r)
                if self.grid.in_bounds(cell):
                    window[self.grid.types[cell], i, j] = 1.0
                    window[n_t + 1, i, j] = float(cell == self.goal)
                    window[n_t + 2, i, j] = float(np.clip(self.grid.top(cell) - here, -1, 1))
                else:
                    window[n_t, i, j] = 1.0
        status = np.array(
            [
                self.energy / self.max_energy,
                self.health / self.max_health,
                (self.goal[0] - self.pos[0]) / self.height,
                (self.goal[1] - self.pos[1]) / self.width,
            ],
            dtype=np.float32,
        )
        mask = self.rules.mask((self.grid, self.pos))
        return {"window": window, "status": status, ACTION_MASK_KEY: mask}

    def candidate_effects(self) -> dict[int, dict[str, Any]]:
        """Rule-filter predictions for every legal action, for the shared action log."""
        return candidate_effects(self.rules, self.grid, self.pos, self.goal)

    # ------------------------------------------------------------------- API
    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        super().reset(seed=seed)
        options = options or {}
        scenario_seed = options.get(SCENARIO_SEED_KEY)
        if scenario_seed is None:
            scenario_seed = int(
                self.np_random.integers(TRAIN_SEED_RANGE.start, TRAIN_SEED_RANGE.stop)
            )
        self._generate(scenario_seed)
        self.energy, self.health, self.steps = self.max_energy, self.max_health, 0
        self.sim = None
        if self.physics:
            self.build_sim()
        return self._obs(), {SCENARIO_SEED_KEY: scenario_seed}

    def set_goal(self, goal: tuple[int, int]) -> None:
        r, c = int(goal[0]), int(goal[1])
        if not self.grid.in_bounds((r, c)):
            raise ValueError(f"goal {goal} is outside the {self.height}x{self.width} map")
        if self.grid.types[r, c] == BIG_ROCK:
            raise ValueError(f"goal {goal} is on a boulder")
        self.goal = (r, c)
        if self.sim is not None:
            self.sim.set_goal(0, self.goal)

    def step(self, action: int) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        action = int(action)
        outcome = self.rules.outcome(self.grid, self.pos, action)
        illegal = outcome is None
        if illegal:
            outcome = Outcome3D(self.pos, 0.0, 0.0, 0.0)
        info: dict[str, Any] = {"energy_used": outcome.energy, "damage": outcome.damage}
        if self.physics and not illegal:
            sim = self.sim or self.build_sim()
            (final,) = sim.execute([(0, action)], self.on_frame)
            if final != outcome.pos:
                info["physics_mismatch"] = True
                if not self.grid.in_bounds(final) or self.grid.types[final] == BIG_ROCK:
                    final = self.pos  # fell somewhere invalid: count as no progress
                sim.place(0, final, sim.pose(0)[3])
            self.pos = final
        else:
            self.pos = outcome.pos
        self.energy -= outcome.energy
        self.health -= outcome.damage
        self.steps += 1

        reward = -(
            self.energy_cost * outcome.energy + self.damage_cost * outcome.damage + self.step_cost
        )
        success = self.pos == self.goal
        if success:
            reward += self.goal_bonus
        terminated = success or self.energy <= 0 or self.health <= 0
        truncated = not terminated and self.steps >= self.max_steps
        if illegal:
            info["illegal_action"] = True
        if terminated or truncated:
            info["is_success"] = bool(success)
        return self._obs(), float(reward), terminated, truncated, info
