"""Phase 3: several rovers share one 3D map (PettingZoo ``ParallelEnv``).

Each robot has its own start, goal, energy and health. Robots act simultaneously; conflicts are
resolved by the rule filter, which treats cells held by teammates as blocked (a jump may pass
over a teammate). Moves are checked in a priority order that rotates every step, so a robot
moving into a cell another robot is leaving this step works when the leaver goes first, and
two robots never end a step in the same cell.

Per-robot observations use exactly the Phase 2 format, so a policy trained on one robot runs on
each teammate (decentralized execution with shared weights). The team shows up through the
legal-action mask and, for language agents, a "Team" section in the action log.

Rewards: each robot gets its own Phase 2 step reward, plus ``team_bonus`` for everyone when all
robots have reached their goals. A robot that reaches its goal parks there (and keeps blocking
its cell); a robot that runs out of energy or health stops where it is.

Group movement: ``set_group_goal(center)`` gives every active robot a distinct reachable goal
around one target cell (the "move together to X" HCI command).
"""

import functools
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from gymnasium import spaces
from pettingzoo import ParallelEnv

from apps.robot_grid.rules import BIG_ROCK, N_ACTIONS, WAIT
from apps.robot_sim3d.env import RobotSim3DEnv, candidate_effects, shortest_cost_path_exists
from apps.robot_sim3d.rules import Sim3DRuleFilter
from apps.robot_sim3d.sim import Frame, RobotSim
from apps.robot_sim3d.terrain import Terrain3D
from core.interfaces.env_api import ACTION_MASK_KEY, SCENARIO_SEED_KEY, TRAIN_SEED_RANGE


@dataclass
class RobotState:
    pos: tuple[int, int]
    goal: tuple[int, int]
    energy: float
    health: float
    steps: int = 0
    done: bool = False
    success: bool = False
    reached: bool = False  # standing on the current goal (mission mode: robots don't park)


class RobotView:
    """One robot seen as a single-robot env (what A*, the action log and Q&A expect).

    ``grid`` is the shared terrain with every *other* robot's cell blocked.
    """

    def __init__(self, env: "MultiRobotSim3DEnv", i: int) -> None:
        self.env, self.i = env, i
        st = env.robots[i]
        self.pos, self.goal = st.pos, st.goal
        self.energy, self.health, self.steps = st.energy, st.health, st.steps
        self.max_energy, self.max_health = env.max_energy, env.max_health
        self.height, self.width, self.view_radius = env.height, env.width, env.view_radius
        self.rules: Sim3DRuleFilter = env.rules
        self.grid: Terrain3D = env.terrain_for(i)

    def candidate_effects(self) -> dict[int, dict[str, Any]]:
        return candidate_effects(self.rules, self.grid, self.pos, self.goal)


class MultiRobotSim3DEnv(ParallelEnv):
    metadata = {"name": "multi_robot_sim3d_v0", "render_modes": []}

    def __init__(
        self,
        n_robots: int = 3,
        height: int = 12,
        width: int = 12,
        team_bonus: float = 5.0,
        physics: bool = False,
        park_at_goal: bool = True,
        **single_cfg: Any,
    ) -> None:
        self.n = n_robots
        self.team_bonus = team_bonus
        # True: a robot that reaches its goal is done (Phase 3 eval). False (missions): it stays
        # active so a human or the mission layer can give it a new goal; ``info["reached_goal"]``
        # marks the arrival.
        self.park_at_goal = park_at_goal
        self.physics = physics
        # A Phase 2 env supplies terrain generation, rules, costs and observation encoding.
        self.base = RobotSim3DEnv(height=height, width=width, physics=False, **single_cfg)
        self.height, self.width = height, width
        self.view_radius = self.base.view_radius
        self.rules = self.base.rules
        self.max_energy, self.max_health = self.base.max_energy, self.base.max_health
        self.max_steps = self.base.max_steps
        self.possible_agents = [f"robot_{i}" for i in range(n_robots)]
        self.agents: list[str] = []
        self.robots: list[RobotState] = []
        self.sim: RobotSim | None = None
        self.on_frame: Frame | None = None
        self._order_offset = 0
        self._rng = np.random.default_rng()

    # ------------------------------------------------------------- spaces
    @functools.cache  # noqa: B019 - one space object per agent, as PettingZoo expects
    def observation_space(self, agent: str) -> spaces.Dict:
        return self.base.observation_space

    @functools.cache  # noqa: B019
    def action_space(self, agent: str) -> spaces.Discrete:
        return spaces.Discrete(N_ACTIONS)

    # ------------------------------------------------------------ helpers
    def idx(self, agent: str) -> int:
        return int(agent.split("_")[1])

    def terrain_for(self, i: int) -> Terrain3D:
        others = {r.pos for j, r in enumerate(self.robots) if j != i}
        return replace(self.terrain, blocked=others)

    def view(self, i: int) -> RobotView:
        return RobotView(self, i)

    def _obs_for(self, i: int) -> dict[str, np.ndarray]:
        b, st = self.base, self.robots[i]
        b.grid, b.pos, b.goal = self.terrain_for(i), st.pos, st.goal
        b.energy, b.health = st.energy, st.health
        return b._obs()

    def team_text(self, i: int) -> str:
        """Teammate summary for robot i's action log."""
        me = self.robots[i].pos
        parts = []
        for j, r in enumerate(self.robots):
            if j == i:
                continue
            dr, dc = r.pos[0] - me[0], r.pos[1] - me[1]
            where = " ".join(
                p
                for p in (
                    f"{abs(dr)} {'north' if dr < 0 else 'south'}" if dr else "",
                    f"{abs(dc)} {'east' if dc > 0 else 'west'}" if dc else "",
                )
                if p
            )
            state = "at goal" if r.success else ("stopped" if r.done else "moving")
            parts.append(f"robot_{j} {where} ({state})")
        return "; ".join(parts)

    def _generate(self, scenario_seed: int) -> None:
        rng = np.random.default_rng(scenario_seed)
        b = self.base
        while True:
            b._generate(int(rng.integers(0, 2**31)))
            terrain = b.grid
            free = [tuple(map(int, c)) for c in np.argwhere(terrain.types != BIG_ROCK)]
            order = rng.permutation(len(free))
            starts = [free[k] for k in order[: self.n]]
            goals: list[tuple[int, int]] = []
            ok = True
            for s in starts:
                cands = [
                    free[k]
                    for k in rng.permutation(len(free))
                    if free[k] not in starts
                    and free[k] not in goals
                    and abs(free[k][0] - s[0]) + abs(free[k][1] - s[1]) >= b.min_goal_distance
                ]
                found = None
                for g in cands[:40]:
                    if shortest_cost_path_exists(self.rules, terrain, s, g):
                        found = g
                        break
                if found is None:
                    ok = False
                    break
                goals.append(found)
            if ok:
                self.terrain = replace(terrain, blocked=set())
                self.robots = [
                    RobotState(s, g, self.max_energy, self.max_health)
                    for s, g in zip(starts, goals, strict=True)
                ]
                return

    def build_sim(self) -> RobotSim:
        self.sim = RobotSim(self.terrain, self.n)
        for i, r in enumerate(self.robots):
            self.sim.place(i, r.pos)
            self.sim.set_goal(i, r.goal)
        return self.sim

    # ------------------------------------------------------------------ API
    def reset(
        self, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, dict], dict[str, dict]]:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        options = options or {}
        scenario_seed = options.get(SCENARIO_SEED_KEY)
        if scenario_seed is None:
            scenario_seed = int(self._rng.integers(TRAIN_SEED_RANGE.start, TRAIN_SEED_RANGE.stop))
        self._generate(scenario_seed)
        self.agents = list(self.possible_agents)
        self.steps, self._order_offset = 0, 0
        self.scenario_seed = scenario_seed
        self.sim = None
        if self.physics:
            self.build_sim()
        obs = {a: self._obs_for(self.idx(a)) for a in self.agents}
        infos = {a: {SCENARIO_SEED_KEY: scenario_seed} for a in self.agents}
        return obs, infos

    def set_goal(self, i: int, goal: tuple[int, int]) -> None:
        goal = (int(goal[0]), int(goal[1]))
        if not self.terrain.in_bounds(goal) or self.terrain.types[goal] == BIG_ROCK:
            raise ValueError(f"goal {goal} is off the map or on a boulder")
        self.robots[i].goal = goal
        self.robots[i].reached = goal == self.robots[i].pos
        if self.sim is not None:
            self.sim.set_goal(i, goal)

    def set_group_goal(self, center: tuple[int, int]) -> dict[int, tuple[int, int]]:
        """Send every active robot to a distinct free cell near ``center`` (nearest first)."""
        active = [i for i, r in enumerate(self.robots) if not r.done]
        assigned = self.group_cells(center, active)
        for i, g in assigned.items():
            self.set_goal(i, g)
        return assigned

    def group_cells(self, center: tuple[int, int], robots: list[int]) -> dict[int, tuple[int, int]]:
        """Distinct free cells near ``center`` for ``robots`` (closest robot picks first)."""
        cells = sorted(
            (
                tuple(map(int, c))
                for c in np.argwhere(self.terrain.types != BIG_ROCK)
                if abs(c[0] - center[0]) + abs(c[1] - center[1]) <= 3
            ),
            key=lambda c: abs(c[0] - center[0]) + abs(c[1] - center[1]),
        )
        taken = {r.pos for j, r in enumerate(self.robots) if r.done or j not in robots}
        assigned: dict[int, tuple[int, int]] = {}

        def dist(i: int) -> int:
            p = self.robots[i].pos
            return abs(p[0] - center[0]) + abs(p[1] - center[1])

        for i in sorted(robots, key=dist):
            for c in cells:
                if c in taken:
                    continue
                assigned[i] = c
                taken.add(c)
                break
        return assigned

    def step(self, actions: dict[str, int]):
        order = [self.idx(a) for a in self.agents]
        if order:
            k = self._order_offset % len(order)
            order = order[k:] + order[:k]
        self._order_offset += 1

        results: dict[int, dict[str, Any]] = {}
        moves: list[tuple[int, int]] = []
        for i in order:
            st = self.robots[i]
            a = int(actions.get(f"robot_{i}", WAIT))
            out = self.rules.outcome(self.terrain_for(i), st.pos, a)
            info: dict[str, Any] = {}
            if out is None:  # a teammate took the cell this step (or the mask was ignored)
                info["blocked"] = True
                a = WAIT
                out = self.rules.outcome(self.terrain_for(i), st.pos, WAIT)
            st.pos = out.pos  # claim the cell now, so later robots see it as taken
            info.update(energy_used=out.energy, damage=out.damage, action=a)
            results[i] = info
            moves.append((i, a))
            st.energy -= out.energy
            st.health -= out.damage
            st.steps += 1

        if self.physics:
            sim = self.sim or self.build_sim()
            finals = sim.execute(moves, self.on_frame)
            for (i, _), cell in zip(moves, finals, strict=True):
                if cell != self.robots[i].pos:
                    results[i]["physics_mismatch"] = True
                    sim.place(i, self.robots[i].pos, sim.pose(i)[3])

        self.steps += 1
        b = self.base
        rewards, terms, truncs, infos = {}, {}, {}, {}
        for i in order:
            st, info = self.robots[i], results[i]
            r = -(
                b.energy_cost * info["energy_used"] + b.damage_cost * info["damage"] + b.step_cost
            )
            if st.pos == st.goal and (self.park_at_goal or not st.reached):
                r += b.goal_bonus
                info["reached_goal"] = True
                st.reached = True
                if self.park_at_goal:
                    st.success = st.done = True
                    if self.sim is not None:
                        self.sim.hide(i)
            else:
                st.reached = st.pos == st.goal
            if not st.done and (st.energy <= 0 or st.health <= 0):
                st.done = True
            rewards[f"robot_{i}"] = float(r)
            infos[f"robot_{i}"] = info

        all_home = all(r.success for r in self.robots)
        out_of_time = self.steps >= self.max_steps
        for i in order:
            name, st = f"robot_{i}", self.robots[i]
            if all_home:
                rewards[name] += self.team_bonus
            terms[name] = st.done
            truncs[name] = (not st.done) and out_of_time
            if terms[name] or truncs[name]:
                infos[name]["is_success"] = bool(st.success)
                infos[name]["team_success"] = all_home
        obs = {f"robot_{i}": self._obs_for(i) for i in order}
        self.agents = [a for a in self.agents if not (terms[a] or truncs[a])]
        return obs, rewards, terms, truncs, infos


TEAM_EMBODIMENT = "robot_sim3d_team"


def agent_observation(
    env: MultiRobotSim3DEnv,
    i: int,
    raw: dict[str, np.ndarray],
    history: tuple[str, ...] = (),
    task: str | None = None,
):
    """Robot i's ``Observation``: the native obs for PPO plus its action log with a Team line."""
    from apps.robot_grid.action_log import robot_action_log
    from apps.robot_grid.instructions import InstructionBuilder
    from core.embodied.types import Observation

    view = env.view(i)
    task = task or InstructionBuilder(append_status=False).task(view)
    cands, log = robot_action_log(
        view,
        raw[ACTION_MASK_KEY],
        task,
        TEAM_EMBODIMENT,
        history,
        extra_sections={"Team": env.team_text(i)},
    )
    drow, dcol = view.goal[0] - view.pos[0], view.goal[1] - view.pos[1]
    status = {
        "energy": max(view.energy, 0) / view.max_energy,
        "health": max(view.health, 0) / view.max_health,
        "goal_drow": int(drow),
        "goal_dcol": int(dcol),
        "goal_distance": abs(drow) + abs(dcol),
    }
    return Observation(
        image=None,
        instruction=task,
        status=status,
        embodiment=TEAM_EMBODIMENT,
        raw=raw,
        actions=cands,
        action_log=log,
        history=history,
    )
