"""Rover team missions: a human tells the team what to do, the rovers split it and do it.

``RoverTeamRole`` is the ``core.embodied.team.TeamRole`` for the Phase 3 multi-rover env. A human
command such as

    survey 2 3, 9 9 and 4 10          every site gets visited by *some* rover
    spread out                        each rover takes a sector of the map
    regroup at 6 6                    everyone gathers on distinct cells near (6, 6)
    rover 1 go to 3 4                 one rover, one destination
    rovers 0 and 2 return             back to where they started
    rover 2 stop / all stop           hold position

is parsed into a ``TeamTask`` (``parse_command``), split into one route per rover
(``assign``: task allocation), and then every rover's own policy drives it one leg at a time:
the env goal is the rover's next waypoint, so A*, masked PPO, the mock VLA and the action-log
agents all work unchanged. The team cooperates by

* **dividing the work**: survey sites are allocated to balance route lengths (the mission ends
  when the *last* rover finishes, so the longest route matters most);
* **sharing progress**: a site counts as visited when any rover stands on it, and it is removed
  from everyone's route;
* **covering for each other**: if a rover runs out of energy or health, its unvisited sites are
  re-allocated to the rovers still running;
* **not colliding**: the rule filter blocks teammates' cells (``MultiRobotSim3DEnv``).

Rovers with nothing left to do wait (``is_idle``), and a new command can be given at any time:
it replaces the current mission for the rovers it names.
"""

import itertools
import math
import re
from collections import deque
from collections.abc import Mapping
from typing import Any

import numpy as np

from apps.robot_grid.action_mapping import parse_action
from apps.robot_grid.expert import AStarExpert
from apps.robot_grid.instructions import compass_direction
from apps.robot_grid.rules import ACTION_NAMES, BIG_ROCK, WAIT
from apps.robot_sim3d.env import shortest_cost_path_exists
from apps.robot_sim3d.multi import MultiRobotSim3DEnv, agent_observation
from core.embodied.agent_policy import AgentPolicy, make_policy
from core.embodied.team import Assignment, TeamStepResult, TeamTask
from core.embodied.types import Decision, Observation
from core.interfaces.env_api import ACTION_MASK_KEY

EMBODIMENT = "robot_sim3d_team"
Cell = tuple[int, int]

COMMAND_HELP = (
    "try: 'survey 2 3, 9 9, 4 10', 'spread out', 'regroup at 6 6', 'rover 1 go to 3 4', "
    "'rovers 0 and 2 return', 'rover 2 stop', 'all stop'"
)
_ROBOT = re.compile(r"\b(?:robots?|rovers?|r)[\s_#-]*(\d+(?:(?:\s*(?:,|and|&)\s*)\d+)*)")
_KINDS = (  # first match wins
    ("stop", {"stop", "halt", "hold", "freeze", "pause"}),
    ("return", {"return", "home", "back", "retreat"}),
    ("spread", {"spread", "scatter", "cover", "fan", "split", "disperse"}),
    ("regroup", {"regroup", "gather", "meet", "rally", "converge", "together", "group"}),
    ("survey", {"survey", "visit", "inspect", "check", "explore", "scout", "patrol", "sample"}),
    ("goto", {"go", "goto", "move", "drive", "head", "send", "navigate"}),
)


def manhattan(a: Cell, b: Cell) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def fmt(cell: Cell) -> str:
    return f"({cell[0]}, {cell[1]})"


def allocate_sites(starts: Mapping[int, Cell], sites: list[Cell]) -> dict[int, list[Cell]]:
    """Split survey sites into one route per rover, keeping the longest route short.

    Greedy: repeatedly give the site that would finish soonest to the rover that can reach it
    soonest (route length so far + distance from the end of its route). Distances are Manhattan,
    a cheap stand-in for path cost that is good enough to balance the work.
    """
    routes: dict[int, list[Cell]] = {i: [] for i in starts}
    if not routes:
        return routes
    ends, length = dict(starts), dict.fromkeys(starts, 0)
    left = list(dict.fromkeys(sites))
    while left:
        cost, i, site = min((length[i] + manhattan(ends[i], s), i, s) for i in routes for s in left)
        routes[i].append(site)
        length[i], ends[i] = cost, site
        left.remove(site)
    return routes


def nearest_first(start: Cell, sites: list[Cell]) -> list[Cell]:
    """Visit order by repeatedly going to the closest remaining site."""
    route, here, left = [], start, list(sites)
    while left:
        nxt = min(left, key=lambda c: manhattan(here, c))
        route.append(nxt)
        left.remove(nxt)
        here = nxt
    return route


class RoverTeamRole:
    """A team of rovers on one 3D map, taking missions from a human."""

    embodiment = EMBODIMENT
    action_names = ACTION_NAMES
    wait_action = WAIT

    def __init__(
        self,
        env: MultiRobotSim3DEnv | None = None,
        env_cfg: dict[str, Any] | None = None,
        history_len: int = 3,
        allocation: str = "balanced",
    ) -> None:
        if allocation not in ("balanced", "everyone"):
            raise ValueError("allocation is 'balanced' (split the sites) or 'everyone' (baseline)")
        # "everyone" is the no-coordination baseline: each rover is sent to every site
        # (nearest first); progress is still shared, so it measures what splitting buys.
        self.allocation = allocation
        cfg = dict(env_cfg or {})
        cfg.setdefault("max_steps", 200)
        cfg["park_at_goal"] = False
        self.env = env or MultiRobotSim3DEnv(**cfg)
        if self.env.park_at_goal:
            raise ValueError("missions need MultiRobotSim3DEnv(park_at_goal=False)")
        self.n_agents = self.env.n
        self.history_len = history_len
        self.task: TeamTask | None = None
        self.scenario_seed: int | None = None
        self._raw: dict[int, dict[str, np.ndarray]] = {}
        self.routes: dict[int, deque[Cell]] = {}
        self.instructions: dict[int, str] = {}
        self.recent: dict[int, deque[str]] = {}
        self.starts: dict[int, Cell] = {}
        self.pending_sites: list[Cell] = []  # survey sites nobody has visited yet
        self.visited: list[tuple[Cell, int]] = []
        self.failed: str | None = None
        self.last_events: list[str] = []  # from the latest assign() (e.g. hand-offs)

    # ------------------------------------------------------------------ episode

    def reset(self, scenario_seed: int | None = None) -> dict[int, Observation]:
        options = {"scenario_seed": scenario_seed} if scenario_seed is not None else None
        obs, infos = self.env.reset(options=options)
        self.scenario_seed = next(iter(infos.values()))["scenario_seed"]
        self._raw = {self.env.idx(a): o for a, o in obs.items()}
        n = self.n_agents
        self.starts = {i: self.env.robots[i].pos for i in range(n)}
        self.recent = {i: deque(maxlen=self.history_len) for i in range(n)}
        self.task, self.failed = None, None
        self.pending_sites, self.visited = [], []
        self.routes = {i: deque() for i in range(n)}
        self.instructions = {}
        for i in range(n):
            self._park(i)
        return {i: self.observe(i) for i in range(n)}

    def active_agents(self) -> list[int]:
        return [i for i, r in enumerate(self.env.robots) if not r.done]

    def is_idle(self, agent: int) -> bool:
        return not self.routes[agent]

    def legal_mask(self, agent: int) -> np.ndarray:
        return np.asarray(self._raw[agent][ACTION_MASK_KEY])

    def observe(self, agent: int) -> Observation:
        task = self.instructions.get(agent) or "No task: hold position and wait for orders."
        obs = agent_observation(
            self.env, agent, self._raw[agent], tuple(self.recent[agent]), task=task
        )
        status = dict(obs.status)
        status["goal_direction"] = compass_direction(status["goal_drow"], status["goal_dcol"])
        status["waypoints_left"] = len(self.routes[agent])
        return Observation(
            image=None,
            instruction=task,
            status=status,
            embodiment=EMBODIMENT,
            raw=obs.raw,
            actions=obs.actions,
            action_log=obs.action_log,
            history=obs.history,
        )

    def parse_action(self, text: str) -> int:
        return parse_action(text)

    # ----------------------------------------------------------------- commands

    def parse_command(self, text: str) -> TeamTask:
        t = text.lower().strip()
        agents: set[int] = set()
        for group in _ROBOT.findall(t):
            agents.update(int(x) for x in re.findall(r"\d+", group))
        bad = sorted(a for a in agents if not 0 <= a < self.n_agents)
        if bad:
            raise ValueError(f"no rover {bad[0]}; rovers are 0..{self.n_agents - 1}")
        rest = _ROBOT.sub(" ", t)
        nums = [int(x) for x in re.findall(r"-?\d+", rest)]
        if len(nums) % 2:
            raise ValueError("give map cells as pairs: row col (e.g. '3 4' or '(3, 4)')")
        cells = tuple(zip(nums[::2], nums[1::2], strict=True))
        words = set(re.findall(r"[a-z]+", rest))
        if words & {"all", "everyone", "everybody", "team"}:
            agents = set()
        kind = next((k for k, keys in _KINDS if words & keys), None)
        if kind is None:
            kind = "survey" if len(cells) > 1 else "goto" if cells else None
        if kind is None:
            raise ValueError(f"I don't understand '{text}'; {COMMAND_HELP}")
        if kind == "goto" and not cells:
            raise ValueError("where to? e.g. 'rover 1 go to 3 4'")
        if kind == "goto" and (not agents or len(agents) > 1) and len(cells) == 1:
            kind = "regroup"  # several rovers can't share one cell: gather around it
        if kind == "goto" and len(cells) > 1 and len(cells) != len(agents):
            kind = "survey"
        if kind == "regroup" and len(cells) > 1:
            raise ValueError("regroup takes one meeting point, e.g. 'regroup at 6 6'")
        return TeamTask(kind, text, tuple(sorted(agents)), cells)

    def assign(self, task: TeamTask) -> dict[int, Assignment]:
        """Split ``task`` among the rovers it names (all active ones by default) and start it."""
        active = self.active_agents()
        agents = [a for a in (task.agents or active) if a in active]
        if not agents:
            raise ValueError("no rover can take this task (all named rovers are stopped)")
        for cell in task.targets:
            # A meeting point may be a boulder: rovers gather on free cells around it.
            self._check_cell(cell, agents, endpoint=task.kind != "regroup")

        routes: dict[int, list[Cell]]
        if task.kind == "stop":
            routes = {i: [] for i in agents}
            text = dict.fromkeys(agents, "Hold position.")
        elif task.kind == "return":
            routes = {i: [self.starts[i]] for i in agents}
            text = {i: f"Return to your start at {fmt(self.starts[i])}." for i in agents}
        elif task.kind == "goto":
            routes = {i: [c] for i, c in zip(agents, task.targets, strict=True)}
            text = {i: f"Go to {fmt(r[0])}." for i, r in routes.items()}
        elif task.kind == "regroup":
            center = task.targets[0] if task.targets else self._centroid(agents)
            cells = self.env.group_cells(center, agents)
            missing = [i for i in agents if i not in cells]
            if missing:
                raise ValueError(f"not enough free cells near {fmt(center)} for every rover")
            routes = {i: [cells[i]] for i in agents}
            text = {
                i: f"Regroup with the team near {fmt(center)}: go to {fmt(cells[i])}."
                for i in agents
            }
        elif task.kind == "spread":
            routes = {i: [c] for i, c in self._spread_cells(agents).items()}
            text = {
                i: f"Spread out: cover your sector from {fmt(r[0])}." for i, r in routes.items()
            }
        elif task.kind == "survey":
            if not task.targets:
                raise ValueError("which sites? e.g. 'survey 2 3, 9 9, 4 10'")
            here = {self.env.robots[i].pos for i in agents}
            sites = [c for c in dict.fromkeys(task.targets) if c not in here]
            if self.allocation == "everyone":
                routes = {i: nearest_first(self.env.robots[i].pos, sites) for i in agents}
            else:
                routes = allocate_sites({i: self.env.robots[i].pos for i in agents}, sites)
            total = len(task.targets)
            text = {
                i: (
                    f"Team survey of {total} sites: visit " + " then ".join(fmt(c) for c in r) + "."
                    if r
                    else f"Team survey of {total} sites: your share is done; hold position."
                )
                for i, r in routes.items()
            }
        else:
            raise ValueError(f"unknown task kind '{task.kind}'")

        # A command for the whole team replaces the mission. An order for some rovers while a
        # mission runs is a side order: their unfinished survey sites go to the other rovers.
        events: list[str] = []
        covers_all = set(agents) >= set(active)
        if covers_all or self.task is None:
            self.task, self.failed = task, None
            self.pending_sites, self.visited = [], []
        else:
            orphaned = [c for i in agents for c in self.routes[i] if c in self.pending_sites]
            for i in agents:
                self.routes[i].clear()
            self._reallocate(orphaned, [j for j in active if j not in agents], events)
        if task.kind == "survey":
            for c in dict.fromkeys(task.targets):
                holder = next((i for i in agents if self.env.robots[i].pos == c), None)
                if holder is not None:
                    self.visited.append((c, holder))
                elif c not in self.pending_sites:
                    self.pending_sites.append(c)
        out = {}
        for i in agents:
            self.routes[i] = deque(routes[i])
            self.instructions[i] = text[i]
            self._next_goal(i)
            out[i] = Assignment(i, tuple(routes[i]), text[i])
        self.last_events = events
        self._refresh_obs()
        return out

    # --------------------------------------------------------------------- step

    def step(self, actions: Mapping[int, int]) -> TeamStepResult:
        env = self.env
        names = {f"robot_{i}": int(a) for i, a in actions.items() if f"robot_{i}" in env.agents}
        before_done = {i: r.done for i, r in enumerate(env.robots)}
        obs, rewards, _, _, infos = env.step(names)
        for name, o in obs.items():
            self._raw[env.idx(name)] = o
        events: list[str] = []
        for name, a in names.items():
            i = env.idx(name)
            ok = "blocked" if infos.get(name, {}).get("blocked") else "ok"
            self.recent[i].append(f"{ACTION_NAMES[infos.get(name, {}).get('action', a)]} ({ok})")

        # Survey sites count as visited when any rover stands on one.
        for i, r in enumerate(env.robots):
            if r.pos in self.pending_sites:
                self.pending_sites.remove(r.pos)
                self.visited.append((r.pos, i))
                events.append(f"robot_{i} visited {fmt(r.pos)}")
                for j in self.routes:
                    if r.pos in self.routes[j]:
                        self.routes[j] = deque(c for c in self.routes[j] if c != r.pos)
                        self._next_goal(j)
        # Rovers that reached a non-survey waypoint move on to the next one.
        for i, r in enumerate(env.robots):
            if self.routes[i] and r.pos == self.routes[i][0]:
                self.routes[i].popleft()
                events.append(f"robot_{i} reached {fmt(r.pos)}")
                self._next_goal(i)
        for i in range(self.n_agents):
            if not self.routes[i] and i in self.instructions and not self.env.robots[i].done:
                if not self.instructions[i].startswith(("Hold", "Your part")):
                    self.instructions[i] = "Your part is done: hold position."
        # Rovers that just ran out of energy/health hand their work to teammates.
        for i, r in enumerate(env.robots):
            if r.done and not before_done[i]:
                events.append(f"robot_{i} stopped (energy or health exhausted)")
                self._hand_off(i, events)

        self._refresh_obs()
        episode_over = not env.agents
        return TeamStepResult(
            obs={i: self.observe(i) for i in range(self.n_agents)},
            rewards={env.idx(a): float(v) for a, v in rewards.items()},
            infos={env.idx(a): v for a, v in infos.items()},
            events=events,
            mission_complete=self.mission_complete(),
            episode_over=episode_over,
        )

    def mission_complete(self) -> bool:
        if self.task is None or self.failed:
            return False
        return not self.pending_sites and not self._busy()

    # ------------------------------------------------------------------ Q&A facts

    def describe(self, agent: int | None = None) -> dict[str, Any]:
        env = self.env
        if agent is not None:
            r = env.robots[agent]
            return {
                "robot": f"robot_{agent}",
                "position": r.pos,
                "goal": r.goal if self.routes[agent] else None,
                "route": [fmt(c) for c in self.routes[agent]],
                "state": self._state(agent),
                "my_task": self.instructions.get(agent, "none"),
                "team_mission": self.task.text if self.task else "none",
                "teammates": env.team_text(agent),
            }
        facts: dict[str, Any] = {
            "mission": self.task.text if self.task else "none",
            "mission_kind": self.task.kind if self.task else "none",
            "mission_state": (
                "failed: " + self.failed
                if self.failed
                else "complete"
                if self.mission_complete()
                else "in progress"
                if self.task
                else "waiting for orders"
            ),
            "team_step": env.steps,
        }
        if self.task and self.task.kind == "survey":
            facts["sites_visited"] = [f"{fmt(c)} by robot_{i}" for c, i in self.visited]
            facts["sites_left"] = [fmt(c) for c in self.pending_sites]
        for i, r in enumerate(env.robots):
            route = " -> ".join(fmt(c) for c in self.routes[i]) or "none"
            facts[f"robot_{i}"] = (
                f"at {fmt(r.pos)}, {self._state(i)}, route {route}, "
                f"energy {max(r.energy, 0) / env.max_energy:.0%}, "
                f"health {max(r.health, 0) / env.max_health:.0%}"
            )
        return facts

    # ------------------------------------------------------------------ helpers

    def _busy(self) -> list[int]:
        return [i for i, q in self.routes.items() if q]

    def _state(self, i: int) -> str:
        r = self.env.robots[i]
        if r.done:
            return "stopped (out of energy or health)"
        return "moving" if self.routes[i] else "idle"

    def _park(self, i: int) -> None:
        """No waypoint left: the env goal becomes the current cell (rovers can stand on rocks)."""
        r = self.env.robots[i]
        r.goal, r.reached = r.pos, True
        if self.env.sim is not None:
            self.env.sim.set_goal(i, r.pos)

    def _next_goal(self, i: int) -> None:
        if self.routes[i]:
            self.env.set_goal(i, self.routes[i][0])
        else:
            self._park(i)

    def _hand_off(self, i: int, events: list[str]) -> None:
        left = list(self.routes[i])
        self.routes[i].clear()
        if not left:
            return
        if self.task is None or self.task.kind != "survey":
            self.failed = f"robot_{i} stopped before reaching {fmt(left[-1])}"
            return
        others = [j for j in self.active_agents() if j != i]
        if not others:
            self.failed = "no rover left to finish the survey"
            return
        self._reallocate(left, others, events, covering=i)

    def _reallocate(
        self, sites: list[Cell], to: list[int], events: list[str], covering: int | None = None
    ) -> None:
        """Append ``sites`` to the routes of rovers ``to`` (balanced, from their route ends)."""
        if not sites:
            return
        if not to:
            for c in sites:
                self.pending_sites.remove(c)
            events.append("nobody left to visit " + ", ".join(fmt(c) for c in sites))
            return
        already = {c for j in to for c in self.routes[j]}
        sites = [c for c in sites if c not in already]  # someone is already headed there
        if not sites:
            return
        ends = {j: (self.routes[j][-1] if self.routes[j] else self.env.robots[j].pos) for j in to}
        for j, extra in allocate_sites(ends, sites).items():
            if not extra:
                continue
            was_idle = not self.routes[j]
            self.routes[j].extend(extra)
            why = f" (covering for robot_{covering})" if covering is not None else ""
            self.instructions[j] = (
                "Team survey: visit " + " then ".join(fmt(c) for c in self.routes[j]) + why + "."
            )
            if was_idle:
                self._next_goal(j)
            events.append(f"robot_{j} takes over {', '.join(fmt(c) for c in extra)}")

    def _refresh_obs(self) -> None:
        """Re-read masks and windows after goals or positions changed outside ``env.step``."""
        for i in range(self.n_agents):
            self._raw[i] = self.env._obs_for(i)

    def _check_cell(self, cell: Cell, agents: list[int], endpoint: bool = True) -> None:
        terrain = self.env.terrain
        if not terrain.in_bounds(cell):
            raise ValueError(
                f"{fmt(cell)} is off the map (rows 0..{self.env.height - 1}, "
                f"cols 0..{self.env.width - 1})"
            )
        if not endpoint:
            return
        if terrain.types[cell] == BIG_ROCK:
            raise ValueError(f"{fmt(cell)} is a boulder; pick a cell next to it")
        if not any(
            shortest_cost_path_exists(self.env.rules, terrain, self.env.robots[i].pos, cell)
            for i in agents
        ):
            raise ValueError(f"no rover can reach {fmt(cell)} under the movement rules")

    def _centroid(self, agents: list[int]) -> Cell:
        rows = [self.env.robots[i].pos[0] for i in agents]
        cols = [self.env.robots[i].pos[1] for i in agents]
        return round(float(np.mean(rows))), round(float(np.mean(cols)))

    def _spread_cells(self, agents: list[int]) -> dict[int, Cell]:
        """One sector per rover (a near-square grid of sectors); match rovers to sectors."""
        env, n = self.env, len(agents)
        cols = math.ceil(math.sqrt(n))
        rows = math.ceil(n / cols)
        centers = [
            (int((r + 0.5) * env.height / rows), int((c + 0.5) * env.width / cols))
            for r in range(rows)
            for c in range(cols)
        ][:n]
        free = [tuple(map(int, c)) for c in np.argwhere(env.terrain.types != BIG_ROCK)]
        others = {env.robots[j].pos for j in range(self.n_agents) if j not in agents}
        targets: list[Cell] = []
        for ctr in centers:
            for cell in sorted(free, key=lambda c, ctr=ctr: manhattan(c, ctr)):
                if cell in targets or cell in others:
                    continue
                if any(
                    shortest_cost_path_exists(env.rules, env.terrain, env.robots[i].pos, cell)
                    for i in agents
                ):
                    targets.append(cell)
                    break
        pos = {i: env.robots[i].pos for i in agents}
        perms = (
            itertools.permutations(targets)
            if n <= 6
            else iter([tuple(targets)])  # big teams: keep sector order
        )
        best = min(
            perms,
            key=lambda p: (
                max(manhattan(pos[i], c) for i, c in zip(agents, p, strict=True)),
                sum(manhattan(pos[i], c) for i, c in zip(agents, p, strict=True)),
            ),
        )
        return dict(zip(agents, best, strict=True))


# ------------------------------------------------------------------ per-rover policies


class TeamAStarPolicy:
    """A* for one rover of a team: replans on that rover's current view (teammates blocked)."""

    name = "astar"

    def __init__(self, role: RoverTeamRole, agent: int, damage_weight: float = 4.0) -> None:
        self.role, self.agent, self.damage_weight = role, agent, damage_weight

    def reset(self) -> None:
        pass

    def act(self, obs: Observation, legal_mask: np.ndarray) -> Decision:
        view = self.role.env.view(self.agent)
        a = AStarExpert(view, damage_weight=self.damage_weight).next_action()
        return Decision(a if legal_mask[a] else WAIT)


def make_agent_policy(policy_cfg: dict[str, Any], role: RoverTeamRole, agent: int) -> AgentPolicy:
    """One policy per rover. Same weights for every rover (decentralized execution)."""
    import apps.robot_grid.policies  # noqa: F401  (registers the backends)

    cfg = dict(policy_cfg)
    if cfg.get("backend") == "astar":
        return TeamAStarPolicy(role, agent, cfg.get("damage_weight", 4.0))
    if cfg.get("backend") == "masked_ppo":
        cfg.setdefault("run_prefix", "robot_sim3d")
    if cfg.get("backend") == "mock":
        cfg["seed"] = cfg.get("seed", 0) + agent
    return make_policy(cfg)


def make_team_role(cfg: dict[str, Any]) -> RoverTeamRole:
    """Config factory (``hci.team_role: apps.robot_sim3d.mission:make_team_role``)."""
    return RoverTeamRole(
        env_cfg=cfg.get("env", {}),
        history_len=cfg.get("hci", {}).get("recent", 3),
        allocation=cfg.get("allocation", "balanced"),
    )
