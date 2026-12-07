"""MuJoCo scene and motion-primitive execution for the Phase 2 / Phase 3 robots.

Each robot is a small rover whose base has four joints (slide x, slide y, slide z, yaw hinge)
plus a pitch hinge, all driven by position actuators. A motion primitive (walk, crawl, climb,
jump, wait) is a short trajectory for those targets; MuJoCo integrates the dynamics and resolves
contacts between the rover and the terrain while it runs. The policy still chooses one discrete
primitive per step: this is the usual "high-level policy over low-level controllers" split.

What the physics is *not* (yet): a wheel/leg gait. The base is position-controlled, so the
rover follows the primitive unless contact forces stop it, and the env reads its final cell
back from the simulated pose.

Coordinates: column c -> world x = c * CELL, row r -> world y = -r * CELL (north = +y).
"""

import math
from collections.abc import Callable, Sequence

import mujoco
import numpy as np

from apps.robot_grid.rules import CLIMB, CRAWL, JUMP, TERRAINS, WAIT, decode_action
from apps.robot_sim3d.terrain import CELL, Terrain3D

TERRAIN_RGBA = {
    "soil": (0.62, 0.40, 0.24, 1),
    "bedrock": (0.45, 0.45, 0.50, 1),
    "sand": (0.90, 0.78, 0.48, 1),
    "big_rock": (0.62, 0.40, 0.24, 1),  # ground under a boulder looks like soil
}
BOULDER_RGBA = (0.24, 0.18, 0.15, 1)
FRICTION = {"soil": 0.9, "bedrock": 1.0, "sand": 0.35, "big_rock": 0.9}
ROBOT_RGBA = ((0.15, 0.45, 1.0, 1), (1.0, 0.45, 0.1, 1), (0.6, 0.25, 0.9, 1), (0.1, 0.75, 0.7, 1))
RIDE = 0.15  # base height above the surface it stands on (wheel radius + clearance)
DT = 0.004
FRAME_DT = 1 / 30

Frame = Callable[["RobotSim"], None]


def cell_to_xy(cell: tuple[int, int]) -> tuple[float, float]:
    return cell[1] * CELL, -cell[0] * CELL


def xy_to_cell(x: float, y: float) -> tuple[int, int]:
    return int(round(-y / CELL)), int(round(x / CELL))


def heading_of(direction: tuple[int, int]) -> float:
    """Yaw (rad) for a (drow, dcol) direction: east 0, north pi/2."""
    return math.atan2(-direction[0], direction[1])


def _robot_xml(i: int) -> str:
    r, g, b, a = ROBOT_RGBA[i % len(ROBOT_RGBA)]
    rgba = f"{r} {g} {b} {a}"
    wheels = "".join(
        f'<geom name="r{i}_wheel{k}" type="cylinder" size="0.08 0.035" pos="{x} {y} -0.07" '
        f'euler="90 0 0" rgba="0.1 0.1 0.1 1" friction="1 0.01 0.001"/>'
        for k, (x, y) in enumerate(((0.17, 0.19), (0.17, -0.19), (-0.17, 0.19), (-0.17, -0.19)))
    )
    # ego camera: on the mast, looking forward (+x) and 25 degrees down
    p = math.radians(25)
    fx, fz = math.cos(p), -math.sin(p)
    xy = f"0 -1 0 {-fz:.4f} 0 {fx:.4f}"
    return f"""
    <body name="r{i}" pos="0 0 0">
      <joint name="r{i}_x" type="slide" axis="1 0 0" damping="40"/>
      <joint name="r{i}_y" type="slide" axis="0 1 0" damping="40"/>
      <joint name="r{i}_z" type="slide" axis="0 0 1" damping="40"/>
      <joint name="r{i}_yaw" type="hinge" axis="0 0 1" damping="5"/>
      <joint name="r{i}_pitch" type="hinge" axis="0 1 0" damping="5" range="-0.8 0.8"/>
      <geom name="r{i}_chassis" type="box" size="0.22 0.15 0.06" rgba="{rgba}" mass="4"/>
      <geom type="box" size="0.08 0.12 0.03" pos="0.1 0 0.09" rgba="0.9 0.9 0.95 1" mass="0.2"/>
      <geom type="cylinder" size="0.015 0.12" pos="-0.12 0 0.18" rgba="0.8 0.8 0.8 1" mass="0.1"/>
      <geom type="sphere" size="0.035" pos="-0.12 0 0.31" rgba="{rgba}" mass="0.05"/>
      {wheels}
      <camera name="r{i}_ego" pos="0.24 0 0.16" xyaxes="{xy}" fovy="80"/>
    </body>"""


def _actuators(i: int) -> str:
    return "".join(
        f'<position name="r{i}_{j}_act" joint="r{i}_{j}" kp="{kp}" kv="{kv}" '
        f'forcerange="-{fr} {fr}"/>'
        for j, kp, kv, fr in (
            ("x", 4000, 300, 2000),
            ("y", 4000, 300, 2000),
            ("z", 6000, 400, 4000),
            ("yaw", 300, 30, 200),
            ("pitch", 300, 30, 200),
        )
    )


def build_xml(terrain: Terrain3D, n_robots: int) -> str:
    h, w = terrain.shape
    geoms = []
    for r in range(h):
        for c in range(w):
            x, y = cell_to_xy((r, c))
            t = TERRAINS[terrain.types[r, c]]
            g = float(terrain.ground[r, c])
            half = (g + 0.4) / 2
            rgba = " ".join(map(str, TERRAIN_RGBA[t]))
            geoms.append(
                f'<geom name="cell_{r}_{c}" type="box" size="{CELL / 2} {CELL / 2} {half:.3f}" '
                f'pos="{x} {y} {g - half:.3f}" rgba="{rgba}" friction="{FRICTION[t]} 0.01 0.001"/>'
            )
            if terrain.rock[r, c] > 0:
                rh = float(terrain.rock[r, c])
                geoms.append(
                    f'<geom name="rock_{r}_{c}" type="box" size="0.43 0.41 {rh / 2:.3f}" '
                    f'pos="{x} {y} {g + rh / 2:.3f}" euler="0 0 {7 * ((r * 7 + c) % 5)}" '
                    f'rgba="{" ".join(map(str, BOULDER_RGBA))}"/>'
                )
    cx, cy = (w - 1) * CELL / 2, -(h - 1) * CELL / 2
    goals = "".join(
        f'<body name="goal{i}" mocap="true" pos="0 0 -5">'
        f'<geom type="cylinder" size="0.35 0.01" contype="0" conaffinity="0" '
        f'rgba="{ROBOT_RGBA[i % 4][0]} {ROBOT_RGBA[i % 4][1]} {ROBOT_RGBA[i % 4][2]} 0.55"/>'
        f'<geom type="cylinder" size="0.015 0.35" pos="0 0 0.35" contype="0" conaffinity="0" '
        f'rgba="0.9 0.9 0.9 1"/>'
        f'<geom type="box" size="0.12 0.005 0.07" pos="0.12 0 0.62" contype="0" conaffinity="0" '
        f'rgba="0.15 0.85 0.3 1"/></body>'
        for i in range(n_robots)
    )
    return f"""
<mujoco model="robot_sim3d">
  <option timestep="{DT}" gravity="0 0 -9.81"/>
  <visual><headlight ambient="0.35 0.35 0.35" diffuse="0.5 0.5 0.5"/>
    <quality shadowsize="4096"/><global offwidth="1920" offheight="1080"/></visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.55 0.7 0.9" rgb2="0.95 0.9 0.85"
      width="256" height="256"/>
    <texture name="floor" type="2d" builtin="checker" rgb1="0.35 0.32 0.3" rgb2="0.3 0.28 0.26"
      width="256" height="256"/>
    <material name="floor" texture="floor" texrepeat="20 20"/>
  </asset>
  <worldbody>
    <light pos="{cx} {cy - 4} 12" dir="0.2 0.35 -1" diffuse="0.8 0.78 0.72" castshadow="true"/>
    <geom name="floor" type="plane" size="40 40 0.1" pos="{cx} {cy} -0.4" material="floor"/>
    {"".join(geoms)}
    {"".join(_robot_xml(i) for i in range(n_robots))}
    {goals}
  </worldbody>
  <actuator>{"".join(_actuators(i) for i in range(n_robots))}</actuator>
</mujoco>"""


def _smooth(s: float) -> float:
    s = min(max(s, 0.0), 1.0)
    return s * s * (3 - 2 * s)


class RobotSim:
    """One MuJoCo world with ``n_robots`` rovers on ``terrain``."""

    def __init__(self, terrain: Terrain3D, n_robots: int = 1) -> None:
        self.terrain, self.n = terrain, n_robots
        self.model = mujoco.MjModel.from_xml_string(build_xml(terrain, n_robots))
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.qadr = [
            [m.jnt_qposadr[m.joint(f"r{i}_{j}").id] for j in ("x", "y", "z", "yaw", "pitch")]
            for i in range(n_robots)
        ]
        self.act = [
            [m.actuator(f"r{i}_{j}_act").id for j in ("x", "y", "z", "yaw", "pitch")]
            for i in range(n_robots)
        ]
        self.goal_mocap = [m.body(f"goal{i}").mocapid[0] for i in range(n_robots)]
        self.trails: list[list[np.ndarray]] = [[] for _ in range(n_robots)]
        self.labels: list[str] = ["" for _ in range(n_robots)]

    # ----------------------------------------------------------------- state
    def pose(self, i: int) -> np.ndarray:
        """[x, y, z, yaw, pitch] of robot i."""
        return np.array([self.data.qpos[a] for a in self.qadr[i]])

    def cell(self, i: int) -> tuple[int, int]:
        x, y = self.pose(i)[:2]
        return xy_to_cell(x, y)

    def place(self, i: int, cell: tuple[int, int], yaw: float = 0.0) -> None:
        x, y = cell_to_xy(cell)
        z = self.terrain.top(cell) + RIDE
        target = (x, y, z, yaw, 0.0)
        for a, v in zip(self.qadr[i], target, strict=True):
            self.data.qpos[a] = v
        for a, v in zip(self.act[i], target, strict=True):
            self.data.ctrl[a] = v
        self.data.qvel[:] = 0
        self.trails[i] = [np.array([x, y, z - RIDE + 0.02])]
        mujoco.mj_forward(self.model, self.data)

    def set_goal(self, i: int, cell: tuple[int, int]) -> None:
        x, y = cell_to_xy(cell)
        self.data.mocap_pos[self.goal_mocap[i]] = (x, y, self.terrain.top(cell) + 0.01)
        mujoco.mj_forward(self.model, self.data)

    def hide(self, i: int) -> None:
        """Park a finished robot's goal marker under the map."""
        self.data.mocap_pos[self.goal_mocap[i]] = (0, 0, -5)

    # ------------------------------------------------------------ primitives
    def _waypoints(self, i: int, action: int) -> tuple[list[Callable[[float], np.ndarray]], list]:
        """Trajectory segments (s in [0,1] -> target pose) and their durations."""
        x0, y0, z0, yaw0, _ = self.pose(i)
        start = self.cell(i)
        surf0 = self.terrain.top(start)
        if action == WAIT:
            hold = np.array([x0, y0, surf0 + RIDE, yaw0, 0.0])
            return [lambda s: hold], [0.4]
        kind, d = decode_action(action)
        dist = 2 if kind == JUMP else 1
        tgt = (start[0] + d[0] * dist, start[1] + d[1] * dist)
        x1, y1 = cell_to_xy(tgt)
        z1 = self.terrain.top(tgt) + RIDE
        z0 = surf0 + RIDE
        yaw1 = heading_of(d)
        dyaw = (yaw1 - yaw0 + math.pi) % (2 * math.pi) - math.pi
        yaw1 = yaw0 + dyaw
        segs: list[Callable[[float], np.ndarray]] = []
        durs: list[float] = []
        if abs(dyaw) > 1e-3:  # turn in place first
            segs.append(lambda s: np.array([x0, y0, z0, yaw0 + dyaw * _smooth(s), 0.0]))
            durs.append(0.25 + 0.15 * abs(dyaw))

        def lerp(a: float, b: float, s: float) -> float:
            return a + (b - a) * _smooth(s)

        if kind == JUMP:
            mid = (start[0] + d[0], start[1] + d[1])
            apex = max(z0, z1, self.terrain.top(mid) + RIDE) + 0.45

            def arc(s: float) -> np.ndarray:
                xy = (x0 + (x1 - x0) * s, y0 + (y1 - y0) * s)
                base = z0 + (z1 - z0) * s
                bump = 4 * s * (1 - s) * (apex - (z0 + z1) / 2)
                return np.array([*xy, base + bump, yaw1, -0.25 * math.cos(math.pi * s)])

            segs.append(arc)
            durs.append(0.7)
            return segs, durs

        top = max(z0, z1) + (0.06 if kind == CLIMB else 0.03)
        pitch = -0.35 if kind == CLIMB and z1 > z0 else 0.0
        if kind == CRAWL:
            top = max(z0, z1) + 0.01
        lift_t, move_t, settle_t = (0.5, 0.9, 0.35) if kind == CLIMB else (0.15, 0.55, 0.15)
        if kind == CRAWL:
            move_t = 1.0
        segs.append(lambda s: np.array([x0, y0, lerp(z0, top, s), yaw1, pitch * _smooth(s)]))
        durs.append(lift_t)
        segs.append(
            lambda s: np.array(
                [lerp(x0, x1, s), lerp(y0, y1, s), top, yaw1, pitch * (1 - _smooth(s))]
            )
        )
        durs.append(move_t)
        segs.append(lambda s: np.array([x1, y1, lerp(top, z1, s), yaw1, 0.0]))
        durs.append(settle_t)
        return segs, durs

    def execute(
        self,
        moves: Sequence[tuple[int, int]],
        on_frame: Frame | None = None,
        settle: float = 0.15,
    ) -> list[tuple[int, int]]:
        """Run primitives for several robots at once: ``moves`` = [(robot, action), ...].

        Robots move simultaneously; each follows its own trajectory and holds its final pose
        once done. Returns each moving robot's final cell, read from the simulated pose.
        """
        plans = []
        for i, a in moves:
            segs, durs = self._waypoints(i, a)
            plans.append((i, segs, durs, sum(durs)))
        total = max((p[3] for p in plans), default=0.0) + settle
        steps = int(total / DT)
        frame_every = max(1, int(FRAME_DT / DT))
        for k in range(steps):
            t = k * DT
            for i, segs, durs, _ in plans:
                acc = 0.0
                target = segs[-1](1.0)
                for seg, dur in zip(segs, durs, strict=True):
                    if t < acc + dur:
                        target = seg((t - acc) / dur)
                        break
                    acc += dur
                for a, v in zip(self.act[i], target, strict=True):
                    self.data.ctrl[a] = v
            mujoco.mj_step(self.model, self.data)
            if k % 8 == 0:
                for i, *_ in plans:
                    x, y, z = self.pose(i)[:3]
                    p = np.array([x, y, z - RIDE + 0.02])
                    if np.linalg.norm(p - self.trails[i][-1]) > 0.12:
                        self.trails[i].append(p)
            if on_frame is not None and k % frame_every == 0:
                on_frame(self)
        return [self.cell(i) for i, _ in moves]
