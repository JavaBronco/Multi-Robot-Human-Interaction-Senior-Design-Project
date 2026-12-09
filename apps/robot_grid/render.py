"""Grid -> RGB images for the VLA. Phase 2 replaces ``GridRenderer`` with a simulated camera.

Anything with ``__call__(env) -> uint8 (H, W, 3)`` works as a renderer; the observation adapter
never looks at the grid itself, so the image is the only visual interface to the policy.
"""

from typing import Protocol

import numpy as np

from apps.robot_grid.env import RobotGridEnv
from apps.robot_grid.rules import TERRAINS

VLA_IMAGE_SIZE = 224  # OpenVLA's input resolution (prism-dinosiglip-224px backbone)

TERRAIN_COLORS = {  # roughly Mars-like, but chosen to stay distinct for the vision encoder
    "soil": (176, 112, 64),
    "bedrock": (110, 110, 120),
    "sand": (230, 200, 120),
    "big_rock": (50, 35, 30),
}
OUT_OF_BOUNDS = (0, 0, 0)
ROBOT = (40, 120, 255)
GOAL = (40, 210, 70)
ARROW = (255, 40, 200)
GRID_LINE = (25, 25, 25)

_PALETTE = np.array([TERRAIN_COLORS[t] for t in TERRAINS], dtype=np.uint8)


class Renderer(Protocol):
    def __call__(self, env: RobotGridEnv) -> np.ndarray: ...


def _paint_cells(cells: np.ndarray, size: int) -> tuple[np.ndarray, float]:
    """(k, k, 3) cell colours -> (size, size, 3) nearest-neighbour upscale with grid lines."""
    k = cells.shape[0]
    idx = np.arange(size) * k // size
    img = cells[idx][:, idx].copy()
    cell = size / k
    edges = np.unique((np.arange(1, k) * cell).astype(int))
    img[edges, :] = GRID_LINE
    img[:, edges] = GRID_LINE
    return img, cell


def _disc(img: np.ndarray, cy: float, cx: float, radius: float, color: tuple[int, int, int]):
    yy, xx = np.ogrid[: img.shape[0], : img.shape[1]]
    img[(yy - cy) ** 2 + (xx - cx) ** 2 <= radius**2] = color


def _ring(img, cy, cx, radius, width, color):
    yy, xx = np.ogrid[: img.shape[0], : img.shape[1]]
    d2 = (yy - cy) ** 2 + (xx - cx) ** 2
    img[(d2 <= radius**2) & (d2 >= (radius - width) ** 2)] = color


def _arrow(img, cy, cx, dy, dx, length, width, color):
    """Thick line from (cy, cx) along unit (dy, dx), with a filled disc as the arrow head."""
    for t in np.linspace(0, length, int(length) + 1):
        _disc(img, cy + dy * t, cx + dx * t, width / 2, color)
    _disc(img, cy + dy * length, cx + dx * length, width * 1.2, color)


def render_window(env: RobotGridEnv, size: int = VLA_IMAGE_SIZE) -> np.ndarray:
    """Egocentric view: the (2r+1)^2 window the robot sees, robot in the centre.

    Robot = blue disc, goal (if visible) = green ring, magenta arrow = direction to the goal.
    Off-grid cells are black.
    """
    r = env.view_radius
    k = 2 * r + 1
    cells = np.zeros((k, k, 3), dtype=np.uint8)
    cells[:] = OUT_OF_BOUNDS
    goal_cell = None
    for i in range(k):
        for j in range(k):
            gr, gc = env.pos[0] + i - r, env.pos[1] + j - r
            if 0 <= gr < env.height and 0 <= gc < env.width:
                cells[i, j] = _PALETTE[env.grid[gr, gc]]
                if (gr, gc) == env.goal:
                    goal_cell = (i, j)
    img, cell = _paint_cells(cells, size)
    if goal_cell is not None:
        _ring(
            img,
            (goal_cell[0] + 0.5) * cell,
            (goal_cell[1] + 0.5) * cell,
            cell * 0.42,
            cell * 0.14,
            GOAL,
        )
    centre = (r + 0.5) * cell
    dy, dx = env.goal[0] - env.pos[0], env.goal[1] - env.pos[1]
    norm = float(np.hypot(dy, dx))
    if norm > 0:
        _arrow(img, centre, centre, dy / norm, dx / norm, cell * 1.3, cell * 0.12, ARROW)
    _disc(img, centre, centre, cell * 0.28, ROBOT)
    return img


def render_full_map(env: RobotGridEnv, cell_px: int = 24) -> np.ndarray:
    """Whole map for debugging and Q&A logs (the policy never sees this)."""
    img, cell = _paint_cells(_PALETTE[env.grid], cell_px * max(env.height, env.width))
    img = img[: env.height * cell_px, : env.width * cell_px]
    gy, gx = (env.goal[0] + 0.5) * cell_px, (env.goal[1] + 0.5) * cell_px
    _ring(img, gy, gx, cell_px * 0.42, cell_px * 0.14, GOAL)
    _disc(img, (env.pos[0] + 0.5) * cell_px, (env.pos[1] + 0.5) * cell_px, cell_px * 0.28, ROBOT)
    return img


class GridRenderer:
    """Default Phase 1 renderer: egocentric window at the VLA's input size."""

    def __init__(self, size: int = VLA_IMAGE_SIZE) -> None:
        self.size = size

    def __call__(self, env: RobotGridEnv) -> np.ndarray:
        return render_window(env, self.size)
