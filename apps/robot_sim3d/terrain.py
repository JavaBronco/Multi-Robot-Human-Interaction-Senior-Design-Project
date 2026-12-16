"""Seeded procedural 3D terrain: a terrain type and a ground height for every cell.

Heights come from a few smooth random bumps (hills and dips), quantized to 5 cm so the rule
filter's thresholds behave predictably. ``big_rock`` cells are boulders standing on the ground.
"""

from dataclasses import dataclass, field

import numpy as np

from apps.robot_grid.rules import BIG_ROCK, TERRAINS

CELL = 1.0  # metres per cell


@dataclass
class Terrain3D:
    """``types[r, c]`` index into ``TERRAINS``; ``ground[r, c]`` ground height (m);
    ``rock[r, c]`` boulder height above ground (0 if no boulder). ``blocked`` holds cells that
    are temporarily off-limits (other robots in the multi-robot env)."""

    types: np.ndarray
    ground: np.ndarray
    rock: np.ndarray
    blocked: set[tuple[int, int]] = field(default_factory=set)

    @property
    def shape(self) -> tuple[int, int]:
        return self.types.shape

    def top(self, cell: tuple[int, int]) -> float:
        """Height of the highest surface in the cell (boulder top if any)."""
        return float(self.ground[cell] + self.rock[cell])

    def in_bounds(self, cell: tuple[int, int]) -> bool:
        return 0 <= cell[0] < self.shape[0] and 0 <= cell[1] < self.shape[1]


def generate_terrain(
    rng: np.random.Generator,
    height: int,
    width: int,
    terrain_p: np.ndarray,
    hill_count: int = 4,
    hill_height: float = 0.45,
    rock_height: tuple[float, float] = (0.45, 0.8),
) -> Terrain3D:
    types = rng.choice(len(TERRAINS), size=(height, width), p=terrain_p)
    rr, cc = np.mgrid[0:height, 0:width]
    ground = np.zeros((height, width))
    for _ in range(hill_count):
        r0, c0 = rng.uniform(0, height), rng.uniform(0, width)
        sigma = rng.uniform(1.2, 2.5)
        amp = rng.uniform(-0.5, 1.0) * hill_height
        ground += amp * np.exp(-((rr - r0) ** 2 + (cc - c0) ** 2) / (2 * sigma**2))
    ground -= ground.min()
    ground = np.round(ground / 0.05) * 0.05
    rock = np.where(types == BIG_ROCK, rng.uniform(*rock_height, size=(height, width)), 0.0)
    rock = np.round(rock / 0.05) * 0.05
    return Terrain3D(types, ground, rock)
