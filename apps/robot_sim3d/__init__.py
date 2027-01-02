"""Robot navigation, Phase 2: 3D terrain in MuJoCo. Registers ``APP`` for core/.

Training uses ``physics: false`` (rule-filter outcomes, fast); evaluation and demos turn the
MuJoCo rover on. The Phase 1 CNN+MLP encoder is reused: it reads any (C, k, k) window.
"""

from apps.robot_grid.encoder import GridEncoder
from apps.robot_sim3d.env import RobotSim3DEnv
from core.registry import AppSpec

APP = AppSpec(
    name="robot_sim3d",
    make_env=lambda env_cfg, pool: RobotSim3DEnv(**env_cfg),
    make_encoder=lambda obs_space, enc_cfg: GridEncoder(obs_space, **enc_cfg),
)
