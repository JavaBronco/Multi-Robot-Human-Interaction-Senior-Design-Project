"""Existing masked-PPO agent behind ``AgentPolicy`` (baseline and expert)."""

from pathlib import Path

import numpy as np
import torch

from core.agent.policy import obs_to_tensor
from core.embodied.agent_policy import register_policy
from core.embodied.types import Decision, Observation
from core.interfaces.env_api import ACTION_MASK_KEY
from core.registry import load_app
from core.run_logger import RUNS_ROOT, load_checkpoint
from core.train import build_policy


def latest_robot_checkpoint(root: Path = RUNS_ROOT, run_prefix: str = "robot_grid") -> Path:
    """Newest ``runs/<run_prefix>*/checkpoints/final.pt`` (other apps' runs are skipped)."""
    ckpts = list(root.glob(f"{run_prefix}*/checkpoints/final.pt"))
    if not ckpts:
        raise FileNotFoundError(f"no {run_prefix} runs under {root}/; run core.train first")
    return max(ckpts, key=lambda p: p.stat().st_mtime)


class MaskedPPOPolicy:
    """Reads ``obs.raw`` (the env's native window/status), not the image."""

    name = "masked_ppo"

    def __init__(
        self,
        checkpoint: str | Path = "latest",
        deterministic: bool = True,
        seed: int = 0,
        run_prefix: str = "robot_grid",
    ) -> None:
        if str(checkpoint) == "latest":
            checkpoint = latest_robot_checkpoint(run_prefix=run_prefix)
        ckpt = load_checkpoint(Path(checkpoint))
        cfg = ckpt["config"]
        app = load_app(cfg["app"])
        env = app.make_env(cfg.get("env", {}), None)
        self.policy = build_policy(cfg, app, env).eval()
        self.policy.load_state_dict(ckpt["policy"])
        self.deterministic = deterministic
        self.rng = np.random.default_rng(seed)
        self.checkpoint = Path(checkpoint)

    def reset(self) -> None:
        pass

    def act(self, obs: Observation, legal_mask: np.ndarray) -> Decision:
        if obs.raw is None:
            raise ValueError("MaskedPPOPolicy needs Observation.raw (the env's native obs)")
        raw = dict(obs.raw)
        raw[ACTION_MASK_KEY] = np.asarray(legal_mask)
        batch = obs_to_tensor({k: np.asarray(v)[None] for k, v in raw.items()}, torch.device("cpu"))
        with torch.no_grad():
            dist = self.policy.distribution(batch)
            probs = dist.probs[0].double().numpy()
            unmasked = torch.softmax(self.policy(batch)[0][0], -1).double().numpy()
        best_any = int(unmasked.argmax())
        if self.deterministic:
            action = int(probs.argmax())
        else:
            action = int(self.rng.choice(len(probs), p=probs / probs.sum()))
        return Decision(action, illegal_attempt=not legal_mask[best_any])


@register_policy("masked_ppo")
def make_masked_ppo(
    checkpoint: str = "latest",
    deterministic: bool = True,
    seed: int = 0,
    run_prefix: str = "robot_grid",
    **_,
):
    return MaskedPPOPolicy(checkpoint, deterministic, seed, run_prefix)
