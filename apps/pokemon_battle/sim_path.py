"""Find the Pokémon team's simulator checkout and make its packages importable."""

import os
import sys
from pathlib import Path

_DEFAULT = Path(__file__).resolve().parents[3] / "Poke-Battle-Sim"


def sim_root(path: str | Path | None = None) -> Path:
    """``path``, else ``$POKE_BATTLE_SIM``, else ``../Poke-Battle-Sim`` next to this repo."""
    root = Path(path or os.environ.get("POKE_BATTLE_SIM") or _DEFAULT).resolve()
    if not (root / "battle" / "battle_runner.py").exists():
        raise FileNotFoundError(
            f"Poke-Battle-Sim not found at {root}; set POKE_BATTLE_SIM or pokemon.sim_path"
        )
    return root


def use_sim(path: str | Path | None = None) -> Path:
    """Put the simulator on ``sys.path`` (its packages are ``battle`` and ``agents``)."""
    root = sim_root(path)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root
