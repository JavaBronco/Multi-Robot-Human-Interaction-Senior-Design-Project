"""Rover team missions -> ``DecisionRecord`` dataset (the robot half of the joint model's data).

Each episode is a held-out-style map with a random human command given as text (survey 4-6
sites, spread out, regroup, or a survey redirected mid-way). Every rover decision the A* expert
makes is recorded with the action log the rover was prompted with; ``--images`` also stores the
rover's 224x224 mast camera (runs MuJoCo, slower). Idle rovers are not recorded (nothing to
decide). Splits are by map seed, so test maps are never seen in training.

    python -m apps.robot_sim3d.export_records --out data/joint --episodes 200 --split train
    python -m apps.robot_sim3d.export_records --out data/joint --episodes 50 --split test
"""

import argparse
from typing import Any

import numpy as np

from apps.robot_grid.rules import N_ACTIONS
from apps.robot_grid.vla.splits import split_seeds
from apps.robot_sim3d.eval_missions import as_text, random_cells
from apps.robot_sim3d.mission import RoverTeamRole, TeamAStarPolicy
from core.embodied.records import RecordWriter, make_record
from core.embodied.types import Decision, Observation
from core.hci.team import TeamHCIController

MISSION_MIX = ("survey", "survey", "spread", "regroup", "retask")


class RecordingExpert:
    """Wraps a rover's A* policy; writes a record for every decision it makes."""

    name = "astar"

    def __init__(self, role: RoverTeamRole, agent: int, writer: RecordWriter, state: dict) -> None:
        self.expert = TeamAStarPolicy(role, agent)
        self.role, self.agent, self.writer, self.state = role, agent, writer, state
        self.renderer = state.get("renderer")

    def reset(self) -> None:
        pass

    def act(self, obs: Observation, legal_mask: np.ndarray) -> Decision:
        d = self.expert.act(obs, legal_mask)
        image = None
        if self.renderer is not None and self.role.env.sim is not None:
            image = self.renderer.render_sim(self.role.env.sim, self.agent)
        st = self.state
        rec = make_record(
            obs,
            d.action,
            episode_id=f"seed{st['seed']}",
            step=st["step"],
            split=st["split"],
            expert="astar",
            n_actions=N_ACTIONS,
            meta={
                "robot": self.agent,
                "scenario_seed": st["seed"],
                "mission": st["mission"],
                "command": st["command"],
                "team_step": len(st["ctl"].records),
            },
        )
        st["step"] += 1
        self.writer.write(rec, image)
        return d


def export(
    out: str, split: str, episodes: int, n_robots: int = 3, images: bool = False
) -> dict[str, Any]:
    writer = RecordWriter(out)
    renderer = None
    if images:
        from apps.robot_sim3d.render import EgoRenderer

        renderer = EgoRenderer(224)
    role = RoverTeamRole(env_cfg={"n_robots": n_robots, "physics": images})
    state: dict[str, Any] = {"split": split, "renderer": renderer}
    ctl = TeamHCIController(role, lambda i: RecordingExpert(role, i, writer, state))
    state["ctl"] = ctl
    missions: dict[str, int] = {}
    for k, seed in enumerate(split_seeds(split, episodes)):
        mission = MISSION_MIX[k % len(MISSION_MIX)]
        rng = np.random.default_rng(seed)
        ctl.reset(seed)
        if mission in ("survey", "retask"):
            command = "survey " + as_text(random_cells(role, rng, int(rng.integers(4, 7))))
        elif mission == "spread":
            command = "spread out"
        else:
            command = "regroup at " + as_text(random_cells(role, rng, 1))
        state.update(seed=seed, step=0, mission=mission, command=command)
        if not ctl.command(command).ok:
            continue
        missions[mission] = missions.get(mission, 0) + 1
        while not ctl.episode_over and not ctl.mission_complete:
            if mission == "retask" and len(ctl.records) == 4:
                state["command"] = "regroup at " + as_text(random_cells(role, rng, 1))
                ctl.command(state["command"])
            if not any(not role.is_idle(i) for i in role.active_agents()):
                break
            ctl.tick()
    writer.close()
    return {"records": writer.count, "episodes": episodes, "missions": missions}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--out", default="data/joint")
    ap.add_argument("--split", default="train", choices=("train", "val", "test"))
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--n-robots", type=int, default=3)
    ap.add_argument("--images", action="store_true", help="store each rover's camera (MuJoCo)")
    args = ap.parse_args()
    print(export(args.out, args.split, args.episodes, args.n_robots, args.images))


if __name__ == "__main__":
    main()
