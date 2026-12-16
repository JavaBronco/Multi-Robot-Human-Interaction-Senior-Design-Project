"""Record the peer-review demo video.

    MUJOCO_GL=egl python -m apps.robot_sim3d.showcase          # Linux server
    python -m apps.robot_sim3d.showcase                         # macOS

Three scenes, physics on throughout:
  1. Phase 2, one rover driven by the trained masked-PPO policy (falls back to ``log_rules``).
     The side panel shows the rover camera and the action log, with the chosen action marked.
  2. Phase 2 again, driven by the text-only ``log_rules`` agent: same log, no image, no map.
  3. Phase 3, a team of three: cooperative replanning, then a human HCI command sends the
     whole team to one spot ("group goal").

Writes ``runs/showcase/robot_sim3d_showcase.mp4`` plus a few still frames.
"""

import argparse
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import apps.robot_grid.policies  # noqa: F401
from apps.robot_grid.expert import AStarExpert
from apps.robot_grid.rules import ACTION_NAMES
from apps.robot_sim3d.multi import MultiRobotSim3DEnv, agent_observation
from apps.robot_sim3d.render import ShowcaseRecorder, font
from apps.robot_sim3d.role import Sim3DRole
from core.embodied.agent_policy import make_policy
from core.interfaces.env_api import EVAL_SEED_START
from core.run_logger import RUNS_ROOT


def chosen_number(obs, action: int) -> int | None:
    for k, c in enumerate(obs.actions, start=1):
        if c.action == action:
            return k
    return None


def title_card(rec: ShowcaseRecorder, lines: list[str], seconds: float = 2.5) -> None:
    img = Image.new("RGB", (rec.width, rec.height), (18, 20, 26))
    d = ImageDraw.Draw(img)
    big, small = font(40), font(22)
    y = rec.height // 2 - 30 * len(lines)
    for k, line in enumerate(lines):
        f = big if k == 0 else small
        w = d.textlength(line, font=f)
        d.text(
            ((rec.width - w) / 2, y),
            line,
            font=f,
            fill=(235, 235, 240) if k == 0 else (170, 180, 200),
        )
        y += 60 if k == 0 else 36
    frame = np.asarray(img)
    rec.frames += [frame] * int(seconds * 30)


def single_scene(rec: ShowcaseRecorder, backend: str, seed: int, title: str) -> dict:
    role = Sim3DRole(env_cfg={"physics": True})
    if backend == "masked_ppo":
        policy = make_policy({"backend": "masked_ppo", "run_prefix": "robot_sim3d"})
    else:
        policy = make_policy({"backend": backend}, role=role)
    obs = role.reset(scenario_seed=seed)
    sim = role.env.sim
    role.env.on_frame = rec.frame
    rec.panel.robots, rec.panel.title = (0,), title
    rec.panel.log, rec.panel.chosen, rec.panel.footer = obs.action_log, None, f"map seed {seed}"
    rec._look = None
    rec.hold(sim, 1.0)
    energy = 0.0
    while True:
        d = policy.act(obs, role.legal_mask())
        rec.panel.log, rec.panel.chosen = obs.action_log, chosen_number(obs, d.action)
        rec.panel.footer = f"step {role.env.steps + 1}: {ACTION_NAMES[d.action]}"
        res = role.step(d.action)
        energy += res.info["energy_used"]
        obs = res.obs
        if res.done:
            break
    rec.panel.log, rec.panel.chosen = obs.action_log, None
    rec.panel.footer = (
        f"{'GOAL REACHED' if res.success else 'failed'} in {role.env.steps} steps, "
        f"energy {energy:.0f}"
    )
    rec.hold(role.env.sim, 2.0)
    return {"success": res.success, "steps": role.env.steps}


def team_scene(rec: ShowcaseRecorder, seed: int, regroup_after: int = 6) -> dict:
    env = MultiRobotSim3DEnv(n_robots=3, physics=True)
    obs, _ = env.reset(options={"scenario_seed": seed})
    env.on_frame = rec.frame
    rec.panel.robots, rec.panel.title = (0, 1, 2), "Phase 3: team of 3 rovers"
    rec._look = None
    hist = {a: deque(maxlen=2) for a in env.agents}
    regrouped = False
    human = ""
    rec.panel.log = agent_observation(env, 0, obs["robot_0"]).action_log
    rec.hold(env.sim, 1.0)
    while env.agents:
        if not regrouped and env.steps == regroup_after:
            center = (env.height // 2, env.width // 2)
            env.set_group_goal(center)
            regrouped = True
            human = f"HUMAN: 'everyone regroup at {center}'"
        acts = {a: AStarExpert(env.view(env.idx(a))).next_action() for a in env.agents}
        lines = [human] if human else []
        for i, r in enumerate(env.robots):
            name = ("blue", "orange", "purple")[i]
            a = f"robot_{i}"
            what = ACTION_NAMES[acts[a]] if a in acts else ("at goal" if r.success else "stopped")
            lines.append(f"robot_{i} ({name}): {what}")
        if "robot_0" in env.agents:
            o0 = agent_observation(env, 0, obs["robot_0"], tuple(hist["robot_0"]))
            log0 = o0.action_log
            rec.panel.chosen = chosen_number(o0, acts["robot_0"])
        else:
            log0, rec.panel.chosen = "", None
        rec.panel.log = "\n".join(lines) + ("\n\nrobot_0's action log:\n" + log0 if log0 else "")
        rec.panel.footer = f"team step {env.steps + 1}"
        for a, act in acts.items():
            hist[a].append(f"{ACTION_NAMES[act]} (ok)")
        obs, _, _, _, _ = env.step(acts)
    team = all(r.success for r in env.robots)
    rec.panel.chosen = None
    rec.panel.log = "\n".join(
        f"robot_{i}: {'at goal' if r.success else 'did not finish'}"
        for i, r in enumerate(env.robots)
    )
    rec.panel.footer = f"{'TEAM SUCCESS' if team else 'team failed'} in {env.steps} steps"
    rec.hold(env.sim, 2.0)
    return {"team_success": team, "steps": env.steps}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(RUNS_ROOT / "showcase"))
    ap.add_argument("--seed", type=int, default=EVAL_SEED_START + 11)
    ap.add_argument("--team-seed", type=int, default=EVAL_SEED_START + 4)
    args = ap.parse_args()
    out = Path(args.out)
    rec = ShowcaseRecorder()
    title_card(
        rec,
        [
            "Multi-Robot / Human Interaction",
            "Phase 2: 3D terrain in MuJoCo",
            "Shared action-log input (same format as the Pokemon agent)",
        ],
    )
    try:
        r1 = single_scene(rec, "masked_ppo", args.seed, "Phase 2: masked PPO rover")
    except FileNotFoundError:
        r1 = single_scene(rec, "log_rules", args.seed, "Phase 2: action-log agent")
    stills = [rec.frames[-45]]
    title_card(rec, ["Text-only agent", "Reads only the action log: no image, no map"], 2.0)
    r2 = single_scene(rec, "log_rules", args.seed + 1, "Phase 2: text-only agent")
    stills.append(rec.frames[-45])
    title_card(
        rec, ["Phase 3: multi-robot", "Teammates block cells; a human sends a group goal"], 2.0
    )
    r3 = team_scene(rec, args.team_seed)
    stills.append(rec.frames[-45])
    path = rec.save(out / "robot_sim3d_showcase.mp4")
    for k, f in enumerate(stills):
        Image.fromarray(f).save(out / f"still_{k + 1}.png")
    print(f"wrote {path} ({len(rec.frames) / 30:.1f} s)", r1, r2, r3)


if __name__ == "__main__":
    main()
