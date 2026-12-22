"""Run a MiniVLA LIBERO checkpoint on LIBERO tasks, on an Apple Silicon Mac (or CUDA / CPU).

    .venv-libero/bin/python -m apps.libero.eval_libero --subset compose steps --trials 1

Follows Stanford's ``experiments/robot/libero/run_libero_eval.py`` (openvla-mini) exactly where it
matters for the score: the fixed LIBERO initial states, 10 settle steps, per-suite step limits,
the agent-view image flipped vertically and resized to 224 (Lanczos), the libero_90 action
statistics, and the gripper rescaled to [-1, 1], binarized and sign-flipped. Their script only
picks CUDA or CPU and imports TensorFlow; this one runs on MPS and needs neither.

Writes ``<out>/episodes.jsonl`` (one line per trial) and ``<out>/summary.md``.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from apps.libero.subsets import COMPOSE, MAX_STEPS, SUBSETS, WAIT_STEPS, StepTracker

REPO = "Stanford-ILIAD/minivla-libero90-prismatic"
CHECKPOINT = "checkpoints/step-122500-epoch-55-loss=0.0743.pt"  # their final step
UNNORM_KEY = "libero_90"
RESOLUTION = 224
DUMMY_ACTION = [0, 0, 0, 0, 0, 0, -1]


def libero_image(obs: dict) -> np.ndarray:
    """Agent-view frame as Stanford preprocesses it: vertical flip, Lanczos resize to 224."""
    from PIL import Image

    img = Image.fromarray(np.flipud(obs["agentview_image"]))
    return np.array(img.resize((RESOLUTION, RESOLUTION), Image.Resampling.LANCZOS).convert("RGB"))


def env_gripper(action: np.ndarray) -> np.ndarray:
    """Model gripper in [0,1] (0 = close) -> env gripper in {-1,+1} (+1 = close)."""
    a = np.array(action, dtype=float)
    a[-1] = -np.sign(2.0 * a[-1] - 1.0)
    return a


def load_libero_vla(device: str, precision: str = "auto", adapter: str | None = None):
    import torch
    from huggingface_hub import hf_hub_download

    from apps.joint.minivla import import_prismatic, resolve_device

    import_prismatic()
    from prismatic.models.load import load_vla

    ckpt = hf_hub_download(REPO, CHECKPOINT, local_files_only=True)
    vla = load_vla(ckpt, hf_token=None, load_for_training=False)
    if adapter:  # LoRA from apps.libero.finetune, merged into the language model
        from peft import PeftModel

        llm = PeftModel.from_pretrained(vla.llm_backbone.llm, adapter)
        vla.llm_backbone.llm = llm.merge_and_unload()
    device = resolve_device(device)
    if precision == "auto":
        precision = "float32" if device == "cpu" else "bfloat16"
    dtype = getattr(torch, precision)
    vla.to(device, dtype=dtype).eval()
    return vla, device, dtype


def predict(vla, device: str, dtype, image: np.ndarray, instruction: str) -> np.ndarray:
    """One 7-D action. Inputs are cast to the model dtype instead of using CUDA autocast."""
    import torch
    from PIL import Image
    from prismatic.models.vlms import PrismaticVLM

    pixels = vla.vision_backbone.get_image_transform()(Image.fromarray(image))
    pixels = {k: v[None].to(device, dtype) for k, v in pixels.items()}
    builder = vla.get_prompt_builder()
    builder.add_turn(
        role="human", message=f"What action should the robot take to {instruction.lower()}?"
    )
    tok = vla.llm_backbone.tokenizer
    ids = tok(builder.get_prompt(), truncation=True, return_tensors="pt").input_ids.to(device)
    n = vla.get_action_dim(UNNORM_KEY)
    with torch.inference_mode():
        out = super(PrismaticVLM, vla).generate(  # GenerationMixin, as in their predict_action
            input_ids=ids, pixel_values=pixels, max_new_tokens=n, do_sample=False
        )
    norm = vla.action_tokenizer.decode_token_ids_to_actions(out[0, -n:].cpu().numpy())
    stats = vla.get_action_stats(UNNORM_KEY)
    hi, lo = np.array(stats["q99"]), np.array(stats["q01"])
    mask = np.array(stats.get("mask", np.ones_like(lo, dtype=bool)))
    return np.where(mask, 0.5 * (norm + 1) * (hi - lo) + lo, norm)


def step_goals(suites, step_ids: tuple[int, int]) -> tuple[list[str], list[list]]:
    """Instruction and goal conditions of the two LIBERO-90 steps of a two-step task."""
    import libero.libero.envs.bddl_utils as bddl_utils
    from libero.libero import get_libero_path

    suite = suites["libero_90"]()
    texts, goals = [], []
    for i in step_ids:
        t = suite.get_task(i)
        path = os.path.join(get_libero_path("bddl_files"), t.problem_folder, t.bddl_file)
        texts.append(t.language)
        goals.append(bddl_utils.robosuite_parse_problem(path)["goal_state"])
    return texts, goals


def arm_pose(env) -> np.ndarray:
    """Joint positions of the arm and gripper."""
    robot = env.env.robots[0]
    idx = [*robot._ref_joint_pos_indexes, *robot._ref_gripper_joint_pos_indexes]
    return env.sim.data.qpos[idx].copy()


def reset_arm(env, pose: np.ndarray) -> dict:
    """Put the arm and gripper back in `pose` without moving any object, then let things settle."""
    robot = env.env.robots[0]
    q = [*robot._ref_joint_pos_indexes, *robot._ref_gripper_joint_pos_indexes]
    v = [*robot._ref_joint_vel_indexes, *robot._ref_gripper_joint_vel_indexes]
    env.sim.data.qpos[q], env.sim.data.qvel[v] = pose, 0.0
    env.sim.forward()
    robot.controller.update(force=True)
    robot.controller.reset_goal()  # else the controller pulls the arm back to its old target
    for _ in range(WAIT_STEPS):
        obs, *_ = env.step(DUMMY_ACTION)
    return obs


def run_episode(env, init_state, vla, device, dtype, instruction: str, max_steps: int,
                steps_info=None, switch=False, arm_reset=False) -> dict:  # fmt: skip
    """One attempt. `steps_info` (from step_goals) logs per-step progress on two-step tasks; with
    `switch` the model gets step 1's instruction, then step 2's once step 1 is done;
    with `arm_reset` the arm also returns to its starting pose at that moment."""
    tracker = StepTracker() if steps_info else None
    env.reset()
    obs = env.set_init_state(init_state)
    t0, steps, success = time.perf_counter(), 0, False
    for _ in range(WAIT_STEPS):
        obs, *_ = env.step(DUMMY_ACTION)
    home, kept = arm_pose(env), None  # kept: is step 1 still done after the arm reset?
    while steps < max_steps:
        if switch:
            instruction = steps_info[0][tracker.current]
        action = env_gripper(predict(vla, device, dtype, libero_image(obs), instruction))
        obs, _, done, _ = env.step(action.tolist())
        steps += 1
        if tracker:
            ok = [all(env.env._eval_predicate(g) for g in goal) for goal in steps_info[1]]
            tracker.update(steps, *ok)
            if arm_reset and not done and tracker.step1_done_at == steps:
                obs = reset_arm(env, home)
                kept = all(env.env._eval_predicate(g) for g in steps_info[1][0])
        if done:
            success = True
            break
    r = {"success": success, "steps": steps, "seconds": round(time.perf_counter() - t0, 1)}
    if tracker:
        r |= {"step1_done_at": tracker.step1_done_at, "step2_ever": tracker.step2_ever,
              "switched": switch, "arm_reset": arm_reset, "step1_kept": kept}  # fmt: skip
    return r


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--subset", nargs="+", default=["compose", "steps"], choices=sorted(SUBSETS))
    p.add_argument("--trials", type=int, default=1, help="trials per task (LIBERO standard: 50)")
    p.add_argument("--device", default="auto")
    p.add_argument("--out", default=None)
    p.add_argument("--max-steps", type=int, default=None, help="override the per-suite limit")
    p.add_argument("--precision", default="auto", choices=["auto", "bfloat16", "float32"],
                   help="model precision (auto: bfloat16 on GPU, float32 on CPU)")  # fmt: skip
    p.add_argument("--task-ids", type=int, nargs="+", default=None,
                   help="only these task ids from the chosen subsets")  # fmt: skip
    p.add_argument("--adapter", default=None, help="LoRA folder from apps.libero.finetune")
    p.add_argument("--switch-instructions", action="store_true",
                   help="two-step tasks: step 1's instruction, then step 2's")  # fmt: skip
    p.add_argument("--reset-arm", action="store_true",
                   help="with --switch-instructions: arm to start pose after step 1")  # fmt: skip
    args = p.parse_args()
    if args.reset_arm and not args.switch_instructions:
        p.error("--reset-arm needs --switch-instructions")
    if args.switch_instructions and args.subset != ["compose"]:
        p.error("--switch-instructions needs --subset compose")

    os.environ.setdefault("LIBERO_CONFIG_PATH", str(Path(".venv-libero/libero_config").resolve()))
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    out = Path(args.out or f"runs/libero_eval_{time.strftime('%Y%m%d-%H%M%S')}")
    out.mkdir(parents=True, exist_ok=True)
    vla, device, dtype = load_libero_vla(args.device, args.precision, args.adapter)
    print(f"model on {device} ({dtype}); writing {out}", flush=True)
    suites = benchmark.get_benchmark_dict()
    results: list[dict] = []
    with open(out / "episodes.jsonl", "a") as log:
        for subset in args.subset:
            suite_name, task_ids = SUBSETS[subset]
            suite = suites[suite_name]()
            for tid in task_ids:
                if args.task_ids is not None and tid not in args.task_ids:
                    continue
                task = suite.get_task(tid)
                bddl = os.path.join(
                    get_libero_path("bddl_files"), task.problem_folder, task.bddl_file
                )
                env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=RESOLUTION,
                                         camera_widths=RESOLUTION)  # fmt: skip
                env.seed(0)  # as Stanford: the seed affects object placement
                inits = suite.get_task_init_states(tid)
                info = step_goals(suites, COMPOSE[tid][1:]) if subset == "compose" else None
                for trial in range(args.trials):
                    r = run_episode(env, inits[trial], vla, device, dtype, task.language,
                                    args.max_steps or MAX_STEPS[suite_name],
                                    info, args.switch_instructions, args.reset_arm)  # fmt: skip
                    r |= {"subset": subset, "suite": suite_name, "task_id": tid,
                          "task": task.language, "trial": trial}  # fmt: skip
                    results.append(r)
                    log.write(json.dumps(r) + "\n")
                    log.flush()
                    print(json.dumps(r), flush=True)
                env.close()
    write_summary(out, results)


def write_summary(out: Path, results: list[dict]) -> None:
    by = defaultdict(list)
    for r in results:
        by[(r["subset"], r["task_id"], r["task"])].append(r)
    lines = ["| Subset | Task | Success | Mean steps | Mean time (s) |", "|---|---|---|---|---|"]
    for (subset, tid, task), rs in sorted(by.items()):
        name = COMPOSE[tid][0] if subset == "compose" else task
        ok = sum(r["success"] for r in rs)
        steps = np.mean([r["steps"] for r in rs])
        secs = np.mean([r["seconds"] for r in rs])
        lines.append(f"| {subset} | {name} | {ok}/{len(rs)} | {steps:.0f} | {secs:.0f} |")
    for subset in sorted({r["subset"] for r in results}):
        rs = [r for r in results if r["subset"] == subset]
        lines.append(
            f"| **{subset} total** | | **{sum(r['success'] for r in rs)}/{len(rs)}** | | |"
        )
    logged = [r for r in results if "step1_done_at" in r]
    if logged:
        lines += ["", "| Two-step task | Step 1 done | Step 2 goal ever met | Both |"]
        lines.append("|---|---|---|---|")
        for tid in sorted({r["task_id"] for r in logged}):
            rs = [r for r in logged if r["task_id"] == tid]
            one = sum(r["step1_done_at"] is not None for r in rs)
            two, both = sum(r["step2_ever"] for r in rs), sum(r["success"] for r in rs)
            n = len(rs)
            lines.append(f"| {COMPOSE[tid][0]} | {one}/{n} | {two}/{n} | {both}/{n} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
