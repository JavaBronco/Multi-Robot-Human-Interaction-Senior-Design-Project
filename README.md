# Multi-Robot / Human Interaction — shared RL core

> **New: OpenVLA + Unified HCI (robot app).** See [Robot app on OpenVLA + Unified HCI](#robot-app-on-openvla--unified-hci)
> below. The masked-PPO core described first is unchanged and is now the baseline and one of the experts.

One reinforcement-learning decision-maker (masked PPO) that drives several apps:

- **`apps/robot_grid`**: robot navigation, Phase 1. A seeded procedural 2D grid with energy and health budgets.
- **`apps/pokemon_stub`**: Pokémon battle (Gen 3) **placeholder**. It shows the interfaces only; the battle mechanics are TODOs.

The training, evaluation, logging and self-play code in `core/` is app-agnostic. It is identical for both apps.

## Setup

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"          # add ,wandb for Weights & Biases
pytest                           # run the tests
ruff check . && ruff format .    # lint and format
```

## Usage

```bash
python -m core.train --config configs/robot_grid_phase1.yaml        # about 2 min on CPU
python -m core.train --config configs/pokemon_stub.yaml             # about 10 s smoke run
python -m core.train --config configs/robot_grid_phase1.yaml --set seed=2 ppo.ent_coef=0.02

python -m core.evaluate                         # latest run vs random baseline
python -m core.evaluate --run runs/<dir> --episodes 1000

tensorboard --logdir runs
```

Each run writes `runs/<run_name>_<timestamp>/` with these contents:
- `config.yaml`: a snapshot of the config the run used.
- `tb/`: TensorBoard logs.
- `checkpoints/latest.pt` and `checkpoints/final.pt`: saved weights. Each checkpoint embeds the config, so evaluation can rebuild the policy from it.

To also log to Weights & Biases, set `track_wandb: true` in the config.

### Results: robot_grid Phase 1 (8x8, seed 1, 300k steps, ~2 min CPU)

These are from 500 held-out maps (scenario seeds 10⁹ … 10⁹+499). No training run ever generates these maps.

| agent   | success rate  | episode length | return         |
|---------|---------------|----------------|----------------|
| trained | 0.998 ± 0.045 | 5.52 ± 1.02    | 9.73 ± 0.46    |
| random  | 0.086 ± 0.280 | 20.53 ± 3.80   | 0.14 ± 2.86    |

"random" picks uniformly among *legal* actions. Values are mean ± std over episodes.

## Layout

```
core/
  interfaces/   StateEncoder, RuleFilter, env contract + check_env_contract()
  agent/        MaskedCategorical, Policy (encoder -> shared trunk -> action head + value head)
  algo/         RolloutBuffer (stores masks), masked PPO + GAE
  selfplay/     Opponent / ScriptedOpponent / SnapshotOpponent / OpponentPool,
                OpponentEnv (2-player PettingZoo -> single-agent Gymnasium)
  registry.py   AppSpec: what an app hands to core/
  train.py      python -m core.train --config ...
  evaluate.py   python -m core.evaluate
  run_logger.py run dirs, TensorBoard/W&B, checkpoints
  utils/        seeding, device, config loading
  embodied/     Observation, Decision, HCI events, ActionMapper / AgentPolicy / AgentRole protocols
  hci/          HCIController, Q&A backends (mock, local VLM), CLI
apps/
  robot_grid/   env, rules (RuleFilter), encoder (CNN + MLP)
                render, instructions, obs_adapter, action_mapping, role, expert (A*)
                policies/ (mock, astar, masked_ppo, openvla), vla/ (demos, RLDS, LoRA), eval_vla
  pokemon_stub/ placeholder PettingZoo env, rules, encoder, scripted opponents
configs/        one YAML per experiment
tests/
```

## The env contract (`core/interfaces/env_api.py`)

Every app env, once wrapped, is a `gymnasium.Env` that meets these rules:

- **Observation:** `observation_space` is a `spaces.Dict`. It contains `"action_mask"` (a `MultiBinary(n)`) alongside whatever keys your encoder reads.
- **Actions:** `action_space` is `Discrete(n)`.
- **Mask:** every mask has at least one legal action. The env fills the mask by calling the app's `RuleFilter`.
- **End of episode:** the final step's `info["is_success"]` is a bool: goal reached, or battle won.
- **Scenario seeds:** `reset()` draws a scenario seed from `TRAIN_SEED_RANGE` unless `options["scenario_seed"]` is given. It reports the seed it used in `info["scenario_seed"]`.
  - Evaluation always passes seeds of `EVAL_SEED_START` (10⁹) or higher, so test maps and battles never appear in training.

Run `check_env_contract(env)` in your tests.

**Why the mask is in the observation, not `info`:** the original spec put it in `info["action_mask"]`. Inside the observation, it travels with its observation through vectorized envs and auto-resets, so the stored mask always matches the observation the action was sampled from. The mask is stored in the rollout buffer and reapplied during the PPO update, so masked actions have zero probability in both places (`tests/test_mask_flow.py`).

## Adding an app

Nothing in `core/` changes. Write four things:

1. **Env.** Write a `gymnasium.Env` that satisfies the contract above.
   - For two-player or self-play apps, write a PettingZoo `ParallelEnv` with two agents and wrap it with `core.selfplay.OpponentEnv`.
2. **Rule filter.** Subclass `core.interfaces.RuleFilter` and implement `mask(state) -> int8 array`. The env calls it to build `obs["action_mask"]`.
3. **Encoder.** Subclass `core.interfaces.StateEncoder`: implement `out_dim` and `forward(obs_dict) -> (B, out_dim)`, ignoring `"action_mask"`.
4. **Config.** Write `configs/<name>.yaml` with `app: apps.<name>` and the env, encoder, policy and ppo sections.

Then expose an `AppSpec` in `apps/<name>/__init__.py`:

```python
from core.registry import AppSpec

APP = AppSpec(
    name="my_app",
    make_env=lambda env_cfg, pool: MyEnv(**env_cfg),  # pool is None unless opponents given
    make_encoder=lambda obs_space, enc_cfg: MyEncoder(obs_space, **enc_cfg),
    train_opponents=None,  # or: lambda: [ScriptedOpponent("npc", fn), ...]
    eval_opponents=None,  # held-out opponents, used only by core.evaluate
)
```

Finally, add a test that runs `check_env_contract`, plus `gymnasium.utils.env_checker.check_env` (and `pettingzoo.test.parallel_api_test` if the app uses PettingZoo).

## Opponents and self-play

`Opponent.act(obs, rng) -> action` is the single interface for both kinds of opponent:

- **`ScriptedOpponent`** wraps a fixed algorithm, such as a Gen 3 NPC trainer script.
- **`SnapshotOpponent`** wraps a frozen copy of a past policy.

`OpponentEnv` samples one opponent from an `OpponentPool` at every reset. When `selfplay.snapshot_every: N` is set, `core.train` adds a snapshot of the current policy to the pool every N updates. The pool keeps the most recent `max_snapshots`.

## Design notes

- **Separate weights per app.** "Shared trunk" means shared architecture and code; each app trains its own weights. Joint multi-app training is not implemented.
- **Truncation.** A time-limit truncation is not treated as failure: the rollout bootstraps from the value of the final observation.
- **Robot grid rules.** The rules are a first draft; all costs are in the config.

  | action | legal when | energy | damage |
  |---|---|---|---|
  | walk | target cell is not big_rock | 1 (sand: 2) | sand: 1 |
  | crawl | target cell is not big_rock | 2 | 0 |
  | climb | target cell is big_rock | 4 | 0 |
  | jump (2 cells) | landing cell is not big_rock | 3 | landing on bedrock: 1 |
  | wait | always (so every mask has a legal action) | 0 | 0 |

  Actions are `Discrete(17)`: `kind * 4 + direction` for walk/climb/jump/crawl × north/east/south/west,
  then `16 = wait`. Names are in `apps/robot_grid/rules.py:ACTION_NAMES`.

  No action may leave the grid. Episodes end at the goal (+10), when energy or health runs out, or at the step limit. Illegal actions only happen if the mask is ignored; they are no-ops that still cost a step.

- **Pokémon stub.** The stub has no real mechanics: moves deal fixed placeholder damage, and the held-out "strongest_move" trainer can't be beaten by more than a coin flip. The `TODO(pokemon team)` comments mark where to plug in the Gen 3 simulator (for example Showdown via poke-env), the real legality rules, the observation and encoder, and the NPC trainer scripts.

## Robot app on OpenVLA + Unified HCI

### Architecture

```
          Sheet 1: one VLA backbone, per-embodiment action mapping

                 ┌──────────── OpenVLA-7B ─────────────┐ ──► ActionMapper (per embodiment)
                 └──────▲───────────────────▲──────────┘       robot: 17 reserved action tokens,
                        │                   │                  constrained by the RuleFilter mask
                     Image              Language               NPC: game controls (later)
          (robot: rendered grid now,   (task instruction /
           sim camera in Phase 2;       game text)
           NPC: game screen, later)

          Sheet 2: Unified HCI -- the agent acts like a human

            ┌──────────────── HCIController ─────────────────┐
            └──────▲───────────────▲───────────────▲─────────┘
                 Image        Language (Q&A)     Human input
                              Instruction /      Intervention: pause, resume, step,
                              Question           override (rule-checked), set goal
            AgentRole (RobotRole / NPC later)  ◄── HCI ──►  Human (CLI now, web UI later)
```

Everything shared lives in `core/embodied` and `core/hci` and imports no app code. The robot implements:

| interface (core/embodied) | robot implementation |
|---|---|
| `Observation` (image 224×224×3 uint8, instruction, status, embodiment, raw) | `obs_adapter.RobotObsAdapter` = `render.GridRenderer` + `instructions.InstructionBuilder` |
| `ActionMapper` | `action_mapping.TokenActionMapper` (main), `ZeroShotActionMapper` (baseline) |
| `AgentPolicy` (`act(obs, legal_mask) -> Decision`) | `policies/`: `mock`, `astar`, `masked_ppo`, `openvla` |
| `AgentRole` (what the HCI layer drives) | `role.RobotRole` |

`AgentPolicy` is named that way to avoid clashing with `core.agent.policy.Policy` (the PPO network).
`act` returns a `Decision` (action + `illegal_attempt` / `clamped` / info) rather than a bare int so
evaluation can count illegal attempts and clamping. The rule filter stays the only source of legality:
mappers only ever pick among actions the mask allows, and human overrides are checked against it too.

**Action tokens.** OpenVLA's `ActionTokenizer` maps bin `d` (1..256) to token `vocab_size - d`. Our action
`a` is treated as one action dimension in bin `a + 1`, i.e. token `32000 - (a + 1)`. Decoding takes the
next-token logits over those 17 tokens, sets illegal ones to −∞, and takes the argmax.

**Zero-shot baseline.** The pretrained 7-DoF output (x, y, z, roll, pitch, yaw, gripper) is projected:
dominant of x/y → direction (+x north, +y west), z → climb/jump, gripper closing → crawl, tiny motion →
wait. The result is clamped to the nearest legal action and the clamp rate is reported.

### Setup and GPU requirements

```bash
pip install -e ".[dev]"            # everything except real models: tests, mock, A*, PPO, HCI CLI
pip install -e ".[dev,vla]"        # + OpenVLA (pinned transformers 4.40.1 etc.)
pip install -e ".[quant]"          # + bitsandbytes 4/8-bit (CUDA only)
# Q&A VLM needs transformers >= 4.46, which conflicts with [vla]; use a second venv:
python3.11 -m venv .venv-qa && .venv-qa/bin/pip install -e ".[qa]"
```

Official figures are from the OpenVLA README / `finetune.py`; rows marked "estimate" are not.

| task | needs | notes |
|---|---|---|
| tests, mock, A*, PPO, HCI CLI | CPU | no downloads |
| OpenVLA inference, bf16 | ~15 GB of weights + activations | CUDA recommended; `device: mps` is untested upstream and is unlikely to fit in an 18 GB M3 Pro's unified memory |
| OpenVLA inference, 4-bit | ~7 GB (estimate), CUDA | `openvla.quantization: 4bit`, slightly worse actions |
| LoRA fine-tuning (bf16, r=32) | CUDA, ≥ ~27 GB (official) | 48 GB fits batch 12, 80 GB batch 24 |
| QLoRA fine-tuning | CUDA, ~24 GB card at batch 1–2 (estimate, untested) | `finetune.use_quantization: true`; official code notes lower quality |
| Q&A local VLM (SmolVLM-Instruct, 2B) | ~5 GB (estimate), MPS or CUDA | should run on the M3 Pro; not yet tried |

Model weights are **never downloaded implicitly**: `local_files_only: true` is the default in
`configs/robot_vla.yaml` (`openvla` and `qa` sections). Set it to `false`, or pass `--allow-download` to
`eval_vla`, when you intend to fetch them (OpenVLA-7B is ~15 GB). OpenVLA weights are under the
Llama 2 Community License.

### Running each backend

```bash
# Interactive HCI session (type 'help'); pick any backend / Q&A
python -m core.hci.cli --config configs/robot_vla.yaml --set qa='{backend: mock}'
python -m core.hci.cli --config configs/robot_vla.yaml --set policy='{backend: astar}'
python -m core.hci.cli --config configs/robot_vla.yaml --set policy='{backend: masked_ppo, checkpoint: latest}'
python -m core.hci.cli --config configs/robot_vla.yaml \
    --set policy='{backend: openvla, action_mode: zero_shot}' openvla.local_files_only=false

# Expert demos (A* + PPO on every seed), train/val/test split by scenario seed
python -m apps.robot_grid.vla.demos --config configs/robot_vla.yaml
python -m apps.robot_grid.vla.rlds_convert      # optional: RLDS builder format for the official pipeline

# LoRA fine-tuning on CUDA (writes runs/openvla_lora/adapter)
python -m apps.robot_grid.vla.finetune_lora --config configs/robot_vla.yaml --set openvla.local_files_only=false

# Evaluation on held-out seeds -> runs/vla_eval_<timestamp>/{summary.md,results.json,episodes.csv,qa_review.md}
python -m apps.robot_grid.eval_vla --config configs/robot_vla.yaml --agents masked_ppo astar mock --qa mock
python -m apps.robot_grid.eval_vla --config configs/robot_vla.yaml --allow-download   # all agents
```

CLI commands: `n` step, `run [N]`, `pause`/`resume`, `override climb east`, `goal 3 5`,
`i <new instruction>`, `? <question>`, `show`, `img obs.png`, `reset [seed]`. Every intervention and
instruction is appended to `runs/hci/interventions.jsonl` with the policy's own choice alongside the
human's, so it can be reused as correction data.

### Data splits

| split | scenario seeds | used for |
|---|---|---|
| train | 0 … n−1 (inside `TRAIN_SEED_RANGE`) | demos for fine-tuning |
| val | 5·10⁸ … | fine-tuning validation accuracy |
| test | 10⁹ … (`EVAL_SEED_START`) | `eval_vla`, never seen in training |

### Current results (CPU backends, 200 test seeds)

| agent | success | steps to goal | energy | damage | illegal attempts / step | latency ms |
|---|---|---|---|---|---|---|
| masked_ppo | 1.000 | 5.27 | 14.4 | 0.97 | 0.082 | 0.56 |
| astar (full map) | 1.000 | 5.64 | 12.8 | 0.00 | 0 | 0.30 |
| mock (greedy) | 1.000 | 5.22 | 13.6 | 1.12 | 0.075 | 0.03 |

"Illegal attempts" = the policy's unmasked favourite was illegal; masking/constrained decoding caught it.
A* minimises energy + damage, so it takes slightly more steps but no damage. All three also reach the goal
100% after a mid-episode goal move or instruction change. OpenVLA rows need a GPU and the weights.

### Embodiment-agnostic extension (Pokémon / NPC)

A Pokémon/NPC side plugs in without touching `core/`: implement an `AgentRole` (game screen as
`Observation.image`, battle/dialogue text in `instruction`), an `ActionMapper` from reserved tokens to game
controls masked by its rule filter, register `AgentPolicy` backends, and point `hci.role` /
`hci.policy_modules` in a config at them. The HCI controller, Q&A backends, and CLI are reused as-is.
