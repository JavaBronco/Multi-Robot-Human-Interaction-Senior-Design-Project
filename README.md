# Multi-Robot / Human Interaction — shared RL core

> **New: a human directs a team of rovers** ("survey these sites", "spread out", "regroup at X").
> See [Human-directed rover team](#human-directed-rover-team-appsrobot_sim3dmissionpy-corehciteampy).
>
> **New (Dec 2026): Phase 2 3D sim, Phase 3 multi-robot, shared action-log input.** See
> [Phase 2 and 3: 3D sim, multi-robot, action log](#phase-2-and-3-3d-sim-multi-robot-action-log).
>
> **OpenVLA + Unified HCI (robot app).** See [Robot app on OpenVLA + Unified HCI](#robot-app-on-openvla--unified-hci)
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

## Phase 2 and 3: 3D sim, multi-robot, action log

The robot side now follows the project's current focus: Stage 2 (3D terrain with physics) and
Stage 3 (several robots), with the same text input format the Pokémon side is moving to.

### Shared action log (`core/embodied/action_log.py`)

Instead of a screenshot, a policy can read a short log built from the rule filter:

```
Embodiment: robot_sim3d
Task: Move toward the goal to the north.
Status: energy 53/60, health 5/5, goal 5 north (distance 5), step 3
Recent: jump west (ok); jump west (ok); walk north (ok)
Legal actions:
 1. walk south (soil, energy 1.0, goal distance 6)
 2. walk west (bedrock, height -0.05 m, energy 1.0, goal distance 6)
 3. climb north (boulder, height +0.65 m, energy 8.2, goal distance 4)
 4. climb east (boulder, height +0.80 m, energy 9.4, goal distance 6)
 5. jump south (soil, height -0.05 m, energy 3.0, goal distance 7)
 6. jump west (soil, height -0.05 m, energy 3.0, goal distance 7)
 7. crawl south (soil, energy 2.0, goal distance 6)
 8. crawl west (bedrock, height -0.05 m, energy 2.0, goal distance 6)
 9. wait (energy 0.0, goal distance 5)
Answer with the number of one legal action.
```

- Only legal actions are listed, numbered in action-index order, so the numbering can be rebuilt
  from the mask alone. `ActionLogMapper` maps an answer ("3", "Action 3: jump south" or
  "jump south") back to the env action; anything else is clamped and flagged, like the token
  mapper.
- `Observation` gained `actions`, `action_log` and `history`, and `image` may now be `None`.
- `ActionCandidate.effects` is where an app puts its own predictions (terrain, height, energy for
  the robot; type effectiveness, PP, etc. for Pokémon). The format and mapper are shared, so one
  language model can serve both apps.
- Backends: `log_rules` (CPU, reads only the log text; shows the log is enough to act on) and
  `log_llm` (any local chat model via transformers, `local_files_only` by default).

### Phase 2: `apps/robot_sim3d`

- **Terrain:** seeded 10x10 maps where every cell has a terrain type *and* a ground height (hills
  and dips), plus boulders. Legality now depends on height: walk steps up to 0.25 m, crawl
  0.15 m, climb up to 0.9 m, and jumps clear obstacles up to 0.6 m (`apps/robot_sim3d/rules.py`).
  Uphill moves cost extra energy and hard landings do damage.
- **Physics:** a MuJoCo rover (`sim.py`). Each primitive (walk, crawl, climb, jump, wait) is a
  short trajectory for position-controlled base actuators; MuJoCo integrates it with contacts and
  the env reads the final cell back from the simulated pose. This is the usual high-level
  policy over low-level controllers split: the rover is not a wheel/leg gait yet.
- **Two modes:** `physics: false` applies rule outcomes directly (fast, used for training);
  `physics: true` runs MuJoCo (evaluation and demos). Steps where the sim ends somewhere other
  than the rules predicted are counted as `physics_mismatch`.
- **Same interfaces as Phase 1:** same 17 actions, env contract and status vector, so masked PPO,
  A*, mock, the action-log policies and the HCI layer all run on it unchanged.
  `Sim3DRole` is the `AgentRole`; `use_image: true` adds the rover's 224x224 mast camera as
  `Observation.image` for VLA backends.

### Phase 3: `apps/robot_sim3d/multi.py`

- `MultiRobotSim3DEnv` is a PettingZoo `ParallelEnv` (passes `parallel_api_test`) with 3 rovers
  on a 12x12 map, each with its own start, goal, energy and health.
- Teammates' cells are blocked by the rule filter (a jump can pass over one). Moves are checked
  in a rotating priority order, so no two robots ever end a step in the same cell.
- Each robot's observation has the Phase 2 format, so the single-robot PPO weights run on every
  teammate (decentralized execution, shared weights). Language agents get a `Team:` line in
  their action log.
- Team reward: each robot's own step reward plus a bonus for everyone when all robots arrive.
- Group movement: `set_group_goal(cell)` gives every active robot a distinct reachable goal near
  one cell (the HCI "everyone regroup at X" command).

### Running it

```bash
pip install -e ".[dev,sim]"                                  # adds mujoco, imageio
python -m core.train --config configs/robot_sim3d.yaml       # PPO, ~5 min on CPU
python -m apps.robot_sim3d.evaluate                          # physics on, 200 + 100 test maps
python -m apps.robot_sim3d.showcase                          # demo video -> runs/showcase/
```

Rendering needs OpenGL: on macOS it works as is; on a Linux server set `MUJOCO_GL=egl`. Without a
GPU (software rendering) the showcase video is very slow.

### Results (physics on, held-out maps)

Phase 2, one rover, 200 maps (10x10):

| agent | success | steps | energy | damage |
|---|---|---|---|---|
| A* (full map) | 1.000 | 7.4 | 16.5 | 0.00 |
| masked PPO (600k steps) | 0.970 | 7.2 | 20.5 | 1.19 |
| log_rules (text only) | 0.895 | 13.5 | 19.5 | 0.88 |
| random legal | 0.040 | 42.9 | 47.0 | 2.94 |

Phase 3, team of 3, 100 maps (12x12):

| agent | team success | robots at goal | steps |
|---|---|---|---|
| A* (replans around teammates) | 0.990 | 0.993 | 11.1 |
| masked PPO (single-robot weights on each rover) | 0.860 | 0.947 | 16.3 |
| log_rules (text only) | 0.460 | 0.787 | 54.2 |
| random legal | 0.000 | 0.017 | 72.6 |

The simulated rover ended a step somewhere other than predicted about once per 100 episodes.

### Human-directed rover team (`apps/robot_sim3d/mission.py`, `core/hci/team.py`)

The project's main goal: **several rovers working together to do what a human tells them.** A human
gives the *team* one command in plain words; the team splits the work, each rover carries out its
share with its own policy, and the human can watch, ask, redirect or override at any time.

```
 human: "survey 2 3, 9 9, 4 10, 10 2"
        |
  parse_command  ->  TeamTask(kind="survey", targets=[...])
        |
  assign (task allocation: balanced routes)
        |   robot_0: visit (10, 2)      robot_1: visit (9, 9)      robot_2: visit (4, 10) then (2, 3)
        v
  every tick: each rover's own AgentPolicy (same weights) acts on its own Observation;
  idle rovers wait; the rule filter keeps rovers from colliding
        |
  shared progress: a site is done when *any* rover stands on it; if a rover breaks down,
  its unvisited sites are re-allocated to the others
```

| command (examples) | what the team does |
|---|---|
| `survey 2 3, 9 9, 4 10` | every site visited by some rover; sites split to keep the longest route short |
| `spread out` | one rover per sector of the map |
| `regroup at 6 6` (`regroup` alone: team centre) | distinct free cells around the point |
| `rover 1 go to 3 4`, `rovers 0 and 2 return`, `rover 2 stop`, `all stop` | orders for some rovers; during a survey, a stopped rover's sites go to its teammates |

New shared pieces (no app imports, so a Pokémon/NPC team can implement them too):

| interface | purpose | rover implementation |
|---|---|---|
| `core.embodied.team`: `TeamTask`, `Assignment`, `TeamRole`, `TeamStepResult` | a parsed command, one agent's share, the team API | `RoverTeamRole` |
| `core.hci.team.TeamHCIController` | team commands, team/per-rover Q&A, pause/step the team, per-rover override (rule-checked) and goal, JSONL log | used as is |
| `core.hci.team_cli` | terminal frontend (`@<n>` talks to one rover) | `configs/robot_team.yaml` |

`MultiRobotSim3DEnv(park_at_goal=False)` is the mission mode: rovers stay active after reaching a
waypoint so they can be re-tasked (the default `True` keeps the Phase 3 behaviour above).

```bash
python -m core.hci.team_cli --config configs/robot_team.yaml           # A* rovers
python -m core.hci.team_cli --config configs/robot_team.yaml --set policy.backend=masked_ppo
python -m apps.robot_sim3d.eval_missions --agents astar masked_ppo log_rules mock --episodes 50
python -m apps.robot_sim3d.eval_missions --allocation everyone --missions survey breakdown  # baseline
```

**Mission results** (3 rovers, 12x12, 50 held-out maps per mission, rule-filter execution; a 5-map
spot check with MuJoCo physics on gave the same A* success). `retask`: survey, then "regroup at X"
after 4 steps. `breakdown`: one rover dies after 3 steps.

| agent | survey | spread | regroup | retask | breakdown | survey steps |
|---|---|---|---|---|---|---|
| A* (full map) | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 7.9 |
| masked PPO (single-rover weights) | 0.94 | 0.92 | 0.82 | 0.84 | 0.98 | 19.5 |
| log_rules (text only) | 0.74 | 0.86 | 0.70 | 0.74 | 0.78 | 57.0 |
| mock VLA | 0.62 | 0.74 | 0.64 | 0.50 | 0.62 | 79.9 |

**Does splitting the work help?** Survey with A*: balanced allocation 7.9 team steps and 28.8 energy;
the no-coordination baseline (every rover goes to every site) 9.4 steps and 54.5 energy, i.e. the
split nearly halves the energy for the same job. Masked PPO: 36.8 vs 69.9 energy.

Per-rover instructions ("Team survey of 4 sites: visit (4, 10) then (2, 3).") are what a language or
VLA policy reads, so the OpenVLA / action-log backends plug into the team unchanged.

### Next steps

- Language commands through a local LLM (the rule-based parser covers fixed phrasings; an LLM
  would map free-form requests to the same `TeamTask`), and LLM Q&A for the team.
- Team demos for VLA fine-tuning: (team command, rover view, per-rover instruction, A* action).
- Train a team policy (MAPPO: shared actor, centralized critic) instead of reusing the
  single-robot weights; add a teammate channel to the observation window.
- Fine-tune a small language model on action logs from A* and PPO demos, for both the robot and
  the Pokémon logs.
- Replace the position-controlled base with a wheeled or legged controller.


## One model for both tasks: rovers and Pokémon battles (`apps/joint`)

The target is a single model that plays turn-based Pokémon battles *and* drives the rover team.
Both tasks are posed the same way: at each decision the model gets a 224x224 image plus an action
log (task, status, numbered legal actions) and answers with one number.

- **Battles** (`apps/pokemon_battle`, uses the Poke-Battle-Sim repo next to this one, unmodified):
  at each turn prompt the battle state is drawn as a Gen 3-style screen (`render.py`) and written as
  an action log (`action_log.py`). 10 actions: moves 1-4, switch to team slot 1-6. Benchmark =
  *mirror match*: the model plays the same trainer's team as the cartridge NPC AI, so 0.5 win rate
  means "as good as the cartridge AI".
- **Rovers** (`apps/robot_sim3d`): each rover's camera view plus its per-rover instruction.
- **Data** (`core/embodied/records.py`): one `DecisionRecord` format for both (`records.jsonl` +
  `images/`). Experts: A* for rovers, the cartridge NPC AI for battles. Splits: rovers by map seed,
  battles by trainer, so test maps and test trainers are never in training.

```bash
# Pokémon server (in Poke-Battle-Sim; needs Node >= 22)
NODE_BINARY=/opt/homebrew/opt/node@24/bin/node python scripts/start_showdown.py --port 8000

# Dataset (both tasks into one directory)
python -m apps.robot_sim3d.export_records --out data/joint --split train --episodes 300 --images
python -m apps.pokemon_battle.collect     --out data/joint --split train --battles 300
# ... same for --split val (50) and --split test (100)

# One report per model on both tasks -> runs/joint_eval_<timestamp>/{summary.md,results.json}
python -m apps.joint.eval_joint --policies joint_random joint_rules --records data/joint \
    --split test --episodes 50 --battles 100
python -m apps.joint.eval_joint --policies joint_llm --policy-cfg '{"model": "<hf id or path>"}'
```

### Baselines (2026-12-13, held-out test split)

Dataset: 7,916 rover decisions (450 maps) and 6,819 battle decisions (314 trainers).

| policy | rover: agrees with A* | battle: agrees with NPC AI | rover missions (survey / spread / regroup / retask / breakdown) | battle win rate vs NPC AI |
|---|---|---|---|---|
| random (chance) | 0.10 (0.09) | 0.33 (0.33) | 0.00 / 0.02 / 0.02 / 0.00 / 0.00 | 0.31 |
| hand-written rules | 0.56 | 0.50 | 0.74 / 0.86 / 0.70 / 0.74 / 0.78 | 0.63 |
| Qwen2.5-0.5B, untrained, text only (one model for both)* | 0.14 | 0.38 | 0.00 / 0.00 / 0.00 / 0.00 / 0.00 | 0.30 |

3,243 test decisions, 50 maps per mission type, 100 battles against 52 held-out trainers. No illegal
actions. \*`joint_llm`, untrained: 500 test decisions per task, 10 maps per mission type, 50
battles; 0.7% illegal answers in battles (mapped to option 1). One set of weights answers every
rover and battle prompt; it reads the action log only (no image). This is the before-training
point: next is LoRA fine-tuning on `data/joint`, then a vision-language model for the screenshots.

### OpenVLA as the joint model (`apps/joint/openvla.py`)

OpenVLA-7B reads the image (rover camera or battle screen) plus the action-log text as its prompt
(`In: <action log>\nOut:`) and answers with one reserved token per option number 1-16, decoded
only over the options actually listed. One output head therefore serves both tasks; training uses
the same LoRA recipe as the single-robot pipeline (`apps/robot_grid/vla/finetune_lora.py`).

Needs a CUDA GPU: ~15 GB to run, >= ~27 GB to fine-tune (or QLoRA on a 24 GB card). It does not
fit an 18 GB Mac. Use a separate environment with the OpenVLA pins (`pip install -e .[vla,sim,pokemon]`,
transformers 4.40.1) and copy `data/joint` (189 MB) over.

```bash
# 1. Before-training baseline (downloads ~15 GB the first time)
python -m apps.joint.eval_joint --policies joint_openvla --images --records data/joint \
    --split test --max-records 500 --episodes 0 --battles 0 \
    --policy-cfg '{"local_files_only": false}'
# 2. Fine-tune on both tasks mixed (~600 steps per epoch at 16 records/step)
python -m apps.joint.finetune_openvla --config configs/joint_openvla.yaml \
    --set openvla.local_files_only=false
# 3. After training: same benchmark, per task
python -m apps.joint.eval_joint --policies joint_openvla --images --records data/joint \
    --split test --policy-cfg '{"adapter_path": "runs/joint_openvla_lora/adapter"}'
```

### MiniVLA: the same plan at 1B, on a Mac (`apps/joint/minivla.py`)

[MiniVLA](https://github.com/Stanford-ILIAD/openvla-mini) is OpenVLA with Qwen2.5-0.5B in place of
the 7B Llama-2 (same DINOv2 + SigLIP vision, ~1.25B parameters in all). We start from its base VLM
(`Stanford-ILIAD/prism-qwen25-extra-dinosiglip-224px-0_5b`), give it the image plus the action
log as a Qwen chat turn, and train it to answer `<|extra_{k-1}|>` for option k. The base checkpoint
never trained those tokens and their embeddings are near-identical (max difference ~1e-4), so the
model cannot prefer one option over another and LoRA (embeddings frozen) cannot fix it; a first
3-hour run stayed at loss 4.01. `init_option_rows` therefore copies the embeddings of the letters
A..P into the 16 option rows at load time, for training and inference alike. It runs on an 18 GB
Apple Silicon Mac: ~0.35 s and ~2.8 GB per decision; LoRA training ~1.1 s per example
(batch 1 x 8 accumulation; larger batches run out of memory), so one pass over the 9,557 training
decisions takes ~3 hours.

It needs its own venv (MiniVLA pins transformers 4.40.1); setup is in the module docstring. Their
`openvla-mini` repo is cloned next to this one, unmodified.

```bash
# before training (300 test decisions per task)
.venv-minivla/bin/python -m apps.joint.eval_joint --policies joint_minivla --images \
    --records data/joint --split test --max-records 300 --episodes 0 --battles 0
# LoRA training on both tasks, stops after 3 hours; adapter/ = latest, best/ = best on val
.venv-minivla/bin/python -m apps.joint.finetune_minivla --records data/joint \
    --out runs/joint_minivla_lora --max-minutes 180
# pause any time with Ctrl+C (progress is saved); continue later with the same command + --resume
# after training
.venv-minivla/bin/python -m apps.joint.eval_joint --policies joint_minivla --images \
    --records data/joint --split test --max-records 300 --episodes 0 --battles 0 \
    --policy-cfg '{"adapter": "runs/joint_minivla_lora/best"}'
# live: 30 battles (Showdown server running), then 3 maps per rover mission
.venv-minivla/bin/python -m apps.joint.eval_joint --policies joint_minivla \
    --policy-cfg '{"adapter": "runs/joint_minivla_lora/best"}' --episodes 0 --battles 30
.venv-minivla/bin/python -m apps.joint.eval_joint --policies joint_minivla \
    --policy-cfg '{"adapter": "runs/joint_minivla_lora/best"}' --episodes 3 --battles 0
```

### MiniVLA results (2026-12-16)

One 3-hour LoRA run on both tasks mixed (rank 32, lr 2e-4, batch 1 x 8 accumulation, 1,501 steps,
~1.26 epochs). Best checkpoint at step 1,400 by mean validation agreement (100 val decisions per
task, checked every 200 steps):

| step | minutes | loss | rover val | battle val |
|---|---|---|---|---|
| 0 | 0 | - | 13% | 42% |
| 400 | 49 | 1.07 | 40% | 44% |
| 800 | 97 | 0.82 | 60% | 42% |
| 1,200 | 145 | 0.69 | 67% | 48% |
| 1,400 | 168 | 0.65 | 71% | 48% |

Held-out test, every policy on the same 300 decisions per task and the same 3 maps per mission:

| policy | rover agreement | battle agreement | rover missions | battle win rate vs cartridge AI |
|---|---|---|---|---|
| chance | 9.4% | 34.5% | - | - |
| joint_random | 8.0% | 33.3% | 0 / 15 | 31%* |
| joint_rules | 61.0% | 47.7% | 12 / 15 | 63%* |
| joint_minivla, untrained | 17.0% | 38.3% | - | - |
| **joint_minivla, trained on both** | **70.0%** | **49.7%** | **9 / 15** | **63% (19 / 30)** |

\* from the 100-battle baseline run above. One set of weights beats the task-specific rules on
rover agreement, matches them on battles, and ties them on live win rate, but completes fewer
missions (per mission: survey 3/3, spread 2/3, regroup 1/3, retask 1/3, breakdown 2/3; rules
3, 2, 2, 2, 3). No illegal actions; ~0.55 s per decision. Samples are small: 30 battles give a
95% interval of roughly 45-78% on the win rate, and missions use 3 maps each. The untrained row
uses the fixed option embeddings, so it replaces the earlier 11.7% / 36.3%.
