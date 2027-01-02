# FrameMorph Model: framework (draft for team review)

**FrameMorph** is the name of our one unified model. Its core is the Pokémon team's TrainerAI
network; on LIBERO the core decides what to try next and MiniVLA moves the arm. The current design is
**section 2b (31 Dec 2026)**. MiniVLA on its own is the baseline, not our model.

Items marked **[DECIDE]** still need a team decision. The two decisions below are from before the
core changed and are kept as background.

**Decided (2026-12-19):** MiniVLA is the base model. Context reuses the Pokémon team's battle-memory
design, generalized to all domains (section 3.2). LIBERO is used for testing, in small subsets
(section 5). Rover actions are not fixed: the model reads the test's full action set at start-up
and picks the most efficient action for the goal (section 3.3). The RPG converter belongs to another
member, and the game hasn't been chosen.

**Decided (2026-12-20):** the shared model follows the teammate's **TrainerAI v14-D** design
(goal prompt, battle memory, DECISION token, candidate action head with previews, goal-conditioned
value heads trained on playouts), built on **MiniVLA's Qwen2.5-0.5B** rather than the tiny 2-layer
decoder or the 7B OpenVLA. A **flexible input module** lets the same model take text only, image +
text, or image only (section 3.1, implemented).

## 1. Goal

Build **one new model** that controls three kinds of agents:

| Domain | Owner | What it decides | Action type |
|---|---|---|---|
| Pokémon battles | Pokémon team | a move or switch each turn | choose one listed option |
| Rover team | Ken (rover conversion) | each rover's next movement for a human command | the action set declared by the test at start-up (section 3.3) |
| RPG | another team member (game not chosen) | exploration, menus, dialogue choices | whatever the RPG converter declares (section 3.3) |

We evaluate on **LIBERO**, the standard robot-manipulation benchmark, so our model can be compared
with published VLA models on established data instead of only on data we generated ourselves.

- **Floor:** MiniVLA, single frame. Stanford reports 61.4% on LIBERO-90 for this variant (the 86.0%
  in the FLOWER table is not this variant), and we rerun its released checkpoint `Stanford-ILIAD/minivla-libero90-prismatic` ourselves.
- **Reference points:** OpenVLA (7B; LIBERO-Long 53.7%) and FLOWER (~950M; LIBERO-90 94.7%,
  LIBERO-Long 94.9%), taken from the FLOWER project page.
- **Our contribution:** context processing. Current VLAs decide from the current image and the
  instruction alone. They have no memory of what has already happened, what the human said earlier,
  or how far through a multi-step task they are.

## 2. Why context is the contribution

- **Pokémon:** what the opponent has revealed, damage already dealt, and moves already used.
- **Rover team:** which sites teammates have finished, earlier commands, and a rover that broke down.
- **RPG:** quests, inventory, dialogue history, and places already explored.
- **LIBERO-Long:** two-step tasks such as "put both pots on the stove", where the current image may
  not show which step is done. This is where a gain from context should be measurable on
  established data.

MiniVLA's released variants already include a 2-frame history
(`minivla-history2-vq-libero90-prismatic`), so "add a couple of past frames" does not count as new.
That variant becomes an extra baseline.

## 2b. FrameMorph, decided 31 Dec 2026: the core is the Pokémon team's model

This replaces the MiniVLA-based core drawn in section 3, which stays below as background. The core
is TrainerAI's `BattlePolicy` (`Poke-Battle-Sim`, branch `phase-2`). MiniVLA is the LIBERO baseline.
Ken owns two parts: **Dataset Knowledge** (was "Rules Knowledge") and the **LIBERO section** that
takes the place of "Battle Observation".

| Part of the core | Battles | LIBERO | Code |
|---|---|---|---|
| Decoder, goal prompt format, decision token, scoring every legal option | theirs | **the same, shared** | `apps/libero/policy.py` |
| Battle Observation | public state, battle memory, turn history | scene state, task memory, attempt history | `apps/libero/observation.py` |
| Rules -> Dataset Knowledge | status, move, item and ability rules | object traits and step rules | `core/embodied/knowledge.py`, `apps/libero/knowledge.py` |
| Legal actions + damage previews | moves and switches | carry on, let go, (re)start a step, each with its tries so far | `options()` in `observation.py` |
| Camera | none | features from a vision encoder (MiniVLA's fit) | `image_width` in `policy.py` |

- **Flexible:** a dataset brings groups of facts, each saying which kind of input it describes. New
  groups start at zero, as TrainerAI's do, so adding one changes nothing until it is trained.
- **Fair:** LIBERO's facts are read from the 90 LIBERO-90 training instructions. Goal conditions and
  object positions are never read.
- **Checked:** `python -m apps.libero.verify_inputs` loads the 9 tasks that contain every kind of
  room, fixture and step in all 130, and confirms each input changes the core's scores.
- **Not trained yet**, so there are no results from this design.

**Who moves the arm (decided 31 Dec 2026): the core decides, MiniVLA moves.** The core picks from a
list; LIBERO needs seven continuous numbers 20 times a second. So the core chooses what to try next
at the start and after every missed grab, stuck or idle arm, and MiniVLA carries it out
(`apps/libero/core_control.py`). MiniVLA is therefore both the baseline and a part of our model,
which any report must say. The core moving the arm itself is future work.

| Run (`eval_libero --context ...`) | What it shows |
|---|---|
| `off` | MiniVLA alone, the baseline |
| `memory` | MiniVLA + hand-written rules: **the bar the core has to beat** |
| `core` | MiniVLA + the core. Untrained for now, so not a result |
| `rules` | the core's loop with the hand-written rules deciding; equals `memory` (unit-tested) |

Each `core` or `rules` run logs every decision with what the core saw, which is the raw material for
training it. Collect that on starting layouts outside the test (trials 0-4 are the test).

**First learning check (31 Dec 2026, Mac).** 24 practice attempts (half rules, half random choices),
90 decisions. The core learns to predict whether a step gets finished before the next decision;
each of the 4 rounds was predicted by a core trained on the other 3 (`apps/libero/train_core.py`).

| | Error (lower is better) | Ranking after the start (0.5 = coin flip) |
|---|---|---|
| Better simple guess (per kind of choice) | **0.527** | 0.381 |
| Core with camera | 1.596 | 0.494 |
| Core without camera | 0.563 | **0.762** |
| Core without camera or dataset knowledge | 0.563 | 0.755 |

Without the camera there is a signal (0 of 24 runs with scrambled answers reached it), but it rests on
11 finished steps (95% range about 0.57-0.91) and does not beat the simple guess on error. With the
camera it memorises the 90 pictures. Dataset knowledge makes no difference here; all six tasks were
also in training, so this does not test it on new objects. Not a test score. Next: the larger batch, `docs/pc_practice_batch.md`.

### The trained Pokémon core, and CALVIN (1 Jan 2027)

**v16-C is connected.** The Pokémon team's trained weights (Phase 6, `g5-seed-2`) fit our core as they
are: same size, same format. One FrameMorph file now holds both parts:

| Part | Weights | State |
|---|---|---|
| Battles: battle encoder, decoder, action scoring | v16-C, unchanged and frozen | trained by the Pokémon team |
| Robot arm: LIBERO/CALVIN section, memory, dataset knowledge, option scoring | added on the same decoder | **not trained yet** |

Checked on 214 of the team's validation decisions: the battle scores inside FrameMorph are identical
to their model's. Because the core is frozen, training the robot section cannot change them. The
chosen moves had a mean simulated win rate of 71.6% (random core 67.7%, average option 68.7%, best
option 77.4%); this is a check of the connection, not a battle result. Whether battle training helps
the robot section is **not known**; `train_core --random-core` measures it.

**CALVIN** (`apps/calvin`, `docs/calvin_setup.md`) reuses LIBERO's memory, options, fields and
trainer. MiniVLA has no CALVIN weights, so VLA-Adapter, which has the same backbone, moves the arm and
is the baseline there. There are no CALVIN results yet.

## 3. Architecture (proposed)

```
 start of episode:  action manifest ──► action encoder ──► cached action embeddings ─────────────┐
                    goal prompt ("finish fast", "save energy", "win", "preserve team") ──┐        │
                                                                                         ▼        ▼
 each step:  ┌ FLEXIBLE INPUT MODULE ───────────────┐                              ┌ heads ─────────────┐
             │ image(s)  ─► DINOv2+SigLIP ─► projector ─┐                          │ action head:       │
             │ state text / action log ─► tokenizer ─┤                          │  legal + previews   │
             │ mode: text | image | text+image          │─► Qwen2.5-0.5B (MiniVLA)─► DECISION token ─► │ value heads: P(goal │
             └──────────────────────────────────────┘     (+ LoRA)      ▲          │  met) per action    │
             CONTEXT MODULE (events) ───────────────────────────────────┘          │ progress, tactical  │
               recent window · prioritized memory · ordered history · progress      └──────────┬─────────┘
                                                                                     mask → pick → revalidate
                                                                                     (or 7-D arm bins for LIBERO)
```

Mapping to the teammate's v14-D: their battle state encoder and observation encoder become one
**state encoder per domain** whose output is projected to Qwen's width (896); their Llama decoder
becomes MiniVLA's Qwen2.5-0.5B; their heads, goal prompts, DECISION token and selection step are
kept as they are. What v14-D lacks and MiniVLA adds is **vision**, which LIBERO needs.

**3.1 Flexible input module (decided, implemented in `apps/joint/inputs.py`).** The same weights
accept three input modes, chosen per step:

| Mode | What the model reads | Use |
|---|---|---|
| `text` | the state text / action log only; the vision encoders are skipped | domains with a structured state (Pokémon v14-D state, RPG menus/dialogue), and faster decisions |
| `image` | the image plus a minimal prompt: embodiment, task, bare action names. State text and per-action previews are removed, so the state must be read from the picture | camera-only tasks (LIBERO), and testing whether the model actually uses vision |
| `text+image` | the image plus the full action log | the default when both exist; identical to every earlier run, so old adapters reproduce |
| `auto` | whichever the observation has | inference default |

- **How:** text-only steps use Prismatic's unimodal path (no image patches inserted), so they cost
  no vision compute. "text" and "image" prompts start with an `Input:` line so the model knows
  what it was given.
- **Training:** `--modality-mix 0.6,0.2,0.2` randomly drops the image or the text per example
  (modality dropout), so one adapter learns all three modes; validation is reported per mode.
  Without the flag, training is text+image only, as before.
- **First check** (the existing adapter, trained on text+image only; 20 validation decisions per
  task per mode, so only a rough signal):

  | Task | text+image | text | image |
  |---|---|---|---|
  | Rover (chance ≈ 10%) | 14/20 | 13/20 | 2/20 |
  | Battle (chance ≈ 35%) | 11/20 | 12/20 | 12/20 |

  Decision time: text 0.49 s, image 0.52 s, text+image 0.73 s on the Mac. The rover result says
  the current model decides almost entirely from the text previews and barely uses the camera.
  Training with the modality mix is what forces it to learn from the image.

**3.1b Shared backbone (decided: MiniVLA).** MiniVLA's base VLM: DINOv2 + SigLIP vision,
Qwen2.5-0.5B language model, about 1.25B parameters. It already runs and fine-tunes on our 18 GB Mac
(about 0.5 s per decision, about 3 h per epoch on our 9.5k-decision set).

**3.2 Context module (the contribution), adapted from the Pokémon team's battle memory.**

The Pokémon team's `phase-2` branch (JarOfOz/Poke-Battle-Sim, `openvla/`, 16 Dec) already solves the
"VLAs have no context" problem for battles. It has four layers that are inserted into the model
input, plus an action-aware retrieval step:

| Layer | Pokémon implementation | What it keeps |
|---|---|---|
| Current state | `state_encoder.py`: categorical and numeric fields become embeddings | everything visible now |
| Recent window | `observed_features.history` / `observation_encoder.history`: last 8 events in detail | what just happened |
| Prioritized memory | `battle_memory` / `priority_battle_memory`: up to 32 older facts with counts and last-seen turns, **ranked by relevance to the current matchup and legal options**, with reserved slots | the older facts that matter now |
| Ordered history | `turn_history`: up to 48 turn groups; long battles merge adjacent groups | the shape of the whole episode |
| Progress | battle-to-date totals on the global token, so they survive trimming | how far along we are |
| Action-aware retrieval | `action_context.py`: each candidate action attends to the evidence about the entities it touches | the context relevant to *this* action |

All of it is **budgeted**: the layers are fitted into the remaining token budget in priority
order, so the input length stays bounded however long the episode runs. It is also tested:
feature versions 4–8 add one layer at a time, so ablations are built in.

**Proposal: generalize it into one domain-neutral context module.** Each domain converter emits
**events** in one shared schema, and the module applies the same five layers to any domain:

```python
Event(step: int, actor: str, kind: str, target: str | None, detail: dict, salience: float)
```

| Domain | Events | Progress |
|---|---|---|
| Pokémon | the team's existing events (moves, switches, faints, items) | KOs, potions used |
| Rover | moved, blocked, energy spent, site reached, teammate claimed a site, breakdown, new command | sites done / total, energy used |
| RPG | defined by the RPG converter (dialogue line, item gained, area entered, quest step) | quest steps done |
| LIBERO | **gripper closed/opened** (a natural sub-task boundary, read from the robot's own proprioception, so no privileged sim state), plus a keyframe image embedding at each one | sub-tasks completed |

What is reused and what is new:
- **Reused:** the layer design, budgeting, priority ranking and action-aware retrieval. We will ask
  the Pokémon team before importing code; their Pokémon-specific feature code stays in their repo.
- **New:** the domain-neutral event schema, and visual keyframe events for LIBERO. **Correction
  (2026-12-22):** an earlier draft said no public VLA has this kind of memory. That is wrong:
  MemoryVLA (arXiv 2508.19236), HELM (2604.18791) and KeyMemVLA (2611.32081) all add episode
  memory, and the first two report LIBERO-Long results. The paper cannot claim memory for VLAs as new; the claim has to be
  narrower (one event memory shared across domains), and these are required related work.
- **Ablation ladder:** state only → + recent window → + prioritized memory → + ordered history →
  + action-aware retrieval, the same order the Pokémon versions use.

**[DECIDE]** Confirm with the Pokémon team that we may build on their design and code, and who
maintains the shared version.

**3.3 Actions: read at start-up, scored by meaning (decided).**

The rover test, not the model, decides which actions exist. At the start of each episode the
converter declares an **action manifest**, and the model reads all of it before the first step:

```python
ActionSpec(name: str,                 # "jump west", "use Absorb", "talk to innkeeper"
           description: str,          # what it does, in words
           params: dict,              # e.g. direction, energy cost, duration
           preconditions: str | None) # when it is legal, if known
```

- **Start-up:** each action is encoded once into an embedding, then cached for the episode. This
  generalizes the Pokémon team's `BattleActionHead`, which scores candidates by their features
  rather than by a fixed output index.
- **Each step:** the converter marks which actions are legal now. The model scores only those,
  using the current state and context, and picks the best. It never produces an illegal action.
- **Any action set:** a test with 5, 17 or 40 actions, or new actions the model has never seen,
  works without changing the model, because actions are matched by meaning, not position. This
  replaces our current option-number head, which is capped at 16 options.

**Efficiency, "the most efficient solution for the goal" (adopted from v14-D):**
- **Goal prompt:** each episode states the goal to optimize. Rover goals: "complete the mission",
  "finish fast", "save energy", "keep the team safe"; Pokémon keeps v14-D's four.
- **Training target:** for each legal action, playouts in the simulator estimate the chance the
  goal is met (and its cost) if that action is taken. The value heads learn these with v14-D's
  per-goal BCE, plus v14-D's choice / imitation / rehearsal losses. Imitating A* stays as the
  imitation term, not the only signal.
- **Action previews:** each candidate carries a preview of its effect. The rover action log
  already has terrain, energy cost and goal distance per action; Pokémon has hit %, damage range.
- **Metrics:** success rate, plus **efficiency = optimal cost / actual cost** (1.0 means as
  efficient as the planner), reported per test.

**LIBERO (continuous arm actions):** LIBERO's action space is a 7-D vector, not a list.
**[DECIDE]**
- (a) Discretize it into 256 bins per dimension, as MiniVLA does (recommended first: it matches the
  floor exactly, so the comparison isolates the context module).
- (b) A flow-matching head, as FLOWER does (later, if time allows).

## 4. Data contract: what each domain converter must provide

Each domain owner writes a **converter** from their environment to one shared record and step
interface. It extends the current `core/embodied` types:

```python
Observation(
    images: list[np.ndarray],      # zero or more RGB frames (main camera, wrist, game screen)
    instruction: str,              # task / human command for this step
    goal: str,                     # the goal prompt to optimize (section 3.3)
    state_text: str,               # visible state as text (today's action_log body); may be ""
    input_mode: str = "auto",      # text | image | text+image (section 3.1)
    events: list[Event],           # what happened since the last step (section 3.2)
    legal: list[str] | None,       # names of the manifest actions that are legal now
    action_dim: int | None,        # 7 for LIBERO (continuous); None for manifest domains
    episode_id: str, step: int,    # needed so memory can follow an episode
)
# declared once per episode, before step 0:
manifest: list[ActionSpec]         # every action this test makes available (section 3.3)
goal_cost: float | None            # the optimal planner's cost, for the efficiency metric
```

Training records add the expert's action (a manifest action name or a continuous vector), the
per-goal playout success and cost of every legal action (for the value heads), and the split.
At least one of `images` and `state_text` must be present; the input module handles the rest.
**Records must be ordered by episode and step.** The memory needs whole episodes, not shuffled
single steps, and this is the main change from our current dataset.

| Domain | Data source | Expert |
|---|---|---|
| Rover (Ken) | our MuJoCo rover team sim | A* planner (existing) |
| Pokémon | Showdown + cartridge NPC AI | NPC AI (existing exporter) |
| RPG | RPG converter (another member; game TBD) | TBD |
| LIBERO | subsets A/B: no training data needed (released MiniVLA LIBERO-90 checkpoint); subset C: LIBERO-Goal demos, 1.84 GB RLDS | human teleop demos |

## 5. Evaluation plan

### 5.1 LIBERO: small subsets we can run

Full LIBERO protocol: 50 trials per task, 500 per suite. On the Mac at about 0.5 s per step, a
LIBERO-Long trial (up to 520 steps) takes about 4 minutes, so one full suite is about 35 hours.
These subsets are designed to answer our question with far less:

| Subset | Tasks | Why | Data / weights needed |
|---|---|---|---|
| **A. LIBERO-Compose-6** (main test) | the 6 LIBERO-Long tasks whose **both** steps are LIBERO-90 tasks the floor model already knows (list below) | tests context: the floor was trained on each step alone but not on the combined task. A failure can come from sequencing/memory **or** from the unfamiliar two-part instruction; see the control below | none beyond the MiniVLA LIBERO-90 checkpoint (5.6 GB) |
| **B. Matched single steps** | the 12 LIBERO-90 tasks that make up subset A | the control: success on single steps without needing memory | same checkpoint |
| C. LIBERO-Goal | 10 tasks, one shared scene, different goals | instruction following and goal context; smallest dataset | 1.84 GB RLDS (needs fine-tuning, not in LIBERO-90) |
| D. Full LIBERO-10 / LIBERO-90 | 10 / 90 | the published comparison, if we get a GPU | 3.66 GB / LIBERO-90 data |

**Subset A, LIBERO-Compose-6** (each Long task is made of two LIBERO-90 single-step tasks):

| LIBERO-Long task | Step 1 (LIBERO-90) | Step 2 (LIBERO-90) |
|---|---|---|
| LR2: put both the alphabet soup and the tomato sauce in the basket | alphabet soup → basket | tomato sauce → basket |
| LR1: put both the alphabet soup and the cream cheese box in the basket | alphabet soup → basket | cream cheese box → basket |
| K3: turn on the stove and put the moka pot on it | turn on the stove | moka pot → stove |
| K4: put the black bowl in the bottom drawer of the cabinet and close it | black bowl → bottom drawer | close the bottom drawer |
| LR5: white mug on left plate, yellow-and-white mug on right plate | white mug → left plate | yellow-and-white mug → right plate |
| LR6: white mug on the plate, chocolate pudding right of the plate | white mug → plate | pudding → right of plate |

The other 4 LIBERO-Long tasks are not in subset A (they are the `rest` subset, run 2026-12-29): each has a step that isn't a LIBERO-90 task (the cream
cheese in scene LR2, the book in the *back* compartment, the left moka pot, the mug *into* the
microwave).

**Budget (measured 2026-12-20/21):** about 0.55 s per control step on the Mac (MPS, bf16 or
float32). One trial per task for A + B took about 55 minutes; 5 trials on B took 2.2 hours; 10
trials per task on A + B is up to about 9 hours.

**First floor run (2026-12-20, 1 trial per task, `runs/libero_floor_t1`):** compose 0/6, steps 6/12.
Steps solved: moka pot on stove, turn on stove, close bottom drawer, white mug left plate,
yellow-white mug right plate, white mug on plate. All 5 pick-into-basket steps failed, as did bowl
into drawer and pudding right of plate. 6/12 is one attempt per task (see the 5-trial result and correction below); with one
trial per task that may be noise or a difference in our setup (Mac/MPS, bf16), not yet known.

**Precision check (2026-12-21, `runs/libero_fp32_check`):** the same model in float32, same start
states. Tomato sauce into basket (id 54) now succeeded in 115 steps; cream cheese into basket (47)
still failed. float32 runs at the same speed (about 0.52–0.58 s per step), so all later floor runs use
`--precision float32`.

**Floor on subset B, 5 trials per task, float32 (2026-12-21, `runs/libero_steps_t5_fp32`): 37/60 =
62% (95% range about 49–73%).** About 2.2 hours.

| Step (LIBERO-90 id) | Success |
|---|---|
| turn on the stove (20) | 5/5 |
| close the bottom drawer (22) | 5/5 |
| black bowl into the bottom drawer (24) | 5/5 |
| white mug on the left plate (67) | 4/5 |
| tomato sauce into basket (54) | 4/5 |
| moka pot on the stove (19) | 3/5 |
| alphabet soup into basket (50) | 3/5 |
| cream cheese into basket (47) | 2/5 |
| yellow-white mug on the right plate (68) | 2/5 |
| white mug on the plate (72) | 2/5 |
| alphabet soup into basket (46) | 1/5 |
| chocolate pudding right of the plate (70) | 1/5 |

- **Same start states as the bf16 run (trial 0):** float32 solved 8/12 against bf16's 6/12. It
  gained bowl into drawer and tomato sauce into basket, and lost nothing.
- **Against the published score: it matches (corrected 2026-12-28).** Stanford reports **61.4%** on
  LIBERO-90 for this exact variant (one frame, plain action bins;
  https://ai.stanford.edu/blog/minivla/). Our 62% on 12 of those tasks agrees, so our Mac setup
  reproduces their model. The 86.0% used earlier in this document comes from the FLOWER table and is
  not this variant's score. Stanford's own better variants (action chunks, history, wrist camera)
  reach 77-82%.
- **For the paper:** compare against this measured floor (62% on B) and cite 61.4%, not 86%.

**Floor on subset A, 5 trials per task, float32 (2026-12-21, `runs/libero_compose_t5_fp32`): 0/30
(95% range 0-11%).** Every attempt ran the full 520 steps. About 2.6 hours.

| Two-step task | Step 1 alone | Step 2 alone | Combined |
|---|---|---|---|
| K4: bowl in bottom drawer + close it | 5/5 | 5/5 | 0/5 |
| K3: turn on stove + moka pot on it | 5/5 | 3/5 | 0/5 |
| LR2: alphabet soup + tomato sauce | 3/5 | 4/5 | 0/5 |
| LR5: white mug left + yellow-white mug right | 4/5 | 2/5 | 0/5 |
| LR6: white mug on plate + pudding right | 2/5 | 1/5 | 0/5 |
| LR1: alphabet soup + cream cheese | 1/5 | 2/5 | 0/5 |

- If the two steps were independent, the single-step rates would predict about 13/30. Weak
  single-step skill therefore does not explain 0/30, most clearly on K4 and K3.
- **This alone does not show that missing memory is the cause.** The checkpoint never saw two-part
  instructions, and this run did not log whether step 1 was completed. Hence the control below.
- **Fair comparison:** if our model trains on two-step demonstrations, the floor needs the same
  training with context off. Otherwise the gain could come from the data, not the context module.

**Instruction-switching control (`--switch-instructions`, `runs/libero_compose_t5_fp32_switch`):
0/30, but step 1 was done in 21/30.** Same start states, precision and 520-step limit. The model
gets step 1's LIBERO-90 instruction, then step 2's once step 1's goal has held for 10 control steps.

| Two-step task | Step 1 done | Step 2 done after it | Step 2 alone (subset B) |
|---|---|---|---|
| K4: bowl in bottom drawer + close it | 5/5 | 0/5 | 5/5 |
| K3: turn on stove + moka pot on it | 5/5 | 0/5 | 3/5 |
| LR5: white mug left + yellow-white mug right | 4/5 | 0/4 | 2/5 |
| LR6: white mug on plate + pudding right | 3/5 | 0/3 | 1/5 |
| LR2: alphabet soup + tomato sauce | 2/5 | 0/2 | 4/5 |
| LR1: alphabet soup + cream cheese | 2/5 | 0/2 | 2/5 |

- **Step 1 works in the combined scenes:** 21/30, against 20/30 in subset B.
- **Step 2 never works after step 1:** 0/21, where the subset B rates predict about 13/21. Step 1
  finished by control step 195 at the latest, leaving at least 325 steps for step 2.
- **So the floor's failure is not only missing context.** Even when told exactly which step it is
  on, it cannot do step 2 from where step 1 ends. Likely causes, not yet separated: the arm is not in
  the home pose that LIBERO-90 demos start from, or the scene looks different after step 1.
- **Consequence for the design:** adding context to this checkpoint without new training is unlikely
  to move subset A. The model also needs training on step-to-step transitions (e.g. LIBERO-Long
  demos), with context off vs on under identical training.

**Arm-reset control (`--switch-instructions --reset-arm`, 2026-12-22,
`runs/libero_compose_t5_fp32_switch_reset`): 6/10, against 0/10 without the reset.** Same start
states and settings, on the two tasks where step 1 always succeeds. When step 1 is done, the arm and
gripper are put back in their start pose; no object is moved, and step 1 stayed done in all 10.

| Two-step task | Combined instruction | + instruction switch | + arm reset | Step 2 alone |
|---|---|---|---|---|
| K4: bowl in bottom drawer + close it | 0/5 | 0/5 | 4/5 | 5/5 |
| K3: turn on stove + moka pot on it | 0/5 | 0/5 | 2/5 | 3/5 |

- **On these two tasks, the arm pose after step 1 is a main cause of the failure.** The 6 against 0
  on matched start states is unlikely to be chance (exact paired test p = 0.03), and 6/10 is close to
  step 2's 8/10 on its own. The changed scene is at most a smaller factor.
- **Not tested:** the other 4 tasks, and arm reset with the combined instruction (no switch), which
  would show how much being told the current step matters once the arm pose is fixed.
- **Diagnostic only:** the reset teleports the arm and the switch reads the simulator's goal
  checks, so 6/10 is neither a method nor a floor score.
- **Consequence:** training must include the transition between steps (LIBERO-Long demos contain
  it). Compare context on vs off under that same training.

**What failure looks like (2026-12-22, `runs/libero_failures_video`, 6 recorded failures):** in all
6, the arm stops making progress and stays stuck until the step limit. None recovered. Two kinds:

| Kind | Attempts | What happens |
|---|---|---|
| **Parked** (commands about 0) | cream cheese -> basket; stove -> moka pot; soup -> cream cheese | The arm holds still. Cream cheese: grasped and carried to the basket, never released. The other two: step 1 done, then the arm never sets off for step 2 |
| **Jammed** (keeps commanding motion, arm does not move) | soup -> basket; pudding; bowl -> close drawer | Soup and pudding: gripper comes down 7-8 cm from the object and keeps pushing at table height. Bowl: arm wedged by the open drawer |

- **Likely mechanism (inference):** the floor sees one frame and decodes greedily, so an unchanged
  view gives nearly the same action again. For the parked handoffs, LIBERO-90 demos end when a step
  is done, so "done" may have been learned as "stay still".
- **For the design:** a policy that cannot see that it has been stuck has no signal to change its
  behaviour, which is a direct use for attempt memory (time without motion, last grasp result).
- **Required baseline:** a simple unstick rule (no motion for 20 steps -> sample actions or back
  off) may fix part of this with no learning. Memory has to beat it.
- Six chosen failures show the failure mode, not how often each kind occurs.

**Self-built episode memory on subset A (2026-12-28, `runs/libero_compose_t5_fp32_memory`): 12/30
(40%, 95% range 25-58%), against 0/30 for the floor.** Same weights, start states, precision and
520-step limit; no training. Rules were fixed before the run (`runs/frozen_context_v1`), after
development on other start states (trial 5). It uses the robot's own sensors and the instruction
text, not the simulator's goal checks.

| Two-step task | Floor | + memory | Step 1 done (memory run) |
|---|---|---|---|
| K4: bowl in bottom drawer + close it | 0/5 | 3/5 | 5/5 |
| K3: turn on stove + moka pot on it | 0/5 | 2/5 | 5/5 |
| LR2: alphabet soup + tomato sauce | 0/5 | 2/5 | 3/5 |
| LR5: white mug left + yellow-white mug right | 0/5 | 2/5 | 4/5 |
| LR6: white mug on plate + pudding right | 0/5 | 2/5 | 4/5 |
| LR1: alphabet soup + cream cheese | 0/5 | 1/5 | 1/5 |

- **What was added:** `apps/libero/self_context.py` splits the instruction by text rules, records
  grasps, misses, releases, stuck and idle periods, and then homes the arm, retries or moves on.
- **Simple retry is not enough (2026-12-28, `runs/libero_compose_t5_fp32_retry`): 0/30.** Sending the
  arm home whenever it is stuck, with the full instruction and no memory, solved nothing, although
  it recovered 72 times over 29 attempts. Same start states and step limit.
- **Which part helps:** splitting the instruction alone gives 0/30 (the simulator-told switching run),
  going home alone gives 0/30, and the full module gives 12/30. So the gain needs the parts together:
  splitting, tracking which step is done, and recovery. No run removes only the tracking.
- **The other 4 LIBERO-Long tasks (2026-12-29, `runs/libero_rest_fp32_{off,memory}`): 1/16 with memory,
  1/16 without.** Four attempts per task, same starts and limit, frozen rules. The one success (book, start 3)
  is the same attempt both times and the memory never intervened. Each task has a step that isn't a LIBERO-90
  task, so the likely reason is a missing skill, which memory cannot add; the separate steps were not tested.
  All 10 tasks: 1/46 without memory, 13/46 with it.
- **Subset B, short check (`runs/libero_steps_t1_fp32_memory`): 8/12 with memory, 8/12 without,** same
  start states, one attempt per task, same tasks solved. It retried the 4 failures and rescued none.
  So the memory helps between steps, not with a step the model cannot do.
- The recovery rules are hand-written, not learned.

**Readout:**
- **Floor:** MiniVLA LIBERO-90 (single frame) on A and B.
- **Extra baseline:** MiniVLA history-2 on A and B.
- **Ours:** context off vs on.
- **Hypothesis:** every model does well on B. On A, the floor drops (confirmed: 0/30) and our context
  module recovers more than the same training without context (untested; the untrained,
  rule-based version gets 12/30). Reference numbers: OpenVLA 53.7% and FLOWER 94.9% on full LIBERO-Long.

### 5.2 Our own domains

**Unified model on battles, first run (2026-12-28):** LIBERO-90 weights frozen + a LoRA battle
add-on (`runs/unified_battle_lora`), on for battles and off for LIBERO. Test split, mirror teams.

| Model | Agreement with cartridge AI (300) | Wins (30) |
|---|---|---|
| LIBERO weights, no battle training | 38.7% | 8/30 |
| LIBERO weights + battle add-on | 37.7% | 11/30 |
| Earlier MiniVLA trained on battles + rovers (other base) | 49.7% | 19/30 |

Chance agreement is 34.5%. **No clear gain yet.** The run was cut short: 342 steps, 0.63 of one pass
(the earlier model had 1,501 steps), because the Mac slept with the lid closed. What it did learn
is to answer with a listed option (unlisted first choice: 96% -> 1%). Whether more steps are enough
or the arm-trained base is a worse start is not known.

**Resumed training (2026-12-28):** to step 601 (1.1 passes). Validation agreement (100 decisions): 40, 43,
44, 47, 43% at steps 0, 200, 342, 400, 600. Stopped by a rule set beforehand (below 48% at step 600).
The 300-decision and 30-battle results above are from step 342, before resuming.

**One memory for every task (2026-12-28):** `EpisodeContext` in `core/embodied/context.py` stores what
was tried, in which situation, and whether it worked. It contains nothing about robots or Pokemon. A
task supplies a small adapter with two functions, `situation` and `outcome`; a task without one (the
RPG, for now) gets a default that checks whether any status value changed. Battles use
`apps/pokemon_battle/memory.py`. LIBERO writes to the same `EpisodeMemory` through its own rules in
`apps/libero/self_context.py`, which stay fixed so the 12/30 result remains valid.

In battles the memory leaves out options that failed twice (or were immune once) against the same foe.
Test trainers; 1,000 battles each way for the simple players, 300 each way for MiniVLA:

| Player | Memory off | Memory on | Difference (95% range) |
|---|---|---|---|
| Unified MiniVLA (battle add-on, step 400) | 23.7% (71/300) | 28.3% (85/300) | +4.7 points (-2.3 to 11.7) |
| Pooled model (trained on both tasks, update 200) | 25.3% (76/300) | 29.3% (88/300) | +4.0 points (-3.1 to 11.1) |
| Random | 24.9% | 26.8% | +1.9 points (-1.9 to 5.7) |
| Hand-written rules | 64.4% | 62.1% | -2.3 points (-6.5 to 1.9) |

**A gain for MiniVLA is possible but not proven;** the simple players show none. MiniVLA's choices with
no effect fell from 22% to 13%. An earlier run of 100 each way gave 23 and 32 wins; its 9-point gap
shrank in the larger run. Without the memory the model is at random level. Untested: giving the memory to the model as input, which needs training. These runs used the test
trainers, so any tuning from here on should use the validation trainers.

**Varied retries (2026-12-29, tried and dropped):** mode `varied` in `apps/libero/self_context.py`. When a step
has already failed, the next try starts 5 cm from the usual pose, in a direction not used yet. The
`memory` and `retry` modes behave exactly as in the locked version. Practice uses start states 5 and 6,
which are not in the 30-attempt test. On 8 practice attempts of 4 hard single steps the current memory
solved 5 and varied retries 3 (of the 5 attempts that needed a retry: 2 against 0).

**Movement memory and distance from the goal (2026-12-29, Ken's design, no gain in practice):** mode `goal`.
`apps/libero/movement.py` stores, for each step, where the hand grabbed and let go in the LIBERO-Long
human demonstrations (median arm position, and the approach pose 15 steps before). Single demonstrations
are typically 1.6-4.2 cm from that spot; our recorded failures stopped about 7 cm from the object. The
memory tracks the arm's distance to the spot, notices when it stops shrinking, and after a failed try
moves to the approach pose instead of the start pose. The model still makes the first try and every grab.
No training and no simulator object positions. Limits to report: it uses demonstrations of the tested
tasks, which plain MiniVLA has not seen; it works because LIBERO puts objects in nearly the same place
each time. An estimate from the camera image would generalise, but needs a small trained part.

Practice on the original weights (start 5, 6 two-step tasks, one attempt each): `goal` 1/6, `memory` 2/6. It flagged
the arm off course in 4 of 6 attempts and solved none of those. Too few to rank them, and `memory` was tuned on
start 5, so it has an advantage there. `memory` stays the main version; `goal` was not run on the test. The pooled
model solved 0/6 from the same starts with the memory on.

**Pooled joint training (Ken's design; trained and tested 2026-12-29):** `apps/joint/finetune_pooled.py`.
One shared LoRA on the frozen LIBERO-90 checkpoint. Training alternates battle, arm, battle, arm, and
every weight update averages equal numbers of both. The same weights are used for both tests, with no
switching. Training data: cartridge-AI battle decisions and human LIBERO-Long demonstrations, never the
test battles or test start layouts. Each task is validated separately, and a checkpoint is kept only if
neither is worse than before training. Because the demonstrations cover the tested two-step tasks, the
comparison for LIBERO is the same training without battles, not only plain MiniVLA. About 5.1 s per update of 4 + 4 examples
on the Mac. The arm loss starts near 8 although the targets decode back to the demonstrated actions: the
checkpoint is very sure of slightly wrong moves. Progress is therefore judged by movement error. Starting
point (100 validation examples each): arm error 0.214, battle agreement 40%. Rule set beforehand: stop at
update 400 if no checkpoint improves on that without making either task worse.

Result: 1,090 updates in 112 minutes on the Mac. Validation (100 examples per task):

| Update | Arm error (lower is better) | Battle agreement |
|---|---|---|
| 0 | 0.214 | 40% |
| 200 (saved as best, the version tested) | 0.191 | 51% |
| 400 | 0.182 | 46% |
| 600 | 0.179 | 36% |
| 800 | 0.167 | 42% |
| 1,090 | 0.165 | 32% |

The arm kept improving; the early battle gain did not last. On 300 test decisions the update-200 version agrees
with the cartridge AI 39.7% of the time (chance 34.5%), and it wins at random level: 76/300 with memory off,
88/300 with it on.

**LIBERO: the arm froze (0/9, test stopped early).** Same memory, same starts, without this training: 4/9. In the
demonstrations 13-43% of the values per movement dimension are exactly 0, and greedy decoding takes the single
likeliest bin, which became "no movement". `--decode median` in `eval_libero` takes the median of the predicted
distribution instead (gripper unchanged). On 24 held-out mid-task frames: error 0.179 -> 0.114 and direction match
0.70 -> 0.84 from the untrained greedy model to update 1,090 with the median; the median does not help the untrained
model (0.185, 0.70). Chosen on demonstration frames, not test starts. Practice with update
1,090 and the median (start 5, not in the test, 6 tasks): 0/6 with memory off, 0/6 with it on. The arm no longer
freezes at the start and finished step 1 in 5 of 12 attempts, but never both steps, so the 30-attempt test was not run.
Training saw only about 5% of the demonstration frames. The battle results above are for update 200, so battles must be repeated for the final version.

| Benchmark | Measure | Compare |
|---|---|---|
| Rover team | mission success, **efficiency vs the optimal planner**, held-out maps and held-out action sets | rules; context off vs on |
| Pokémon | mirror-match win rate vs the cartridge AI | rules; the Pokémon team's model; context off vs on |
| RPG | **[DECIDE]** with the RPG owner | |

The key experiment in every row is the same model with context **on vs off**.

## 6. Compute reality

- The Mac (18 GB) can run and LoRA fine-tune a model of about 1B parameters, at about 3 h per
  10k steps of data. LIBERO evaluation (robosuite / MuJoCo) runs on the CPU and is slow; we haven't
  measured it yet.
- Full LIBERO-90 training (90 tasks × 50 demos, roughly 100k+ frames) would take days on the Mac.
  **[DECIDE]** Is GPU access available (lab machine, Colab Pro, rental)? If not, LIBERO subsets A
  and B need no LIBERO training, only evaluation, which runs overnight on the Mac.

## 7. Earlier work kept separately

The generated rover and Pokémon dataset, the joint benchmark, and its results (MiniVLA fine-tuned on
both tasks: 70.0% rover / 49.7% battle agreement) move to a **separate paper on generating rover
tests**. The code stays in `apps/joint` and the results in `runs/`. Exporting them to their own
paper file is pending the team's go-ahead.

## 8. Proposed order of work

1. Agree on the **[DECIDE]** items above.
2. Set up LIBERO in its own environment and run the MiniVLA LIBERO-90 floor on subsets A and B;
   this gives the floor numbers.
3. Settle the shared converter interface: `Event`, `ActionSpec`, `Observation` (section 4).
   Ken: rover converter with an action manifest. Pokémon team: battle converter. RPG owner: RPG
   converter.
4. Build the generalized context module (from the Pokémon battle memory), the per-domain state
   encoders, the start-up action encoder, the DECISION token and v14-D's heads on the MiniVLA
   base. The flexible input module (step 0) is done.
4b. Rover playout labels: per-goal success and cost of every legal action, from the rover sim.
5. Train jointly on all domains, then run the ablation ladder (section 3.2) on LIBERO subset A and
   every domain benchmark.

## Open questions

1. RPG: which game and environment (owner: another team member).
2. LIBERO action head: discrete bins (recommended first) or flow matching?
3. GPU access: yes or no, and which machine?
4. LIBERO setup on the Mac: LIBERO's simulator (robosuite) pins older MuJoCo versions than our
   rover sim, so it needs its own environment. This is not tested yet.
5. Rover action manifest: which fields (name, description, energy cost, preconditions) your rover
   converter can provide.
6. Do the Pokémon team agree to us building on their battle-memory design and code (section 3.2)?
7. For the v14-D author: were the reported results from the 2-layer model; is 7B OpenVLA required
   or was it the original plan; can the state encoder output width be set to 896 for Qwen?
8. Modality mix for the first joint training run: 0.6 / 0.2 / 0.2 (text+image / text / image) is
   the proposed default.
