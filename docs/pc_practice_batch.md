# FrameMorph: practice batch, training and test on the Windows PC

First finish `docs/libero_setup.md` up to and including step 4 (both checks must pass). Then run
everything here in PowerShell, from this repository's folder. **Not yet run on Windows.**

## 1. Get the PC ready

- Pull the latest `robot-vla-hci`. Plug the PC in, close games and other programs that use the GPU.
- `powercfg /change standby-timeout-ac 0` stops it from sleeping. Pause Windows Update for the day.
- Optional: copy the Mac's 24 attempts (`runs/core_practice_mac`, 5 MB, not on GitHub) into `runs\`.

## 2. Measure the speed: one round (6 attempts)

```powershell
.venv-libero\Scripts\python -m apps.libero.eval_libero --subset compose --first-trial 14 --trials 1 --precision float32 --context collect --out runs\core_practice_pc
```

Each finished attempt prints a line with `"seconds"`. Six attempts took about 20 minutes on the Mac.
Multiply the PC's time for this round by 36 for the full batch (about 12 hours at the Mac's speed).

## 3. The full batch: 36 rounds, 216 attempts

```powershell
14..49 | ForEach-Object { .venv-libero\Scripts\python -m apps.libero.eval_libero --subset compose --first-trial $_ --trials 1 --precision float32 --context collect --out runs\core_practice_pc }
```

- **Interrupted? Run the same line again.** Finished attempts are kept and skipped.
- Short of time? Stop after any round (Ctrl+C); every round has all six tasks.
- Start layouts 0-4 are the test, 5-13 were used on the Mac. Do not change `14..49` to include them;
  the program refuses 0-4.
- "Success" here is not a score: half of the choices are partly random on purpose.

## 4. Can the core learn from it?

```powershell
.venv-libero\Scripts\python -m apps.libero.train_core runs\core_practice_pc --features
.venv-libero\Scripts\python -m apps.libero.train_core runs\core_practice_pc --check
```

To use the Mac's attempts too, list both folders: `runs\core_practice_pc runs\core_practice_mac`.

Read the table's **Error** (lower is better) and **Ranking after the start** (0.5 is a coin flip).
Go on only if a core version beats both "guess" rows on both. From the Mac's 24 attempts, the core
without the camera had error 0.563 against 0.527 for the better guess, and ranking 0.762 against 0.381.

## 5. Train, then lock the weights

Decide **now**, from the table above and before any test, whether to use the camera: add `--no-camera`
if the version without it has the lower error.

```powershell
.venv-libero\Scripts\python -m apps.libero.train_core runs\core_practice_pc --no-camera --out weights\libero_core.pt
.venv-libero\Scripts\python -m apps.libero.train_core runs\core_practice_pc --no-camera --no-knowledge --out weights\libero_core_no_knowledge.pt
```

It must print `core: trainerai-v16c`; if it says `random`, do step 2b of `docs/libero_setup.md` first.
To measure what the battle training adds, train once more with `--random-core` and another `--out`.

Each file (a few MB) holds the whole model, **including the Pokémon team's trained battle weights**,
so ask them before committing one to this public repository. Do not retrain after seeing a test result, or the test no longer counts.

## 6. The test: four versions, 30 attempts each, all on this PC

| Run | What it is |
|---|---|
| `win_plain` | MiniVLA alone, the baseline |
| `win_memory` | MiniVLA + our hand-written memory rules |
| `win_core` | **FrameMorph**: the trained core decides, MiniVLA moves the arm |
| `win_core_no_knowledge` | FrameMorph without dataset knowledge |

```powershell
$common = "--subset","compose","--trials","5","--precision","float32"
.venv-libero\Scripts\python -m apps.libero.eval_libero @common --context off --out runs\win_plain
.venv-libero\Scripts\python -m apps.libero.eval_libero @common --context memory --out runs\win_memory
.venv-libero\Scripts\python -m apps.libero.eval_libero @common --context core --core-weights weights\libero_core.pt --out runs\win_core
.venv-libero\Scripts\python -m apps.libero.eval_libero @common --context core --core-weights weights\libero_core_no_knowledge.pt --out runs\win_core_no_knowledge
```

The bar is `win_memory` (the hand-written rules), not `win_plain`. Unlike the practice batch, tests do
**not** resume: after an interruption, delete that run's folder and start it again. If a run prints
`WARNING: UNTRAINED core`, the weights were not given.

## 7. Send back

Zip `runs\core_practice_pc` and the four `runs\win_*` folders (they are not on GitHub), plus `weights`.
