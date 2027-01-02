# FrameMorph: running the CALVIN tests (Windows, macOS or Linux)

CALVIN gives a robot arm **five instructions in a row**. The score is how many it finishes before its
first failure, averaged over the chains (0 to 5). The code is ready; your job is the setup, the
checks and the runs below.

**What has been checked, on a Mac:** the simulator, both cameras, the goal checks, all 1,000 official
chains, and that the inputs listed in step 4 reach FrameMorph's core.
**What has not:** anything on Windows, and the arm model's real weights (3 GB). Do step 5 before any
long run.

## 1. Folders

First finish `docs/libero_setup.md`, steps 1, 2 and 2b. CALVIN uses the same Python environment. Then,
in the folder that holds the other repositories (for example `C:\pca`):

```powershell
git clone --recurse-submodules https://github.com/mees/calvin.git
git -C calvin checkout fa03f01f19c65920e18cf37398a9ce859274af76
git clone https://github.com/OpenHelix-Team/VLA-Adapter.git
git -C VLA-Adapter checkout 23fa0c9c159e2aa04341cdd3e924f44061311060
```

Do not install either one: they are found by folder. CALVIN's 166-517 GB dataset is **not** needed.

## 2. Install (from this repository's folder)

`pybullet`, the physics engine, has to be compiled on Windows. Install **Microsoft C++ Build Tools**
first (from visualstudio.microsoft.com, tick "Desktop development with C++"), then:

```powershell
.venv-libero\Scripts\python -m pip install --no-deps -r requirements-calvin.txt
```

If it will not compile, use WSL2 (Ubuntu), where pybullet installs ready-made, and follow both guides
there with `python3.11` and `.venv-libero/bin/python`.
On a Mac, put `CFLAGS="-Dfdopen=fdopen -Wno-everything"` in front of the command.

## 3. Download the arm model (about 3 GB)

```powershell
.venv-libero\Scripts\python -c "from huggingface_hub import snapshot_download; snapshot_download('VLA-Adapter/CALVIN-ABC-Pro')"
```

**Why not MiniVLA?** MiniVLA's published weights only know LIBERO. VLA-Adapter has the same backbone
as MiniVLA (Qwen2.5-0.5B with DINOv2 and SigLIP) and was trained on CALVIN's scenes A, B and C; the
test is in scene D. So on CALVIN **VLA-Adapter alone is the baseline**, and FrameMorph is our core
deciding while VLA-Adapter moves the arm. `--mover minivla` also works, but expect about 0.

## 4. Check before testing (under a minute each)

```powershell
.venv-libero\Scripts\python -m apps.calvin.simulator
.venv-libero\Scripts\python -m apps.calvin.verify_inputs
.venv-libero\Scripts\python -m pytest -q tests\test_calvin.py
```

The first must name your NVIDIA card and say `simulator and both cameras work`. The second runs the
12 chains that contain all 34 tasks and must end with `everything reaches the core`. It covers the
instruction, arm, memory and dataset knowledge. The cameras go to the arm model only, not yet to the
core.

## 5. First real run: 10 chains

```powershell
.venv-libero\Scripts\python -m apps.calvin.eval_calvin --context off --chains 10 --record --out runs\calvin_first
```

Watch a video or two in `runs\calvin_first`. VLA-Adapter's authors report an average of 4.50, so
**most chains should get several tasks done. If the average is below about 3, stop and send us the
folder**: something is wrong with the setup, and longer runs would be wasted. Note the seconds per
chain, to choose how many chains fit in the time you have.

## 6. The test

Use the same number of chains for every run, and decide it before looking at results. CALVIN's
standard is 1,000; 100 or 200 is fine for us if the paper says so.

```powershell
.venv-libero\Scripts\python -m apps.calvin.eval_calvin --context off --chains 200 --out runs\calvin_plain
.venv-libero\Scripts\python -m apps.calvin.eval_calvin --context rules --chains 200 --out runs\calvin_rules
```

| Run | What it is |
|---|---|
| `calvin_plain` | VLA-Adapter alone: the baseline |
| `calvin_rules` | + our memory, with hand-written rules deciding |
| `calvin_core` | **FrameMorph**: + our memory, with the trained core deciding (step 7) |

- **Interrupted? Run the same line again.** Finished chains are kept. It refuses to mix settings.
- Each folder gets `summary.md` with CALVIN's table and the result per task.
- The rules were tuned on LIBERO and are used unchanged, so they may not help here.

## 7. Practice, training and FrameMorph's own test

```powershell
.venv-libero\Scripts\python -m apps.calvin.eval_calvin --context collect --chains 300 --out runs\calvin_practice
.venv-libero\Scripts\python -m apps.libero.train_core runs\calvin_practice --check
.venv-libero\Scripts\python -m apps.libero.train_core runs\calvin_practice --no-camera --out weights\calvin_core.pt
.venv-libero\Scripts\python -m apps.calvin.eval_calvin --context core --core-weights weights\calvin_core.pt --chains 200 --out runs\calvin_core
```

- Practice chains are separate from the test, and the program refuses to train on test chains.
- Train only if `--check` shows a core version beating both "guess" rows
  (`docs/pc_practice_batch.md`, step 4 explains the table).
- Do not retrain after seeing a test result. `WARNING: UNTRAINED core` means the weights were not given.

## 8. What the paper must say

- We follow CALVIN's own limit of **360 steps per task**. VLA-Adapter's 4.50 allowed **800**, so our
  numbers cannot be compared with it directly. Compare only runs made here, on one PC.
- Pictures are drawn on the CPU instead of with EGL, so textures differ slightly from other papers'.
- The number of chains, if it is not 1,000.

## 9. Send back

Zip the `runs\calvin_*` folders; they are not on GitHub.
