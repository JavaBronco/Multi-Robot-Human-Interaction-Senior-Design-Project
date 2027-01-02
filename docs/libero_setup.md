# FrameMorph: running the LIBERO tests (Windows, macOS or Linux)

Written for the Windows PC that will run the main tests. The Windows parts were checked from a Mac
(package availability, and the start-up fixes in unit tests) but **have not yet been run on Windows**.

## 1. Folders

Put these next to each other in one folder, for example `C:\pca`:

| Folder | Source |
|---|---|
| `Multi-Robot-Human-Interaction-Senior-Design-Project` | this repository, branch `robot-vla-hci` |
| `Poke-Battle-Sim` | the Pokémon team's repository, branch `phase-2` (the core model) |
| `LIBERO` | `github.com/Lifelong-Robot-Learning/LIBERO`, commit `8f1084e` |
| `openvla-mini` | `github.com/Stanford-ILIAD/openvla-mini`, commit `0822b36` |

A short path avoids Windows' 260-character limit; also run `git config --global core.longpaths true`.

## 2. Install (Python 3.11, in PowerShell, from this repository's folder)

```powershell
py -3.11 -m venv .venv-libero
.venv-libero\Scripts\python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
.venv-libero\Scripts\python -m pip install -r requirements-libero.txt
.venv-libero\Scripts\python -m pip install --no-deps -r requirements-libero-core.txt
.venv-libero\Scripts\python -m pip install --no-deps -e .
```

On macOS use `python3.11` for the first line, `.venv-libero/bin/python` for the rest, and install
torch without `--index-url`. Do not install `LIBERO` or `openvla-mini`: they are found by folder.

RTX 50-series cards need a newer torch than 2.5.1 (2.7 or later, `cu128`); older cards do not.

## 2b. Add the trained core (v16-C)

Ask the Pokémon team for the **Phase 6 archive**; it is not on GitHub. Copy the *contents* of its
`results/phase6/evaluation-6810/g5-seed-2` into `weights\trainerai-v16c` in this repository, so that
`weights\trainerai-v16c\policy.json` exists. The folders `backbone`, `state_encoder` and `tokenizer`
and the files `head.pt` and `policy.json` are enough (2.4 MB). It is then used automatically;
without it the core starts random. Git ignores that folder, because this repository is public.

## 3. Download the MiniVLA weights (about 5.6 GB)

```powershell
.venv-libero\Scripts\python -c "from huggingface_hub import snapshot_download; snapshot_download('Stanford-ILIAD/minivla-libero90-prismatic')"
```

The first model start also downloads its vision encoders, so stay online for it.

## 4. Check before testing

```powershell
.venv-libero\Scripts\python -m apps.libero.simulator
.venv-libero\Scripts\python -m apps.libero.verify_inputs --camera-model
```

The first checks the GPU, simulator, camera and weights. The second (about a minute or two) checks that
every kind of input in the 130 LIBERO tasks reaches the model, by loading the 9 tasks that contain
them all. It must end with `ALL INPUTS REACH THE MODEL`. It does not measure how well the model plays.

## 5. Run

```powershell
.venv-libero\Scripts\python -m apps.libero.eval_libero --subset compose rest --trials 5 --precision float32 --context off --out runs\win_plain
.venv-libero\Scripts\python -m apps.libero.eval_libero --subset compose rest --trials 5 --precision float32 --context memory --out runs\win_memory
```

- **Always run the plain version on the same PC too.** A different GPU rounds differently, so results
  from the Mac and the PC must not be compared or mixed.
- Keep `--precision float32`: the reported results use it. It needs roughly 5 GB of GPU memory.
- Stop Windows from sleeping: `powercfg /change standby-timeout-ac 0`.
- To collect practice attempts, train the core and test it, follow `docs/pc_practice_batch.md`.
