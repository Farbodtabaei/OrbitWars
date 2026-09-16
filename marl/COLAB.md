# Running the MARL training on Google Colab

Everything below assumes the `marl/` directory is the project root. Cells are meant to be
pasted into a Colab notebook in order.

---

## Quick start — the whole thing in two cells

Cell 1, setup (run once per session):

```python
from google.colab import drive, userdata
import os, pathlib, subprocess
drive.mount('/content/drive')

RUN_DIR = '/content/drive/MyDrive/orbitwars'
pathlib.Path(RUN_DIR + '/checkpoints').mkdir(parents=True, exist_ok=True)

# Checkpoints -> Drive, so a disconnect costs at most CHECKPOINT_EVERY iterations.
os.environ['ORBITWARS_CHECKPOINT_DIR'] = RUN_DIR + '/checkpoints'
os.environ['WANDB_API_KEY'] = userdata.get('WANDB_API_KEY')   # or !wandb login

if not os.path.isdir('/content/OrbitWars'):
    subprocess.run(['git', 'clone', '--depth', '1',
                    '--branch', 'main',
                    f"https://{userdata.get('GH_TOKEN')}@github.com/Farbodtabaei/OrbitWars.git",
                    '/content/OrbitWars'], check=True)

%cd /content/OrbitWars/marl
!pip install -q -e .

import jax
print('backend:', jax.default_backend(), jax.devices())   # must say gpu
```

Cell 2, **the train command**:

```python
!python training/train.py
```

That is the whole thing — the env vars set in cell 1 are inherited by the `!` shell, so
checkpoints go to Drive and W&B is authenticated. Re-running cell 2 after a disconnect resumes
from the latest checkpoint automatically.

Everything below is the detail behind those two cells.

---

## 0. Pick a GPU runtime

`Runtime > Change runtime type > Hardware accelerator: GPU`. Prefer L4 or A100 if your tier
offers them; T4 works but see [memory](#5-memory-and-the-nums_envs-knob).

---

## 1. Mount Drive first

Do this **before** training starts, not after. Checkpoints must land on Drive or they die with
the runtime.

```python
from google.colab import drive
drive.mount('/content/drive')

import os, pathlib
RUN_DIR = '/content/drive/MyDrive/orbitwars'
pathlib.Path(RUN_DIR + '/checkpoints').mkdir(parents=True, exist_ok=True)
```

---

## 2. Get the code onto the runtime

The repo is private, so cloning needs a token. Create a fine-grained PAT with read access to
the repo, put it in Colab's secrets manager (key icon, name it `GH_TOKEN`), then:

```python
from google.colab import userdata
import subprocess
tok = userdata.get('GH_TOKEN')
subprocess.run(['git', 'clone', '--depth', '1',
                '--branch', 'main',
                f'https://{tok}@github.com/Farbodtabaei/OrbitWars.git',
                '/content/OrbitWars'], check=True)
```

Alternative with no token: copy the `marl` folder into Drive from your machine and
`!cp -r /content/drive/MyDrive/marl /content/marl`. You lose `git pull`, so prefer the clone.

---

## 3. Install

```python
%cd /content/OrbitWars/marl
!pip install -q -e .
```

`-e` (editable) is deliberate: the five top-level package names — `engine`, `features`,
`models`, `physics`, `training` — are generic enough to collide with something else in
site-packages if installed normally. Editable keeps the repo as the single source of truth, so
a `git pull` takes effect with no reinstall.

**Do not install the `cuda` extra on Colab.** Colab ships a `jax` build wired to its own CUDA
plugins; `jax[cuda12]` would replace it and you can end up on CPU without any error message.
`pyproject.toml` therefore declares only a version floor for jax. Verify before you spend GPU
hours:

```python
import jax
print(jax.devices())          # must show CudaDevice / gpu, NOT CpuDevice
print(jax.default_backend())  # 'gpu'
```

If that prints CPU, `!pip install -q -e ".[cuda]"` and restart the runtime.

---

## 4. Checkpoints

`training/train.py` already saves everything needed to resume — params, the Adam optimizer
state, and the iteration number — as a pickle, written to a `.tmp` file and then `os.replace`d
so an interrupted write cannot leave a corrupt file at the real path.

The only thing to change for Colab is **where** it writes. Set the env var before importing or
running the trainer:

```python
os.environ['ORBITWARS_CHECKPOINT_DIR'] = RUN_DIR + '/checkpoints'
```

Setting `train.CHECKPOINT_DIR = ...` from a notebook cell **does not work** — the two call
sites take the directory as a default argument and Python binds defaults at `def` time, so a
post-import reassignment is silently ignored and the run writes to the ephemeral local
`checkpoints/` instead. The env var is read at module import, which is why it exists.

### The train command

```python
%cd /content/OrbitWars/marl
!python training/train.py
```

`os.environ[...]` assignments from an earlier cell are inherited by the `!` subprocess, so this
is all that is needed. Three equivalent forms, if you prefer one of them:

```python
# a) set the directory inline, ignoring any earlier os.environ
!ORBITWARS_CHECKPOINT_DIR="$RUN_DIR/checkpoints" python training/train.py

# b) console script installed by pyproject.toml -- works from any directory
!orbitwars-train

# c) in-process, which is the only form where patching hyperparameters works
import training.train as T
T.NUM_ENVS = 32          # see section 5; read at use time, so this DOES take effect
T.train()
```

Use (a) or (b) normally. Reach for (c) only to override a constant without editing the file —
`NUM_ENVS` and the other hyperparameters are read inside `train()` via module-global lookup, so
assigning to them before the call works, unlike `CHECKPOINT_DIR`.

### What gets written

| | |
|---|---|
| filename | `checkpoint_000024.pkl`, `checkpoint_000049.pkl`, ... (zero-padded iteration) |
| size | **3.1 MB** each — 262k params plus two Adam moments |
| cadence | every `CHECKPOINT_EVERY = 25` iterations, and always on the final one |
| retention | `KEEP_LAST_N_CHECKPOINTS = 5`, oldest pruned → ~16 MB steady state |

### Resuming after a disconnect

`RESUME_FROM_CHECKPOINT = True` is already the default. Re-run the same command and it picks
the highest-numbered file in the checkpoint directory and continues from `iteration + 1`. So
recovering from a dropped Colab session is just: re-mount Drive, re-run cells 2–4.

Two things to know about resuming:

- **It restores the optimizer state and rejoins the same W&B run.** The run id is persisted as
  `wandb_run_id` in the checkpoint directory, so resuming continues one curve instead of
  starting a fresh run. Delete that file if you deliberately want a new run.
- **Lower `CHECKPOINT_EVERY` if iterations are slow.** 25 iterations is the wrong granularity
  if an iteration takes minutes — read the `time=...s` field the loop prints on iteration 1 and
  size it so you lose at most ~20 minutes to a disconnect.

### W&B when the connection drops

`train.py` passes `mode=` explicitly to `wandb.init`, which takes precedence over wandb's own
`WANDB_MODE` env var — so that constant is now read from the environment too. On a flaky
connection:

```python
os.environ['WANDB_MODE'] = 'offline'   # logs to disk; nothing is lost
# later, from anywhere with a network:
!wandb sync /content/OrbitWars/marl/wandb/offline-run-*
```

Put your key in Colab secrets as `WANDB_API_KEY` and it is picked up automatically; otherwise
`!wandb login`.

---

## 5. Memory and the `NUM_ENVS` knob

The rollout buffer is dominated by one tensor, `candidate_features`:

```
NUM_ENVS x ROLLOUT_STEPS x MAX_AGENTS x MAX_PLANETS x MAX_VISIBLE_TARGETS x NUM_FEATURES x 4B
    64   x      128       x     4      x     40     x         10          x      33      x 4
  = 1.73 GB
```

held live while PPO also holds its backward activations. If you OOM on a 15 GB T4, halve
`NUM_ENVS` in `training/train.py` (64 → 32) — it is linear in that buffer and the cheapest
lever. Do not raise `NUM_MINIBATCHES` above 128 expecting a memory win; it is already set to
128 specifically so the critic graph fits without XLA rematerialization, which had tripled
iteration time. The per-planet critic that replaced the counterfactual Q-head is ~10x
smaller, so 128 is now likely more than needed; measure before lowering it.

Hyperparameters are plain module constants, so edit them in the file (or `sed` them in a cell)
— unlike `CHECKPOINT_DIR` they are read at use time, so patching `train.NUM_ENVS` from a
notebook *does* work if you import and call `train.train()` rather than shelling out.

---

## 6. Sanity check before committing GPU hours

```python
!python tests/fixes_smoke_test.py    # 84 assertions, ~1 min on CPU
```

If that is green the action space, mask replay, and per-planet credit are intact. Running it on
Colab is also a cheap end-to-end check that the install resolved.

---

## 7. Evaluating a trained checkpoint

`run_jax_game.py` has a hardcoded Windows path at the top (`CHECKPOINT_PATH = r"F:\...")`.
Pass the Drive path explicitly instead:

```python
from training.train import load_checkpoint
params, _, it = load_checkpoint(RUN_DIR + '/checkpoints/checkpoint_000199.pkl')
print('loaded iteration', it)
```

Checkpoints are **not** portable across architecture changes — the attention, credit, and
feature phases each changed the parameter tree or the input width, so a checkpoint only loads
into the code revision that wrote it. Note the commit alongside the run.
