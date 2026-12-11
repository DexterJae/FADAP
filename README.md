# FADAP: closed-loop manipulation with a step selector and a reviser agent

Two models share the work. A fast **selector** (Jev by default) picks one motion primitive at every step.
A **reviser agent** is called only after a failed attempt: it reads the failure record and sets new step
sizes for the next attempt. The reviser is not tied to one model. Any model behind an OpenAI-compatible
chat API can be used (see [Models](#models)); the reported experiments used `gpt-6.1-sol`.

Everything needed to run the experiments is in this repository: the pipeline code, the simulator it
builds on, the pinned package versions and a setup script.

| Folder | Content |
| --- | --- |
| `adaptive-steps/` | The closed loop on the MuJoCo Panda tasks (the selector picks one of 21 primitives per step, the reviser agent sets new step sizes after a failed attempt), its tests and the result viewer. Details: `adaptive-steps/README.md` |
| `tools/` | Experiment scripts: hierarchical closed loop, Meta-World closed loops, input ablation, converters for the viewer, task manifests |
| `embodied-jev/` | The simulator and Jev client the pipeline builds on (unmodified copy, see `embodied-jev/VENDORED.md`) |
| `requirements/` | Exact package versions of the two environments the experiments ran with |
| `report/` | Write-up and figure |

## Setup (once)

Needs Linux or macOS, Python 3.11 and about 1 GB of disk. No GPU is needed. On a Linux machine
without a display, MuJoCo renders through EGL (set automatically by `env.sh`).

```bash
git clone https://github.com/DexterJae/FADAP.git
cd FADAP
bash setup.sh          # builds .venv and .venv-metaworld here; takes a few minutes
```

If `python3.11` is not on the path: `PYTHON=/path/to/python3.11 bash setup.sh`.

Then put the two API keys into `.secrets/keys.sh` (created by `setup.sh`, ignored by git):

```bash
export TYPESAFE_API_KEY=...   # Jev
export ASTRA_API_KEY=...      # key of the reviser agent's API (any OpenAI-compatible service)
```

Check the install. This makes no API call:

```bash
bash check.sh
```

The setup was tested on Linux x86_64 with Python 3.11.16. It has not been tested on macOS.

## Run experiments

In every new shell:

```bash
source env.sh          # activates .venv, loads the keys, moves into the repository folder
```

Each command below calls the paid APIs. `--output` must be a folder that does not exist yet.

```bash
# 21 primitives on the MuJoCo Panda scene; the reviser agent sets the three step sizes
python -m adaptive_steps.run --task transfer --seed 7 --cameras both --max-attempts 4 --max-steps 80 --output runs/transfer-s7

# Hierarchical controller of embodied-jev; a chat model revises the step limits
python tools/hier_closed_loop.py --task transfer --seed 7 --output runs/loop-transfer-s7

# Meta-World, hierarchical subgoals; a chat model revises the largest move per decision
python tools/metaworld_closed_loop.py --task shelf-place-v3 --seed 7 --output runs/loop-shelf-s7 --video

# Meta-World, 21 primitives (the main experiment, see the next section)
python tools/metaworld_primitives.py --task shelf-place-v3 --seed 0 --output runs/prim-shelf-s0 --video

# Input ablation on the hierarchical trial (what Jev is allowed to read)
python tools/run_hier_ablation.py --inputs sensors --provider jev --control-mode hierarchical \
    --observation privileged --cameras none --task transfer --seed 7 --max-cycles 100 --timeout 600 \
    --output runs_repo/ablation-sensors-s7
```

Every script explains its options at the top of the file and with `--help`.

## The main experiment: 21 primitives, restricted inputs, revision after failure

`tools/metaworld_primitives.py` on Meta-World `shelf-place-v3`:

- At every step **Jev** picks one of 21 primitives: move the hand along ±X, ±Y or ±Z by the coarse,
  medium or fine step (18 moves), open the fingers, close the fingers, or hold.
- When an attempt fails, the failure record goes to the **reviser agent** (default `gpt-6.1-sol`, reasoning
  effort `high`; set `REVISER_MODEL` for another model). It returns three new step sizes in millimetres (start: 40 / 10 / 2) and the task is tried
  again, up to `--max-attempts` times. The reviser cannot change the 21 options, Jev or the budgets.
- `--reviser none` is the baseline: Jev alone, failed attempts repeated with the same step sizes.

What Jev reads can be restricted:

| Flag | Effect |
| --- | --- |
| `--option-conditions off` | each primitive is described by its motion only, without the "Use when ..." sentence |
| `--axis-errors off` | no `x/y/z_error_mm` in the state; Jev gets the hand position and the target position only (needs `--option-conditions off`) |
| `--subgoals off` | no subgoal call; a single Jev call per step picks the primitive from the task state |

The comparison as it was run, 30 seeds per condition (8 processes in parallel):

```bash
mkdir -p runs_batch/prim/noerr-jev runs_batch/prim/noerr-sol
for s in $(seq 0 29); do echo "none noerr-jev $s"; echo "chat noerr-sol $s"; done | xargs -P 8 -L 1 sh -c \
  'python tools/metaworld_primitives.py --task shelf-place-v3 --seed $2 --reviser $0 \
     --option-conditions off --axis-errors off --max-attempts 4 \
     --output runs_batch/prim/$1/s$2 > runs_batch/prim/$1/log-s$2.txt 2>&1'
```

Leave out `--axis-errors off` for the "no condition sentences" variant, and both flags for the full-input variant.
Each run folder holds `summary.json` (success, attempts, the step sizes of every attempt and the reviser's diagnosis).

Browse the results (step tables, images, videos):

```bash
python -m adaptive_steps.viewer --runs runs --port 8765     # then open http://localhost:8765
```

## Models

The reviser agent and the optional chat selector are chosen with environment variables, so another model or
another provider needs no code change: set the model name, and `ASTRA_API_BASE` if the service is not OpenAI.
The `ASTRA_` prefix in some variable names is only a name; it does not restrict which model is called.

| Variable | Used by | Default |
| --- | --- | --- |
| `TYPESAFE_MODEL` | Jev | `jev-latest` |
| `ASTRA_MODEL`, `ASTRA_REASONING_EFFORT` | reviser agent in `adaptive_steps.run` | `gpt-6-astra`, effort not sent |
| `SELECTOR_MODEL`, `SELECTOR_REASONING_EFFORT` | `adaptive_steps.run --selector chat` | `gpt-6.1-sol`, effort not sent |
| `REVISER_MODEL`, `REVISER_REASONING_EFFORT` | reviser agent in the `tools/` closed loops | `gpt-6.1-sol`, `high` |
| `ASTRA_API_KEY`, `ASTRA_API_BASE` | key and base URL for all reviser and chat-selector calls | none (required), `https://api.openai.com/v1` |

## Not in the repository

The logs, images and videos of the original runs (`runs/`, `runs_batch/`, `runs_repo/`, about
1.1 GB) are not included. New runs write to these folders, and git ignores them.
