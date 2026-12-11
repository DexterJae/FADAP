# Reproduce FADAP

See the [project overview](README.md) for the method and results.

## Install and run

From the repository root:

```sh
bash setup.sh
# Configure the provider keys using .secrets/keys.sh, then:
source env.sh
bash check.sh
```

The Meta-World worker uses Meta-World 3.1.1 and MuJoCo 3.3.0. `TYPESAFE_API_KEY` is used for Jev. `ASTRA_API_KEY` or `OPENAI_API_KEY` is used for the OpenAI models. The default worker is `.venv-metaworld/bin/python`. Set `METAWORLD_WORKER_PYTHON` to reuse a compatible interpreter. Use a new directory with `--output`.

The commands below print their call budgets by default. Append `--live` to run them with paid APIs.

```sh
# Shelf Place, the four Jev conditions on seeds 0, 1, and 2
python -m runner.fadap --task shelf-place-v3

# Pick-and-Place, Jev only and Jev + Sol on seeds 0, 1, and 2
python -m runner.fadap --task pick-place-v3

# Astra-only, one attempt per seed with an early stop after the first successful seed
python -m runner.shelf_astra_only --seeds 2 1 0 --max-attempts 1 --stop-after-success

# Jev-only coarse-distance pilot and the separate Luna Decisions selector pilot
python -m runner.shelf_choice_compare --model jev --seeds 0 1 2 --compare-coarse-mm 25
python -m runner.shelf_choice_compare --model both --seeds 2
```

The Shelf Place and Pick-and-Place main runners use up to four attempts at 80 decisions per attempt and five environment steps per decision. The first attempt uses `40/10/2` mm. Jev receives a subgoal request and a primitive request on every complete decision. The reviser runs between failed attempts with retries left. This allows up to 640 Jev calls and three revision decisions per seed. Jev-only repeats the same distances. The Luna revision arm uses the archived neutral subgoal question and extra shelf geometry fields. Astra-only observed only seed 2 because that was the first successful seed. The selector pilot repeats the one-attempt comparison twice on seed 2.

## Archived evidence and reproducible results

Extract `fadap-archived-runs.tar.gz` from the repository root with `tar -xzf /path/to/fadap-archived-runs.tar.gz`. The archive uses the repository's `runs/` layout and contains raw traces, summaries, request journals where available, and the original per-attempt videos. Some archived metadata uses absolute paths from the original machine. Look up the corresponding file relative to the archived run directory below.

| Result | Run directory under `runs/` |
| --- | --- |
| Shelf Place Jev-only and Jev + Sol | `friend-shelf-main-20261208-021732/` |
| Shelf Place Jev + Astra | `friend-shelf-five-astra-20261208-181127/` |
| Shelf Place Jev + Luna | `friend-shelf-five-luna-20261208-174653/` |
| Shelf Place Astra-only | `shelf-astra-only-20261208-191913/` |
| Pick-and-Place | `friend-pick-place-main-20261208-144207/` |
| Coarse-step pilot and archived API timing CSV | `shelf-choice-compare-20261210-005856-061392/` |
| Selector replacement repeats | `shelf-choice-compare-20261210-003825-667701/` and `shelf-choice-compare-20261210-004512-984002/` |
| Luna Decisions + Sol follow-up | `shelf-luna-sol-s2/` |

Each recorded episode has a `summary.json`, a decision trace under `raw/attempt_XX/`, and a corresponding video at `attempt_XX/video.mp4` when recording was enabled.

## Follow-up experiment

The Luna Decisions + Sol experiment has its own output directory and is separate from the report comparisons.

```sh
python -m runner.shelf_choice_compare --model luna --reviser sol --seeds 2 --max-attempts 2
```

Append `--live` to run. Luna makes both action selections and Sol may revise the three distances before the second attempt. This setting plans up to 320 Luna requests and one Sol request.
