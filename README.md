# FADAP

**Failure-Driven Adaptation of Discrete Action Primitives for Robot Manipulation**

Jev selects a subgoal and a discrete motion primitive at each control cycle. After a failed attempt, a reviser can adjust the coarse, medium, and fine movement distances before Jev retries from the same initial state.

[Reproduction guide](REPRODUCE.md)

## Shelf Place in Meta-World

| Controller | Successful seeds |
| --- | ---: |
| Jev only | 1/3 |
| Jev + Astra | 3/3 |
| Jev + Sol | 3/3 |
| Jev + Luna | 1/3 |

The Jev conditions used seeds 0–2. Jev + Luna also used a different subgoal prompt and additional shelf geometry. The Astra-only pilot succeeded on its single attempt on seed 2.

## Quick start

Run from the repository root with Python 3.11 available.

```sh
bash setup.sh
bash check.sh
source env.sh
python -m runner.fadap --task shelf-place-v3
```

The check and the last command make zero model API calls. See the [reproduction guide](REPRODUCE.md) for experiment settings and archive paths and the [original toolbox guide](TOOLS.md) for the additional controllers.
