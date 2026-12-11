"""Run the Jev-based FADAP comparison on Shelf Place or Pick-and-Place."""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys

from runner.fadap_common import ASTRA_MODEL, JEV_MODEL, REPEAT, ROOT, SOL_EFFORT, SOL_MODEL, TOOLS, save, worker_path

REVISERS = {"jev": None, "jev-astra": ASTRA_MODEL, "jev-sol": SOL_MODEL, "jev-luna": "gpt-6-luna"}
TASKS = {"shelf-place-v3": tuple(REVISERS), "pick-place-v3": ("jev", "jev-sol")}


def command(args, condition, seed, worker, output):
    return [sys.executable, str(TOOLS / "metaworld_primitives.py"),
            "--task", args.task, "--seed", str(seed), "--worker-python", str(worker), "--output", str(output),
            "--subgoals", "on", "--option-conditions", "off", "--axis-errors", "off",
            "--max-attempts", str(args.max_attempts), "--max-steps", str(args.max_decisions),
            "--action-repeat", str(REPEAT), "--reviser", "chat" if REVISERS[condition] else "none",
            "--shelf-observation", "geometry" if condition == "jev-luna" else "original",
            *([] if args.no_video else ["--video"])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, default="shelf-place-v3")
    parser.add_argument("--conditions", nargs="+", choices=REVISERS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--max-attempts", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--max-decisions", type=int, choices=range(1, 81), default=80, metavar="1–80")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--live", action="store_true", help="Authorize paid requests")
    args = parser.parse_args()

    conditions = args.conditions or TASKS[args.task]
    if len(set(conditions)) != len(conditions) or set(conditions) - set(TASKS[args.task]):
        parser.error(f"Choose distinct conditions from {', '.join(TASKS[args.task])} for {args.task}")
    if min(args.seeds) < 0 or len(args.seeds) != len(set(args.seeds)):
        parser.error("Use distinct nonnegative seeds")

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output = (args.output or ROOT / "runs" / f"fadap-{args.task}-{stamp}").absolute()
    worker = worker_path()
    for condition in conditions:
        reviser = REVISERS[condition]
        cap = args.max_attempts * args.max_decisions * 2
        print(f"{condition} | seeds {args.seeds} | per seed up to {cap} Jev calls and "
              f"{args.max_attempts - 1 if reviser else 0} revisions ({reviser or 'none'})")
    print(f"Output {output}", flush=True)
    if not args.live:
        print("Dry run. Add --live to execute.")
        return 0

    if not worker.is_file():
        parser.error(f"Meta-World worker is missing at {worker}. Run bash setup.sh")
    if not os.getenv("TYPESAFE_API_KEY"):
        parser.error("Configure TYPESAFE_API_KEY and source env.sh")
    paid_revision = any(REVISERS[c] for c in conditions)
    openai_key = os.getenv("ASTRA_API_KEY") or os.getenv("OPENAI_API_KEY")
    if paid_revision and not openai_key:
        parser.error("Configure ASTRA_API_KEY or OPENAI_API_KEY and source env.sh")
    if output.exists():
        parser.error(f"Choose a new output directory: {output}")

    output.mkdir(parents=True)
    runs = []
    for seed in args.seeds:
        for condition in conditions:
            folder = output / condition / f"seed-{seed}"
            folder.parent.mkdir(exist_ok=True)
            log = folder.with_suffix(".log")
            reviser = REVISERS[condition]
            env = {**os.environ, "TYPESAFE_MODEL": JEV_MODEL, "REVISER_REASONING_EFFORT": SOL_EFFORT}
            env.setdefault("MUJOCO_GL", "egl")
            if reviser:
                env.update(REVISER_MODEL=reviser, ASTRA_API_KEY=openai_key)
            print(f"{condition} | seed {seed} | {log}", flush=True)
            with log.open("w", encoding="utf-8") as stream:
                result = subprocess.run(command(args, condition, seed, worker, folder), env=env,
                                        stdout=stream, stderr=subprocess.STDOUT, check=False)
            summary_file = folder / "summary.json"
            usage_file = folder / "usage.json"
            summary = json.loads(summary_file.read_text()) if summary_file.is_file() else None
            usage = json.loads(usage_file.read_text()) if usage_file.is_file() else None
            runs.append({"seed": seed, "condition": condition, "directory": str(folder.relative_to(output)),
                         "success": summary["success"] if summary else None, "summary": summary, "usage": usage,
                         "exit_code": result.returncode})
            save(output / "comparison.json", {"task": args.task, "seeds": args.seeds, "conditions": list(conditions),
                "runs": runs})
    print(output / "comparison.json")
    return int(any(run["success"] is None for run in runs))


if __name__ == "__main__":
    raise SystemExit(main())
