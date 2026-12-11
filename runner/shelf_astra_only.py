"""Run the original shelf experiment with Astra choosing both actions."""

import argparse
import json
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

from runner.fadap_common import (
    ASTRA_MODEL as MODEL, RATES, REPEAT, ROOT, STRIDES, TASK, create_client, export_video,
    load_primitives, save, worker_path,
)

OUTPUT_CAP = 1024


class RecordedSelector:
    def __init__(self, client, stream, rates):
        self.client, self.stream = client, stream
        self.rates = rates
        self.records = []

    @property
    def calls(self):
        return self.client.calls

    @property
    def model(self):
        return self.client.model

    @property
    def last_input(self):
        return self.client.last_input

    def begin_attempt(self, number):
        self.attempt = number
        self.first_call = self.calls

    def choose_plan(self, state, question, options):
        offset = self.calls - self.first_call
        before = len(self.client.api_calls)
        try:
            return self.client.choose_plan(state, question, options)
        finally:
            for call in self.client.api_calls[before:]:
                counts = (call["input_tokens"], call["output_tokens"])
                cost = (sum(n * rate for n, rate in zip(counts, self.rates)) / 1_000_000
                        if None not in counts else None)
                record = {
                    **call, "provider": "astra", "attempt": self.attempt,
                    "decision": offset // 2 + 1, "environment_step_before": offset // 2 * REPEAT,
                    "stage": ("subgoal", "primitive")[offset % 2], "estimated_usd": cost,
                }
                print(json.dumps(record), file=self.stream, flush=True)
                self.records.append(record)


def run_seed(primitives, args, output, seed, key, worker, ffmpeg):
    from embodied_jev.evaluation_meter import token_summary

    folder = output / f"seed-{seed}"
    folder.mkdir()
    control = SimpleNamespace(task=TASK, seed=seed, worker_python=worker, action_repeat=REPEAT,
                              max_steps=args.max_decisions, subgoals="on",
                              option_conditions="off", axis_errors="off")
    sizes = primitives.StepSizes(*STRIDES)
    save(folder / "settings.json", {
        **vars(control), "worker_python": str(worker), "selector": "astra", "selector_model": MODEL,
        "selector_reasoning_effort": "high", "max_completion_tokens": OUTPUT_CAP, "shelf_menu": "original",
        "step_sizes_mm": sizes.as_dict(), "max_attempts": args.max_attempts,
    })
    attempts = []
    started = time.monotonic()
    client = create_client("astra", key, reasoning_effort="high", max_completion_tokens=OUTPUT_CAP)
    with (folder / "requests.jsonl").open("x", encoding="utf-8", buffering=1) as stream:
        policy = RecordedSelector(client, stream, RATES["astra"])
        try:
            for number in range(1, args.max_attempts + 1):
                policy.begin_attempt(number)
                raw = folder / "raw" / f"attempt_{number:02d}"
                episode, rows = primitives.run_attempt(control, sizes, raw, policy)
                usage = token_summary(policy.records, len(policy.records))
                if usage["complete"]:
                    usage["estimated_usd"] = sum(call["estimated_usd"] for call in policy.records)
                else:
                    usage["estimated_usd"] = None
                usage["total_latency_ms"] = sum(call["latency_ms"] for call in policy.records)
                attempt = {"attempt": number, **episode,
                           "decisions": sum(bool(r.get("decisions")) for r in rows)}
                attempts.append(attempt)
                summary = {"seed": seed, "success": episode["success"], "attempts": attempts,
                           "usage": usage, "wall_seconds": round(time.monotonic() - started, 2)}
                save(folder / "summary.json", summary)
                print(f"Seed {seed} attempt {number}: {episode['status']}, "
                      f"{episode['steps']} steps, {usage['http_requests']} cumulative API requests, "
                      f"estimated USD {usage['estimated_usd']}", flush=True)
                if episode["success"] or episode["status"].startswith("runtime_error"):
                    break
        finally:
            client.close()

    for attempt in attempts:
        if not attempt["steps"]:
            continue
        number = attempt["attempt"]
        raw = folder / "raw" / f"attempt_{number:02d}"
        video_dir = folder / f"attempt_{number:02d}"
        try:
            attempt["video"] = export_video(worker, ffmpeg, raw, video_dir)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            attempt["video_error"] = str(exc)
    save(folder / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--max-attempts", type=int, choices=range(1, 5), default=1,
                        metavar="1–4")
    parser.add_argument("--max-decisions", type=int, choices=range(1, 81), default=80,
                        metavar="1–80")
    parser.add_argument("--stop-after-success", action="store_true",
                        help="Stop the batch after the first successful seed")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--live", action="store_true", help="Authorize paid Astra requests")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        parser.error("Use distinct nonnegative seeds")
    output = (args.output or ROOT / "runs" / f"shelf-astra-only-{datetime.now():%Y%m%d-%H%M%S}").resolve()
    max_calls = len(args.seeds) * args.max_attempts * args.max_decisions * 2
    print(f"{TASK} | {MODEL} high | seeds {args.seeds} | at most {max_calls:,} Astra requests")
    if args.stop_after_success:
        print("Stop after the first success.")
    print(f"Output {output}", flush=True)
    if not args.live:
        print("Dry run. Add --live to execute.")
        return 0
    key = os.getenv("ASTRA_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not key:
        parser.error("Source env.sh with ASTRA_API_KEY or OPENAI_API_KEY configured")
    worker = worker_path()
    if not worker.is_file():
        parser.error(f"Meta-World worker is missing at {worker}. Run bash setup.sh")
    from imageio_ffmpeg import get_ffmpeg_exe

    os.environ.setdefault("MUJOCO_GL", "egl")
    primitives = load_primitives()
    ffmpeg = get_ffmpeg_exe()
    output.mkdir(parents=True, exist_ok=False)
    results = []
    failed_runtime = False
    for seed in args.seeds:
        result = run_seed(primitives, args, output, seed, key, worker, ffmpeg)
        results.append(result)
        amounts = [r["usage"]["estimated_usd"] for r in results]
        failed_runtime = result["attempts"][-1]["status"].startswith("runtime_error")
        finished_on_success = args.stop_after_success and result["success"]
        save(output / "summary.json", {
            "task": TASK, "model": MODEL, "planned_seeds": args.seeds,
            "stop_after_success": args.stop_after_success,
            "successful_seeds": sum(r["success"] for r in results),
            "estimated_usd": sum(amounts) if None not in amounts else None,
            "runs": results,
        })
        if failed_runtime or finished_on_success:
            break
    print(output / "summary.json")
    return int(failed_runtime)


if __name__ == "__main__":
    raise SystemExit(main())
