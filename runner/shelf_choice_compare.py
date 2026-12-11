"""Run Shelf Place with Jev or Luna Decisions, optionally with Sol revising step sizes."""

import argparse
from contextlib import ExitStack
import json
import math
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

from openai import APIStatusError, OpenAI, OpenAIError

from runner.fadap_common import (
    JEV_MODEL, REPEAT, ROOT, SOL_EFFORT, SOL_MODEL, STRIDES, TASK, USD_PER_MILLION,
    create_client, export_video, load_primitives, save, worker_path,
)


MODELS = {"jev": JEV_MODEL, "luna": "gpt-6-luna"}
ENDPOINTS = {"jev": "/v1/systemone", "luna": "/v1/decisions"}
INPUT_USD_PER_MILLION = {"jev": .042, "luna": .10}
SOL_COMPLETION_TOKEN_LIMIT = 2048


class LunaChoices:
    """Expose OpenAI's typed choice response through the same policy interface as Jev."""

    def __init__(self, client):
        self.client = client
        self.model = MODELS["luna"]
        self.calls = 0
        self.api_calls = []
        self.last_input = None

    def choose_plan(self, state, question, options):
        from embodied_jev.policies import validate_answer

        self.last_input = {"state": state, "decision": {
            "type": "choice", "instructions": question, "criteria": options,
        }}
        started = time.perf_counter()
        record = {"index": self.calls, "http_status": None, "model": None,
                  "input_tokens": None, "output_tokens": None}
        self.calls += 1
        try:
            response = self.client.decisions.with_raw_response.create(
                model=MODELS["luna"],
                input=[{"role": "user", "content": [{"type": "input_json", "data": state}]}],
                questions=[{"type": "choice", "name": "action", "instructions": question,
                            "choices": [{"value": name, "description": description}
                                        for name, description in options.items()]}],
            )
            record["http_status"] = response.status_code
            decision = response.parse()
            self.model = record["model"] = decision.model
            if decision.usage is not None:
                record.update(input_tokens=decision.usage.input_tokens, output_tokens=decision.usage.output_tokens)
                details = decision.usage.input_tokens_details
                if details is not None:
                    record.update(cached_input_tokens=details.cached_tokens,
                                  cache_write_input_tokens=details.cache_write_tokens)

            answer, = decision.answers
            if answer.type == "refusal":
                raise RuntimeError("Luna Decisions declined the choice request")
            if answer.type != "choice" or answer.name != "action":
                raise ValueError("Unexpected Luna Decisions answer")
            probabilities = {option.value: option.probability for option in answer.probabilities}
            if len(probabilities) != len(answer.probabilities):
                raise ValueError("Duplicate options in Luna Decisions answer")
            choice, probabilities = validate_answer(
                {"choice": answer.choice, "probabilities": probabilities}, options, require_highest=False,
            )
            if not math.isfinite(answer.confidence) or not 0 <= answer.confidence <= 1:
                raise ValueError("Invalid Luna confidence")
            result = {"choice": choice, "probabilities": probabilities, "selected_probability": probabilities[choice],
                      "provider_confidence": answer.confidence, "provider": "luna", "model": self.model,
                      "model_call": True, "latency_ms": (time.perf_counter() - started) * 1000}
            if probabilities[choice] + 1e-7 < max(probabilities.values()):
                result["probability_warning"] = "choice_below_reported_max"
            return result
        except Exception as exc:
            record["error_type"] = type(exc).__name__
            if isinstance(exc, APIStatusError):
                record["http_status"] = exc.status_code
            raise
        finally:
            record["latency_ms"] = round((time.perf_counter() - started) * 1000, 3)
            self.api_calls.append(record)

    def close(self):
        self.client.close()


def make_selector(provider, key):
    if provider == "jev":
        return create_client("jev", key)
    return LunaChoices(OpenAI(api_key=key, base_url="https://api.openai.com/v1", max_retries=0, timeout=30))


def motion_diagnostics(rows):
    if not rows:
        return None
    start = rows[0]["observation"]
    end = rows[-1]["after"]
    start_z = start["object_slots"][0]["position"][2]
    peak_z = max(start_z, *(row["after"]["object_slots"][0]["position"][2] for row in rows))
    lift_chunks = []
    insert_decisions = 0
    for index, row in enumerate(rows):
        if not row["decisions"]:
            continue
        subgoal = row["subgoal"]["choice"]
        insert_decisions += subgoal == "insert"
        if subgoal != "lift" or row["action"][2] <= 0 or not row["observation"]["manipulation"]["bilateral_contact"]:
            continue
        chunk = rows[index:index + REPEAT]
        lift_chunks.append({"decision": row["decision_index"] + 1, "actual_steps": len(chunk),
                            "primitive": row["decisions"]["primitive"]["choice"],
                            "contact_lost": any(not x["after"]["manipulation"]["bilateral_contact"] for x in chunk)})
    return {"final_goal_distance_cm": round(100 * math.dist(end["object_slots"][0]["position"], end["goal"]), 3),
            "peak_block_rise_mm": round(1000 * (peak_z - start_z), 3),
            "bilateral_contact_steps": sum(row["after"]["manipulation"]["bilateral_contact"] for row in rows),
            "insert_decisions": insert_decisions, "upward_lift_chunks_started_in_contact": lift_chunks,
            "upward_lift_chunks_with_contact_loss": sum(chunk["contact_lost"] for chunk in lift_chunks)}


def revise_with_sol(primitives, client, failure, limits, attempt):
    prompt = primitives.REVISION_PROMPT.format(
        layer="Before each step it also picks a task subgoal, which fixes the target the step should approach. ",
        low=limits["min"], high=f"{limits['max']:g}",
    )
    record = {"provider": "sol", "model": SOL_MODEL, "stage": "step_size_revision", "after_attempt": attempt,
              "http_status": None, "input_tokens": None, "output_tokens": None, "estimated_usd_uncached": None}
    started = time.perf_counter()
    sizes = None
    try:
        response = client.chat.completions.with_raw_response.create(
            model=SOL_MODEL, reasoning_effort=SOL_EFFORT, max_completion_tokens=SOL_COMPLETION_TOKEN_LIMIT,
            response_format={"type": "json_object"},
            messages=[{"role": "system", "content": prompt},
                      {"role": "user", "content": json.dumps(failure, ensure_ascii=False)}],
        )
        record["http_status"] = response.status_code
        record["latency_ms"] = round((time.perf_counter() - started) * 1000, 3)
        reply = response.parse()
        record["model"] = reply.model
        if reply.usage is not None:
            input_tokens = reply.usage.prompt_tokens
            output_tokens = reply.usage.completion_tokens
            cost = (input_tokens * USD_PER_MILLION["sol_input"] +
                    output_tokens * USD_PER_MILLION["sol_output"]) / 1_000_000
            record.update(input_tokens=input_tokens, output_tokens=output_tokens,
                          estimated_usd_uncached=cost)
        answer = json.loads(reply.choices[0].message.content)
        proposed = primitives.StepSizes.from_mapping(answer["step_sizes_mm"])
        if proposed.coarse_mm > limits["max"]:
            raise ValueError("Coarse step exceeds the controller limit")
        diagnosis = answer.get("diagnosis")
        record.update(step_sizes_mm=proposed.as_dict(),
                      diagnosis=" ".join(diagnosis.split())[:400] if isinstance(diagnosis, str) else "")
        sizes = proposed
    except (OpenAIError, IndexError, KeyError, TypeError, ValueError) as exc:
        if isinstance(exc, APIStatusError):
            record["http_status"] = exc.status_code
        record["error_type"] = type(exc).__name__
    record.setdefault("latency_ms", round((time.perf_counter() - started) * 1000, 3))
    return sizes, record


def run_seed(primitives, args, condition, provider, strides, seed, folder, selector, worker, ffmpeg, sol_client=None):
    from embodied_jev.evaluation_meter import token_summary

    control = SimpleNamespace(task=TASK, seed=seed, worker_python=worker, action_repeat=REPEAT,
                              max_steps=args.max_decisions, subgoals="on", option_conditions="off", axis_errors="off")
    sizes = primitives.StepSizes(*strides)
    rate = INPUT_USD_PER_MILLION[provider]
    folder.mkdir(parents=True, exist_ok=False)
    settings = {**vars(control), "worker_python": str(worker), "condition": condition,
                "provider": provider, "model": MODELS[provider],
                "endpoint": ENDPOINTS[provider], "shelf_menu": "original", "step_sizes_mm": sizes.as_dict(),
                "max_attempts": args.max_attempts, "input_usd_per_million_uncached": rate}
    if sol_client is not None:
        settings.update(reviser_model=SOL_MODEL, reviser_reasoning_effort=SOL_EFFORT,
                        reviser_max_completion_tokens=SOL_COMPLETION_TOKEN_LIMIT)
    save(folder / "settings.json", settings)
    attempts = []
    revisions, previous_failures = [], []
    limits = {"min": primitives.MIN_STEP_MM, "max": primitives.METRES_PER_UNIT * REPEAT * 1000}
    started = time.monotonic()
    with (folder / "requests.jsonl").open("x", encoding="utf-8", buffering=1) as stream:
        original_choose = selector.choose_plan
        offset = 0

        def record_choice(state, question, options):
            before = len(selector.api_calls)
            try:
                return original_choose(state, question, options)
            finally:
                decision, stage = divmod(before - offset, 2)
                for call in selector.api_calls[before:]:
                    tokens = call.get("input_tokens")
                    entry = {**call, "attempt": number, "decision": decision + 1, "provider": provider,
                             "stage": ("subgoal", "primitive")[stage],
                             "environment_step_before": decision * REPEAT,
                             "estimated_usd_uncached": None if tokens is None else tokens * rate / 1_000_000}
                    print(json.dumps(entry), file=stream, flush=True)

        selector.choose_plan = record_choice
        try:
            for number in range(1, args.max_attempts + 1):
                offset = len(selector.api_calls)
                raw = folder / "raw" / f"attempt_{number:02d}"
                episode, rows = primitives.run_attempt(control, sizes, raw, selector)
                attempts.append({"attempt": number, **episode, "decisions": sum(bool(row["decisions"]) for row in rows),
                                 "step_sizes_mm": sizes.as_dict(), "motion_diagnostics": motion_diagnostics(rows)})
                usage = token_summary(selector.api_calls, selector.calls)
                tokens = usage["input_reported_tokens"]
                usage["estimated_usd_uncached"] = tokens * rate / 1_000_000 if usage["input_complete"] else None
                estimate = usage["estimated_usd_uncached"]
                cost = f"\u0024{estimate:.6f} estimated at uncached rates" if estimate is not None else "cost unavailable"
                print(f"{condition} | seed {seed} | attempt {number} | {episode['status']} | "
                      f"{episode['steps']} steps | {usage['http_requests']} selector requests | {cost}", flush=True)
                runtime_error = episode["status"].startswith("runtime_error")
                report = {"seed": seed, "condition": condition, "provider": provider,
                          "step_sizes_mm": settings["step_sizes_mm"],
                          "success": None if runtime_error else episode["success"], "attempts": attempts,
                          "usage": usage, "wall_seconds": round(time.monotonic() - started, 3)}
                stop_reason = "runtime_error" if runtime_error else "success" if episode["success"] else "max_attempts"
                proposed = sizes
                if sol_client is not None and not (runtime_error or episode["success"]) and number < args.max_attempts:
                    failure = primitives.failure_record(control, episode, rows, sizes, limits, list(previous_failures))
                    previous_failures.append({"step_sizes_mm": sizes.as_dict(), "failure_reason": failure["failure_reason"]})
                    proposed, revision = revise_with_sol(primitives, sol_client, failure, limits, number)
                    print(json.dumps(revision), file=stream, flush=True)
                    revisions.append({**revision, "failure_record": failure})
                    if proposed is None:
                        report["success"], stop_reason = None, "reviser_error"
                    elif proposed == sizes:
                        stop_reason = "unchanged_step_sizes"
                    print(f"Sol | seed {seed} | after attempt {number} | {revision['latency_ms']:.0f} ms | "
                          f"{revision.get('step_sizes_mm') or revision.get('error_type')}", flush=True)
                if sol_client is not None:
                    reviser_usage = token_summary(revisions, len(revisions))
                    revision_cost = sum(r["estimated_usd_uncached"] for r in revisions) if reviser_usage["complete"] else None
                    selector_cost = usage["estimated_usd_uncached"]
                    report.update(revisions=revisions, reviser_usage={**reviser_usage, "estimated_usd_uncached": revision_cost},
                                  total_api_calls=usage["http_requests"] + reviser_usage["http_requests"],
                                  estimated_usd_uncached=None if None in (selector_cost, revision_cost) else selector_cost + revision_cost,
                                  stop_reason=stop_reason, wall_seconds=round(time.monotonic() - started, 3))
                save(folder / "summary.json", report)
                if runtime_error and selector.api_calls:
                    last = selector.api_calls[-1]
                    print(f"Last request status: {last.get('http_status')} {last.get('error_type', '')}", flush=True)
                if episode["success"] or runtime_error or stop_reason in {"reviser_error", "unchanged_step_sizes"}:
                    break
                sizes = proposed
        finally:
            selector.close()

    for attempt in attempts:
        if attempt["steps"]:
            name = f"attempt_{attempt['attempt']:02d}"
            try:
                attempt["video"] = export_video(worker, ffmpeg, folder / "raw" / name, folder / name)
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                attempt["video_error"] = type(exc).__name__
                print(f"Video export failed for {condition}/seed-{seed}/{name}: {type(exc).__name__}", flush=True)
    save(folder / "summary.json", report)
    if sol_client is not None:
        estimate = report["estimated_usd_uncached"]
        cost = f"\u0024{estimate:.6f} estimated at uncached rates" if estimate is not None else "cost unavailable"
        sol_calls = report["reviser_usage"]["http_requests"]
        print(f"{condition} | seed {seed} | {report['stop_reason']} | {report['total_api_calls']} total requests "
              f"({sol_calls} Sol) | {report['wall_seconds']:.2f} s | {cost}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("jev", "luna", "both"), default="both")
    parser.add_argument("--seeds", type=int, nargs="+", default=[2])
    parser.add_argument("--max-attempts", type=int, choices=range(1, 5), default=1, metavar="1–4")
    parser.add_argument("--max-decisions", type=int, choices=range(1, 81), default=80, metavar="1–80")
    parser.add_argument("--reviser", choices=("none", "sol"), default="none",
                        help="Use GPT-6.1 Sol (high) to revise the three distances between failed attempts")
    parser.add_argument("--compare-coarse-mm", type=float, metavar="MM",
                        help="With --model jev, compare an alternative coarse distance against 40/10/2 mm")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--live", action="store_true", help="Authorize paid model requests")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        parser.error("Use distinct nonnegative seeds")
    providers = tuple(MODELS) if args.model == "both" else (args.model,)
    conditions = {provider: (provider, STRIDES) for provider in providers}
    if args.compare_coarse_mm is not None:
        if args.model != "jev":
            parser.error("--compare-coarse-mm requires --model jev")
        coarse, medium, fine = STRIDES
        alternate = args.compare_coarse_mm
        if not medium < alternate <= 50 or alternate == coarse:
            parser.error(f"The alternate coarse distance must be greater than {medium} mm, at most 50 mm, and differ from {coarse} mm")
        conditions[f"jev-coarse-{alternate:g}mm"] = ("jev", (alternate, medium, fine))
    output = (args.output or ROOT / "runs" / f"shelf-choice-compare-{datetime.now():%Y%m%d-%H%M%S-%f}").resolve()
    call_cap = len(args.seeds) * args.max_attempts * args.max_decisions * 2
    revision_cap = len(args.seeds) * (args.max_attempts - 1) if args.reviser == "sol" else 0
    print(f"{TASK} | seeds {args.seeds} | per condition: up to {call_cap:,} selector requests + "
          f"{revision_cap:,} Sol requests | {(call_cap + revision_cap) * len(conditions):,} total", flush=True)
    for condition, (provider, strides) in conditions.items():
        distances = "/".join(f"{size:g}" for size in strides)
        print(f"{condition}: {MODELS[provider]} via {ENDPOINTS[provider]} | {distances} mm")
    print(f"Output {output}", flush=True)
    if not args.live:
        print("Dry run. Add --live to execute.")
        return 0

    keys = {"jev": os.getenv("TYPESAFE_API_KEY"), "luna": os.getenv("OPENAI_API_KEY") or os.getenv("ASTRA_API_KEY")}
    for provider in providers:
        if not keys[provider]:
            parser.error(f"Configure {'TYPESAFE_API_KEY' if provider == 'jev' else 'OPENAI_API_KEY'} and source env.sh")
    if args.reviser == "sol" and not keys["luna"]:
        parser.error("Configure OPENAI_API_KEY or ASTRA_API_KEY and source env.sh for Sol")
    worker = worker_path()
    if not worker.is_file():
        parser.error(f"Meta-World worker is missing at {worker}. Run bash setup.sh")
    if output.exists():
        parser.error(f"Choose a new output directory: {output}")
    from imageio_ffmpeg import get_ffmpeg_exe

    os.environ.setdefault("MUJOCO_GL", "egl")
    primitives = load_primitives()
    ffmpeg = get_ffmpeg_exe()
    output.mkdir(parents=True, exist_ok=False)
    path = output / "comparison.json"
    results, blocked = [], set()
    with ExitStack() as stack:
        sol_client = stack.enter_context(OpenAI(api_key=keys["luna"], base_url="https://api.openai.com/v1",
                                               max_retries=0, timeout=120)) if args.reviser == "sol" else None
        for seed in args.seeds:
            for condition, (provider, strides) in conditions.items():
                if provider in blocked:
                    continue
                folder = output / condition / f"seed-{seed}"
                selector = make_selector(provider, keys[provider])
                result = run_seed(primitives, args, condition, provider, strides, seed, folder, selector, worker, ffmpeg,
                                  sol_client=sol_client)
                results.append(result)
                if result["success"] is None:
                    blocked.add(provider)
                save(path, {"task": TASK, "models": {p: MODELS[p] for p in providers}, "planned_seeds": args.seeds,
                            "reviser_model": SOL_MODEL if sol_client is not None else None,
                            "conditions": {name: {"provider": p, "step_sizes_mm": dict(zip(("coarse", "medium", "fine"), sizes))}
                                           for name, (p, sizes) in conditions.items()},
                            "scored_seeds": {name: sum(r["condition"] == name and r["success"] is not None for r in results)
                                             for name in conditions},
                            "successful_seeds": {name: sum(r["condition"] == name and r["success"] is True for r in results)
                                                 for name in conditions}, "runs": results})
    print(path)
    return int(bool(blocked))


if __name__ == "__main__":
    raise SystemExit(main())
