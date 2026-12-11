"""Shared FADAP model settings and repository-relative paths."""

import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
TASK = "shelf-place-v3"
STRIDES = (40, 10, 2)
REPEAT = 5
ASTRA_MODEL = "gpt-6-astra"
JEV_MODEL = "jev-1.13.0"
SOL_MODEL = "gpt-6.1-sol"
SOL_EFFORT = "high"
USD_PER_MILLION = {"sol_input": 2, "sol_output": 10}
RATES = {"astra": (10, 50)}


def worker_path():
    return Path(os.environ.get("METAWORLD_WORKER_PYTHON", ROOT / ".venv-metaworld/bin/python")).absolute()


def load_primitives():
    sys.path.insert(0, str(TOOLS))
    import metaworld_primitives

    metaworld_primitives.metaworld_subgoals.install()
    return metaworld_primitives


def save(path, data):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


def create_client(name, key, *, reasoning_effort="low", max_completion_tokens=300):
    from embodied_jev.evaluation_meter import make_policy

    if name == "jev":
        return make_policy("jev", {"url": "https://api.typesafe.ai/v1/systemone", "key": key, "model": JEV_MODEL})
    client = make_policy("chat", {"url": "https://api.openai.com/v1/chat/completions", "key": key, "model": ASTRA_MODEL})
    metered_post = client._post

    def post(url, **kwargs):
        kwargs["json"].update(max_completion_tokens=max_completion_tokens,
                              reasoning_effort=reasoning_effort, service_tier="default")
        return metered_post(url, **kwargs)

    client._post = post
    return client


def export_video(worker, ffmpeg, raw, target):
    subprocess.run([str(worker), str(TOOLS / "fadap_replay.py"), str(raw), str(target), ffmpeg], check=True)
    return str(target / "video.mp4")
