"""Render an archived FADAP attempt with the original room camera."""

import json
from pathlib import Path
import sys

from metaworld_to_viewer import render


def main(raw, output, ffmpeg):
    raw, target = Path(raw), Path(output)
    case, = json.loads((raw / "summary.json").read_text())["manifest"]["cases"]
    with (raw / f"{case['id']}-trace.jsonl").open() as trace:
        rows = [json.loads(line) for line in trace]
    target.mkdir(parents=True)
    render(case, rows, target, ffmpeg)


if __name__ == "__main__":
    main(*sys.argv[1:])
