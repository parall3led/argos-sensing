"""Append-only JSONL event logger + summarizer.

Design mirrors primordia-ecosystem: one JSON object per line, one file per
run. Trivially greppable, easy to stream, no DB dependency.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable


def JsonlEventLogger(path: Path) -> Callable[..., None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    fh = path.open("w")

    def sink(step: int, kind: str, **fields: Any) -> None:
        obj = {"step": int(step), "kind": kind}
        obj.update(fields)
        fh.write(json.dumps(obj) + "\n")
    sink.__dict__["_fh"] = fh
    sink.__dict__["close"] = fh.close
    return sink


def summarize_events(path: Path) -> dict:
    counts: dict[str, int] = {}
    episode_returns: list[float] = []
    successes: list[bool] = []
    senses_used: list[int] = []
    final_distances: list[float] = []
    if not path.exists():
        return {"counts": counts}
    with path.open() as fh:
        for line in fh:
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            k = obj.get("kind", "?")
            counts[k] = counts.get(k, 0) + 1
            if k == "episode_end":
                episode_returns.append(float(obj.get("episode_return", 0.0)))
                successes.append(bool(obj.get("success", False)))
                senses_used.append(int(obj.get("senses_used", 0)))
                final_distances.append(float(obj.get("final_distance", 0.0)))
    return {
        "counts": counts,
        "episode_returns": episode_returns,
        "successes": successes,
        "senses_used": senses_used,
        "final_distances": final_distances,
    }
