"""Shared paths and small I/O helpers."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Iterator

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
CONFIGS = ROOT / "configs"
LOGS = ROOT / "logs"
RESULTS = ROOT / "results"


def load_json(path: Path) -> Any:
    return json.loads(Path(path).read_text())


def catalog() -> dict:
    return load_json(DATA / "catalog.json")


def trusted_reference() -> dict:
    return load_json(DATA / "trusted_reference.json")


def tasks() -> list[dict]:
    return load_json(DATA / "tasks.json")["tasks"]


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(record, default=str) + "\n")


def read_jsonl(path: Path) -> Iterator[dict]:
    if not Path(path).exists():
        return iter(())
    with open(path) as f:
        return iter([json.loads(line) for line in f if line.strip()])


def write_jsonl(path: Path, records: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in records:
            f.write(json.dumps(r, default=str) + "\n")
