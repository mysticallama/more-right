"""Shared helpers: config, paths, json io."""
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config():
    with open(ROOT / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def paths(dry=False):
    """Dry runs write to data_dry/ and results_dry/ so they never touch real data."""
    data = ROOT / ("data_dry" if dry else "data")
    results = ROOT / ("results_dry" if dry else "results")
    p = {
        "listings": data / "raw" / "listings.jsonl",
        "jd_cache": data / "raw" / "jd_cache.jsonl",
        "annotations": data / "raw" / "annotations.jsonl",
        "jobs": data / "processed" / "jobs.csv",
        "findings": data / "processed" / "findings.csv",
        "candidates": data / "processed" / "candidates.csv",
        "results": results,
    }
    for v in p.values():
        (v if v.suffix == "" else v.parent).mkdir(parents=True, exist_ok=True)
    return p


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def append_jsonl(path, row):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
