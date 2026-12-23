from pathlib import Path
import json
import random
from collections import Counter


def machine_split(records, seed=42):
    random.seed(seed)
    ids = sorted(set(r["machine_id"] for r in records))
    if len(ids) < 3:
        raise ValueError("Machine-ID leakage-safe split requires at least three machine IDs")
    train_ids, val_ids, test_ids = ids[:2], [ids[2]], [ids[-1]]
    if len(ids) == 3:
        train_ids, val_ids, test_ids = [ids[0]], [ids[1]], [ids[2]]
    split = {}
    for r in records:
        if r["machine_id"] in train_ids:
            split.setdefault("train", []).append(r)
        elif r["machine_id"] in val_ids:
            split.setdefault("val", []).append(r)
        elif r["machine_id"] in test_ids:
            split.setdefault("test", []).append(r)
    return split


def summarize_split(split):
    summary = {}
    for name, rows in split.items():
        summary[name] = {
            "count": len(rows),
            "normal": sum(r["label"] == 0 for r in rows),
            "anomalous": sum(r["label"] == 1 for r in rows),
            "machine_ids": sorted(set(r["machine_id"] for r in rows)),
        }
    return summary
