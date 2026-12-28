#!/usr/bin/env python3
"""Export inference prompts and relative FOA audio paths for SpheraQA."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

SUBSET_MAP = {
    "all": None,
    "core": "SpheraQA-Core",
    "realworld_a": "SpheraQA-RealWorld-A",
    "realworld_b": "SpheraQA-RealWorld-B",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path(__file__).with_name("spheraqa.jsonl"))
    parser.add_argument("--output", "-o", type=Path, required=True)
    parser.add_argument("--subset", choices=tuple(SUBSET_MAP.keys()), default="all")
    parser.add_argument("--level", choices=("all", "L1", "L2", "L3"), default="all")
    args = parser.parse_args()

    target_subset = SUBSET_MAP[args.subset]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with args.dataset.open("r", encoding="utf-8") as src, args.output.open("w", encoding="utf-8") as dst:
        for line in src:
            if not line.strip():
                continue
            q = json.loads(line)
            if target_subset and q["subset"] != target_subset:
                continue
            if args.level != "all" and q["level"] != args.level:
                continue
            row = {
                "id": q["id"],
                "subset": q["subset"],
                "level": q["level"],
                "task": q["task"],
                "audio_path": q["audio_path"],
                "question": q["question"],
                "audio_format": {
                    "sample_rate": 16000,
                    "channels": 4,
                    "channel_order": ["W", "Y", "Z", "X"],
                    "normalization": "SN3D",
                },
            }
            dst.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    print(json.dumps({"questions": count, "subset": args.subset, "level": args.level, "output": str(args.output)}))


if __name__ == "__main__":
    main()
