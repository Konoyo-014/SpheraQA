#!/usr/bin/env python3
"""Extract and SHA-256 verify SpheraQA-Core and SpheraQA-RealWorld-A FOA archives."""

from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--subset", choices=("all", "core", "realworld_a"), default="all")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    subset_filter = {
        "all": None,
        "core": "SpheraQA-Core",
        "realworld_a": "SpheraQA-RealWorld-A",
    }[args.subset]
    root = (args.output_dir or args.repository).resolve()

    media_all = [
        json.loads(line)
        for line in (args.repository / "media.jsonl").open("r", encoding="utf-8")
        if line.strip()
    ]
    media = [m for m in media_all if not subset_filter or m["subset"] == subset_filter]
    expected = {row["audio_path"]: row for row in media}
    if len(expected) != len(media):
        raise ValueError("Duplicate media audio_path in media.jsonl")
    for rel in expected:
        pp = PurePosixPath(rel)
        if pp.is_absolute() or ".." in pp.parts or len(pp.parts) != 3 or pp.parts[0] != "audio" or pp.suffix != ".wav":
            raise ValueError(f"Invalid media path: {rel}")

    def check_file(row: dict) -> None:
        path = root / row["audio_path"]
        if not path.is_file() or path.is_symlink() or path.stat().st_size != row["bytes"] or file_sha256(path) != row["sha256"]:
            raise ValueError(f"Audio missing or hash mismatch: {row['audio_path']}")

    if args.verify_only:
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(check_file, media))
        print(json.dumps({"status": "verified", "subset": args.subset, "audio_files": len(media)}))
        return

    parts_meta = json.loads((args.repository / "audio_parts.json").read_text(encoding="utf-8"))["parts"]
    parts = [p for p in parts_meta if not subset_filter or p["subset"] == subset_filter]
    seen: set[str] = set()
    for part in parts:
        archive_path = args.repository / part["file"]
        if not archive_path.is_file() or archive_path.stat().st_size != part["bytes"]:
            raise ValueError(f"Archive missing or size mismatch: {part['file']}")
        if file_sha256(archive_path) != part["sha256"]:
            raise ValueError(f"Archive SHA-256 mismatch: {part['file']}")
        with tarfile.open(archive_path, mode="r|gz") as tar:
            for member in tar:
                if not member.isfile() or member.name not in expected or member.name in seen:
                    raise ValueError(f"Unexpected or duplicate archive member: {member.name}")
                row = expected[member.name]
                if member.size != row["bytes"]:
                    raise ValueError(f"Member size mismatch: {member.name}")
                target = root / member.name
                target.parent.mkdir(parents=True, exist_ok=True)
                write = not target.exists()
                if not write:
                    check_file(row)
                tmp_target = target.with_suffix(".partial")
                h = hashlib.sha256()
                dst = tmp_target.open("wb") if write else None
                try:
                    with tar.extractfile(member) as src:
                        for block in iter(lambda: src.read(4 * 1024 * 1024), b""):
                            h.update(block)
                            if dst:
                                dst.write(block)
                finally:
                    if dst:
                        dst.close()
                if h.hexdigest() != row["sha256"]:
                    if tmp_target.exists():
                        tmp_target.unlink()
                    raise ValueError(f"Extracted audio SHA-256 mismatch: {member.name}")
                if write:
                    tmp_target.replace(target)
                seen.add(member.name)
        print(json.dumps({"part": part["file"], "extracted": len(seen), "total": len(media)}), flush=True)

    if seen != set(expected):
        raise ValueError(f"Archives do not cover all media files ({len(seen)}/{len(expected)})")
    print(json.dumps({"status": "verified", "subset": args.subset, "audio_files": len(media), "audio_bytes": sum(m["bytes"] for m in media)}))


if __name__ == "__main__":
    main()
