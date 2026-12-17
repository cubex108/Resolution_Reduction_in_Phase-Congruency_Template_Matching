#!/usr/bin/env python3
"""Build local 3MOS input metadata from official split lists and extracted images.

Python 3.10+, standard library only. No download, image decoding or model execution.
Obtain the official lists from https://github.com/3M-OS/3MOS at PINNED_COMMIT.
See run_3mos.py --help for the extraction layout and commands.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path, PurePosixPath
import sys
import zlib

PINNED_COMMIT = "7208cf7d7436a2a6535930139def100e3bc2a9d5"
EXPECTED_SPLITS = {"test": 22625, "val": 22617, "train": 67832}
EXPECTED_SENSORS = {"ALOS": 2650, "GF3": 14209, "RCM": 3745,
                    "Radarsat": 7827, "SEN": 84643}
SPLIT_ORDER = {"test": 0, "val": 1, "train": 2}
PROTOCOL = Path(__file__).resolve().parent / 'benchmark/protocol_contract.json'


def safe_relative(text: str) -> str:
    text = text.strip().replace("\\", "/")
    path = PurePosixPath(text)
    if (not text or path.is_absolute() or ".." in path.parts
            or ":" in text or str(path) != text):
        raise ValueError("Unsafe or non-canonical upstream path: " + text)
    return text


def split_records(split_dir: Path) -> list[dict]:
    files = sorted(split_dir.glob("*.txt"))
    if len(files) != 60:
        raise ValueError(f"Expected all 60 official split files, found {len(files)}")
    records, seen_pairs, seen_images, seen_ids = [], set(), set(), set()
    for source in files:
        sensor, scene, split = source.stem.rsplit("_", 2)
        if sensor not in EXPECTED_SENSORS or split not in SPLIT_ORDER or not scene:
            raise ValueError("Unexpected official split filename: " + source.name)
        # The original loader numbers nonempty lines, starting at one.
        lines = [safe_relative(line) for line in
                 source.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
        if len(lines) % 2:
            raise ValueError("Unpaired final line in " + source.name)
        for index in range(0, len(lines), 2):
            optical, sar = lines[index:index + 2]
            op, sp = PurePosixPath(optical), PurePosixPath(sar)
            if ("opt" not in op.parts or "sar" not in sp.parts
                    or op.parts[0] != sensor or sp.parts[0] != sensor
                    or op.parent.name != scene
                    or not op.name.startswith("opt_")
                    or not sp.name.startswith("sar_")
                    or op.name[4:] != sp.name[4:]):
                raise ValueError(f"Unexpected optical/SAR pair at {source.name}:{index + 1}")
            pair_id = "3MOS_" + str(op.with_suffix("")).replace("/", "_")
            if ((optical, sar) in seen_pairs or optical in seen_images
                    or sar in seen_images or pair_id in seen_ids):
                raise ValueError("Duplicate image/pair or split collision: " + pair_id)
            seen_pairs.add((optical, sar))
            seen_images.update((optical, sar))
            seen_ids.add(pair_id)
            # Preserve the executed manifest's field names and field order.
            records.append(dict(pair_id=pair_id, sensor=sensor, scene=scene,
                official_split=split, optical_relpath=optical, sar_relpath=sar,
                optical_crc32=None, sar_crc32=None, optical_bytes=None, sar_bytes=None,
                source_available=True, missing_archive_members=[],
                official_list="data_split/" + source.name,
                official_line_optical=index + 1, parent_scene_id=None))
    counts = dict(Counter(row["official_split"] for row in records))
    sensors = dict(Counter(row["sensor"] for row in records))
    if counts != EXPECTED_SPLITS or sensors != EXPECTED_SENSORS:
        raise ValueError(f"Pinned release membership differs: splits={counts}, sensors={sensors}")
    records.sort(key=lambda row: (SPLIT_ORDER[row["official_split"]], row["sensor"],
                                 row["scene"], row["optical_relpath"]))
    return records


def add_integrity(row: dict, root: Path) -> None:
    for side in ("optical", "sar"):
        relative = row[side + "_relpath"]
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError("Missing image or path outside data root: " + relative)
        crc, size = 0, 0
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                crc = zlib.crc32(block, crc)
                size += len(block)
        row[side + "_bytes"] = size
        row[side + "_crc32"] = f"{crc & 0xffffffff:08x}"


def check_manifest(records: list[dict], reference: Path, partial: bool) -> None:
    selected = {row["pair_id"]: row for row in records}
    found, total = set(), 0
    with reference.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if not line.strip():
                continue
            old = json.loads(line)
            total += 1
            pair_id = old["pair_id"]
            if pair_id in selected:
                if pair_id in found:
                    raise ValueError("Duplicate pair in reference: " + pair_id)
                generated = selected[pair_id]
                differences = [key for key, value in generated.items()
                               if key not in old or old[key] != value]
                if differences:
                    raise ValueError(f"Reference mismatch {pair_id}: {differences}")
                found.add(pair_id)
    if found != selected.keys() or (not partial and total != len(records)):
        raise ValueError("Reference membership differs from generated manifest")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split-dir", type=Path, required=True,
                        help="Pinned upstream data_split directory (all 60 .txt files)")
    parser.add_argument("--data-root", type=Path, required=True,
                        help="Extracted archive root directly containing ALOS, GF3, RCM, Radarsat, SEN")
    parser.add_argument("--output-root", type=Path,
                        help="Stage root; writes metadata/pairs.jsonl, metadata/manifest_signature.json and protocol_contract.json")
    parser.add_argument("--check-manifest", type=Path,
                        help="Compare all generated fields against an existing read-only manifest")
    parser.add_argument("--check-only", action="store_true", help="Read inputs and report; write no files")
    parser.add_argument("--limit", type=int,
                        help="Check only first N sorted records; requires --check-only; never writes partial production metadata")
    args = parser.parse_args(argv)
    if not args.check_only and args.output_root is None:
        parser.error("--output-root is required unless --check-only")
    if args.limit is not None and (not args.check_only or args.limit <= 0):
        parser.error("--limit must be positive and requires --check-only")
    records = split_records(args.split_dir)
    total = len(records)
    if args.limit is not None:
        records = records[:args.limit]
    root = args.data_root.resolve(strict=True)
    for row in records:
        add_integrity(row, root)
    if args.check_manifest:
        check_manifest(records, args.check_manifest, len(records) != total)
    manifest = "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
                       for row in records).encode("utf-8")
    digest = hashlib.sha256(manifest).hexdigest()
    counts = dict(Counter(row["official_split"] for row in records))
    if not args.check_only:
        signature = dict(pairs=len(records), sha256=digest,
                         created_utc=datetime.now(timezone.utc).isoformat(), split_counts=counts)
        outputs = {
            args.output_root / "metadata/pairs.jsonl": manifest,
            args.output_root / "metadata/manifest_signature.json":
                (json.dumps(signature, indent=2) + "\n").encode("utf-8"),
            args.output_root / "protocol_contract.json": PROTOCOL.read_bytes(),
        }
        # Refuse to mix a new input/protocol identity into an existing stage.
        for path, data in list(outputs.items()):
            if path.exists() and path.name != "manifest_signature.json":
                old = path.read_bytes()
                if path.name == "protocol_contract.json" and json.loads(old) == json.loads(data):
                    # Preserve a supplied contract's byte identity, including CRLF.
                    outputs[path] = old
                elif old != data:
                    raise ValueError("Existing output differs; use a new --output-root: " + str(path))
        for path, data in outputs.items():
            if path.resolve() == PROTOCOL:
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_name(path.name + ".prepare-3mos.tmp")
            temp.write_bytes(data)
            temp.replace(path)
    print(json.dumps(dict(upstream_commit=PINNED_COMMIT, official_pairs=total,
                          checked_pairs=len(records), split_counts=counts, manifest_sha256=digest,
                          reference_matched=bool(args.check_manifest), wrote_files=not args.check_only),
                     sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError) as exc:
        print("prepare_3mos: " + str(exc), file=sys.stderr)
        raise SystemExit(1)
