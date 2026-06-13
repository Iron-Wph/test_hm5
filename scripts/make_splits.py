#!/usr/bin/env python3
"""Create Nerfstudio filename-based validation and test datasets.

The script reads a processed Nerfstudio dataset, creates a 60:20:20 split
manifest, then builds two datasets:

- toy_val_dataset: train frames + validation frames renamed as eval_*.
- toy_test_dataset: train frames + test frames renamed as eval_*.

Nerfstudio's filename eval mode uses train/eval names, so validation and test
are materialized as two separate eval datasets.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
from pathlib import Path
from typing import Any


ASSET_FIELDS = ("file_path", "mask_path", "depth_file_path")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path, help="Processed Nerfstudio dataset directory.")
    parser.add_argument("--output-root", required=True, type=Path, help="Directory where split datasets are created.")
    parser.add_argument("--prefix", default="toy", help="Output dataset prefix.")
    parser.add_argument("--strategy", choices=("interleaved", "sequential"), default="interleaved")
    parser.add_argument("--train-ratio", type=float, default=0.6)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--manifest-dir", type=Path, default=None)
    return parser.parse_args()


def natural_key(path: str) -> list[Any]:
    import re

    parts: list[Any] = []
    for item in re.split(r"(\d+)", path):
        parts.append(int(item) if item.isdigit() else item)
    return parts


def assign_splits(count: int, strategy: str) -> list[str]:
    if count < 5:
        raise ValueError(
            "Only "
            f"{count} posed frame(s) were found in transforms.json; at least 5 are required "
            "to create a 60:20:20 split. This usually means COLMAP failed to recover camera "
            "poses for the video. Re-process the video with fewer/sharper frames, for example: "
            "bash run_toy_nvs.sh --video data/toy.mp4 --frames 200 --clean-process --quick. "
            "If it still fails, try: bash run_toy_nvs.sh --video data/toy.mp4 --frames 120 "
            "--clean-process --colmap-matcher exhaustive --quick."
        )

    if strategy == "interleaved":
        pattern = ("train", "train", "train", "val", "test")
        return [pattern[i % len(pattern)] for i in range(count)]

    train_end = round(count * 0.6)
    val_end = round(count * 0.8)
    return [
        "train" if i < train_end else "val" if i < val_end else "test"
        for i in range(count)
    ]


def resolve_asset(input_dir: Path, asset_path: str) -> Path:
    candidate = Path(asset_path)
    if candidate.is_absolute():
        return candidate
    return input_dir / candidate


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()

    try:
        rel_src = os.path.relpath(src, start=dst.parent)
        dst.symlink_to(rel_src)
        return
    except OSError:
        pass

    try:
        os.link(src, dst)
        return
    except OSError:
        pass

    shutil.copy2(src, dst)


def copy_frame_assets(
    frame: dict[str, Any],
    input_dir: Path,
    dataset_dir: Path,
    role_name: str,
    index: int,
) -> dict[str, Any]:
    output_frame = dict(frame)

    for field in ASSET_FIELDS:
        if field not in frame:
            continue
        src = resolve_asset(input_dir, str(frame[field]))
        if not src.exists():
            raise FileNotFoundError(f"Asset does not exist: {src}")

        ext = src.suffix or ".png"
        subdir = {
            "file_path": "images",
            "mask_path": "masks",
            "depth_file_path": "depth",
        }[field]
        dst = dataset_dir / subdir / f"{role_name}_{index:06d}{ext}"
        link_or_copy(src, dst)
        output_frame[field] = dst.relative_to(dataset_dir).as_posix()

    return output_frame


def write_dataset(
    source: dict[str, Any],
    input_dir: Path,
    dataset_dir: Path,
    train_frames: list[dict[str, Any]],
    eval_frames: list[dict[str, Any]],
) -> None:
    if dataset_dir.exists():
        shutil.rmtree(dataset_dir)
    dataset_dir.mkdir(parents=True, exist_ok=True)

    output = {k: v for k, v in source.items() if k != "frames"}
    frames: list[dict[str, Any]] = []

    for idx, frame in enumerate(train_frames):
        frames.append(copy_frame_assets(frame, input_dir, dataset_dir, "train", idx))
    for idx, frame in enumerate(eval_frames):
        frames.append(copy_frame_assets(frame, input_dir, dataset_dir, "eval", idx))

    output["frames"] = frames
    with (dataset_dir / "transforms.json").open("w", encoding="utf-8") as file:
        json.dump(output, file, indent=2)


def write_manifest(
    manifest_dir: Path,
    rows: list[dict[str, Any]],
    counts: dict[str, int],
    args: argparse.Namespace,
) -> None:
    manifest_dir.mkdir(parents=True, exist_ok=True)

    csv_path = manifest_dir / "split_manifest.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=("index", "split", "file_path"))
        writer.writeheader()
        writer.writerows(rows)

    json_path = manifest_dir / "split_manifest.json"
    payload = {
        "strategy": args.strategy,
        "requested_ratio": {
            "train": args.train_ratio,
            "val": args.val_ratio,
            "test": args.test_ratio,
        },
        "counts": counts,
        "total": sum(counts.values()),
        "outputs": {
            "validation_dataset": str(args.output_root / f"{args.prefix}_val_dataset"),
            "test_dataset": str(args.output_root / f"{args.prefix}_test_dataset"),
        },
    }
    with json_path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)


def main() -> None:
    args = parse_args()
    transforms_path = args.input / "transforms.json"
    if not transforms_path.exists():
        raise FileNotFoundError(f"Missing transforms.json: {transforms_path}")

    with transforms_path.open("r", encoding="utf-8") as file:
        source = json.load(file)

    frames = sorted(source.get("frames", []), key=lambda item: natural_key(str(item.get("file_path", ""))))
    if not frames:
        raise ValueError("No frames found in transforms.json.")

    split_names = assign_splits(len(frames), args.strategy)
    groups = {"train": [], "val": [], "test": []}
    rows: list[dict[str, Any]] = []

    for index, (frame, split_name) in enumerate(zip(frames, split_names)):
        groups[split_name].append(frame)
        rows.append(
            {
                "index": index,
                "split": split_name,
                "file_path": frame.get("file_path", ""),
            }
        )

    val_dataset = args.output_root / f"{args.prefix}_val_dataset"
    test_dataset = args.output_root / f"{args.prefix}_test_dataset"

    write_dataset(source, args.input, val_dataset, groups["train"], groups["val"])
    write_dataset(source, args.input, test_dataset, groups["train"], groups["test"])

    manifest_dir = args.manifest_dir or args.output_root
    write_manifest(
        manifest_dir,
        rows,
        {name: len(items) for name, items in groups.items()},
        args,
    )

    print(f"Created validation dataset: {val_dataset}")
    print(f"Created test dataset: {test_dataset}")
    print(f"Counts: train={len(groups['train'])}, val={len(groups['val'])}, test={len(groups['test'])}")


if __name__ == "__main__":
    main()
