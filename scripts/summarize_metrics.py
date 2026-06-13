#!/usr/bin/env python3
"""Summarize Nerfstudio eval JSON files into CSV and Markdown."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


METRIC_NAMES = ("psnr", "ssim", "lpips")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", required=True, type=Path)
    parser.add_argument("--markdown", required=True, type=Path)
    parser.add_argument("--csv", required=True, type=Path)
    return parser.parse_args()


def flatten(data: Any, prefix: str = "") -> dict[str, Any]:
    items: dict[str, Any] = {}
    if isinstance(data, dict):
        for key, value in data.items():
            next_prefix = f"{prefix}.{key}" if prefix else str(key)
            items.update(flatten(value, next_prefix))
    elif isinstance(data, list):
        for index, value in enumerate(data):
            next_prefix = f"{prefix}.{index}" if prefix else str(index)
            items.update(flatten(value, next_prefix))
    else:
        items[prefix] = data
    return items


def as_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def extract_metrics(path: Path) -> dict[str, float | None]:
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    flat = flatten(data)

    result: dict[str, float | None] = {name: None for name in METRIC_NAMES}
    for metric in METRIC_NAMES:
        exact_matches = [
            value for key, value in flat.items()
            if key.lower().replace("-", "_").split(".")[-1] == metric
        ]
        fuzzy_matches = [
            value for key, value in flat.items()
            if metric in key.lower().replace("-", "_")
        ]
        for value in exact_matches + fuzzy_matches:
            number = as_float(value)
            if number is not None:
                result[metric] = number
                break

    return result


def load_time(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def infer_model_split(eval_path: Path) -> tuple[str, str]:
    stem = eval_path.stem
    if stem.endswith("_eval"):
        stem = stem[:-5]
    parts = stem.split("_")
    if len(parts) >= 2:
        return "_".join(parts[:-1]), parts[-1]
    return stem, "unknown"


def format_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def main() -> None:
    args = parse_args()
    args.markdown.parent.mkdir(parents=True, exist_ok=True)
    args.csv.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for eval_path in sorted(args.results_dir.glob("*_eval.json")):
        model, split = infer_model_split(eval_path)
        metrics = extract_metrics(eval_path)
        time_data = load_time(args.results_dir / f"{model}_{split}_time.json")
        rows.append(
            {
                "model": model,
                "split": split,
                "psnr": metrics["psnr"],
                "ssim": metrics["ssim"],
                "lpips": metrics["lpips"],
                "train_seconds": time_data.get("train_seconds"),
                "eval_seconds": time_data.get("eval_seconds"),
                "iterations": time_data.get("iterations"),
                "config": time_data.get("config"),
            }
        )

    fieldnames = (
        "model",
        "split",
        "psnr",
        "ssim",
        "lpips",
        "train_seconds",
        "eval_seconds",
        "iterations",
        "config",
    )
    with args.csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Metrics Summary",
        "",
        "| Model | Split | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Train(s) | Eval(s) | Iterations |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    if rows:
        for row in rows:
            lines.append(
                "| {model} | {split} | {psnr} | {ssim} | {lpips} | {train_seconds} | {eval_seconds} | {iterations} |".format(
                    **{key: format_value(value) for key, value in row.items()}
                )
            )
    else:
        lines.append("| No eval JSON files found | | | | | | | |")

    lines.extend(
        [
            "",
            "Notes:",
            "- PSNR and SSIM are higher-is-better.",
            "- LPIPS is lower-is-better.",
            "- Validation and test are evaluated as two separate filename-mode Nerfstudio datasets.",
        ]
    )
    args.markdown.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {args.markdown}")
    print(f"Wrote {args.csv}")


if __name__ == "__main__":
    main()
