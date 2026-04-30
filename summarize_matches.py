#!/usr/bin/env python3
"""
Summarize power and temperature across multiple match folders.

Input directory structure:
  root/
    EVENT_P1/
      *.wpilog
    EVENT_Q21/
      *.wpilog
    EVENT_E4/
      *.wpilog

For each match folder, this script:
  - Loads and merges Phoenix6 logs
  - Computes total supply energy per configured group
  - Computes max device temperature per configured group

Plots:
  1) Stacked bar chart of total supply energy by match (stacked by group)
  2) Box-and-whisker chart of max temperature by mechanism across matches
"""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

from analyze_power import (
    _device,
    _get_plt,
    build_device_to_group,
    discover_wpilog_paths,
    load_config,
    load_phoenix6_signals,
    merge_signals,
    stitch_continuations,
    supply_aggregation,
    temperature_aggregation,
    DEFAULT_CONFIG_NAME,
)
from wpiutil.log import DataLogReader


MATCH_PATTERN = re.compile(r"([PQE])(\d+)", re.IGNORECASE)
MATCH_TOKEN_PATTERN = re.compile(r"^([PQE])(\d+)$", re.IGNORECASE)
MATCH_ORDER = {"P": 0, "Q": 1, "E": 2}


def parse_match_id(folder_name: str) -> tuple[str, int] | None:
    """
    Parse match id from a folder name.
    Prefer explicit underscore-separated tokens like EVENT_Q21, then fall back
    to the last broad match to avoid picking event-code fragments like MICMP4.
    """
    for token in reversed(folder_name.split("_")):
        token = token.strip()
        if not token:
            continue
        token_match = MATCH_TOKEN_PATTERN.match(token)
        if token_match:
            return token_match.group(1).upper(), int(token_match.group(2))

    fallback_matches = list(MATCH_PATTERN.finditer(folder_name))
    if fallback_matches:
        m = fallback_matches[-1]
        return m.group(1).upper(), int(m.group(2))
    return None


def extract_match_key(folder_name: str) -> tuple[int, int, str]:
    """
    Return sortable key for match folders.
    Order: P before Q before E; then numeric ascending.
    Folders without a recognizable match id sort last alphabetically.
    """
    parsed = parse_match_id(folder_name)
    if not parsed:
        return (99, 99_999, folder_name.upper())
    phase, number = parsed
    return (MATCH_ORDER[phase], number, folder_name.upper())


def extract_match_label(folder_name: str) -> str:
    """Return compact match label like P1, Q21, E4 when possible."""
    parsed = parse_match_id(folder_name)
    if not parsed:
        return folder_name
    phase, number = parsed
    return f"{phase}{number}"


def load_match_signals(match_dir: Path) -> dict:
    """Load and merge all .wpilog files found within one match folder."""
    path_groups = discover_wpilog_paths(match_dir)
    if not path_groups:
        raise ValueError(f"No .wpilog files found in {match_dir}")

    file_data: list[tuple[dict, tuple[int, int] | None]] = []
    for file_list, _ in path_groups:
        if len(file_list) == 1:
            path = file_list[0]
            signals = load_phoenix6_signals(str(path), time_range=None)
            file_data.append((signals, None))
        else:
            signals, _, _ = stitch_continuations(file_list)
            file_data.append((signals, None))

    return merge_signals(file_data)


def resolve_group_order(config: dict) -> list[str]:
    """Return plotting group order from config."""
    ordered = list(config.get("groups", {}).keys())
    if config.get("include_ungrouped", False):
        ordered.append("Ungrouped")
    return ordered


def summarize_match(
    match_dir: Path,
    group_order: list[str],
    config_groups: dict[str, list[str]],
    include_ungrouped: bool,
) -> tuple[dict[str, float], dict[str, float]]:
    """Return (energy_by_group_joules, max_temp_by_group_celsius) for one match."""
    signals = load_match_signals(match_dir)

    # Restrict mapping to devices that exist in this match's logs.
    available_devices = (
        set(_device(t) for t in signals.get("supply_current", {}))
        | set(_device(t) for t in signals.get("supply_voltage", {}))
        | set(_device(t) for t in signals.get("device_temp", {}))
    )
    group_map = build_device_to_group(
        available_devices, config_groups, include_ungrouped
    )

    energy_by_group = {g: 0.0 for g in group_order}
    temp_by_group = {g: np.nan for g in group_order}

    supply_result = supply_aggregation(signals, group_map)
    if supply_result:
        _, per_group_sup, _ = supply_result
        for group_name in group_order:
            if group_name in per_group_sup:
                energy_by_group[group_name] = float(per_group_sup[group_name][2][-1])

    temp_result = temperature_aggregation(signals, group_map)
    if temp_result:
        _, _, per_dev_temp = temp_result
        for group_name in group_order:
            if group_name not in per_dev_temp:
                continue
            dev_maxes = [
                float(np.max(arr))
                for arr in per_dev_temp[group_name].values()
                if arr.size > 0
            ]
            if dev_maxes:
                temp_by_group[group_name] = max(dev_maxes)

    return energy_by_group, temp_by_group


def compute_match_signature(match_dir: Path) -> str:
    """Hash wpilog names/sizes/mtimes so cache invalidates when match data changes."""
    digest = hashlib.sha256()
    wpilogs = sorted(p for p in match_dir.glob("*.wpilog") if p.is_file())
    for path in wpilogs:
        stat = path.stat()
        digest.update(path.name.encode("utf-8"))
        digest.update(str(stat.st_size).encode("utf-8"))
        digest.update(str(stat.st_mtime_ns).encode("utf-8"))
    return digest.hexdigest()


def load_checkpoint(checkpoint_path: Path) -> dict[str, Any]:
    """Load checkpoint JSON; return empty structure if missing/invalid."""
    if not checkpoint_path.exists():
        return {"version": 1, "matches": {}}
    try:
        with checkpoint_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return {"version": 1, "matches": {}}
    if not isinstance(data, dict):
        return {"version": 1, "matches": {}}
    matches = data.get("matches", {})
    if not isinstance(matches, dict):
        matches = {}
    return {"version": 1, "matches": matches}


def save_checkpoint(checkpoint_path: Path, checkpoint: dict[str, Any]) -> None:
    """Write checkpoint atomically."""
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = checkpoint_path.with_suffix(checkpoint_path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(checkpoint, f, indent=2, sort_keys=True)
    tmp_path.replace(checkpoint_path)


def _read_enable_samples_and_span(
    wpilog_path: Path, enable_topic: str
) -> tuple[list[tuple[int, bool]], tuple[int, int] | None]:
    """
    Read enable topic samples and file timestamp span from one wpilog.
    Returns (samples, (min_ts, max_ts) or None).
    """
    reader = DataLogReader(str(wpilog_path))
    if not reader.isValid():
        return [], None

    entries: dict[int, tuple[str, str]] = {}
    enable_entry_id: int | None = None
    samples: list[tuple[int, bool]] = []
    ts_min: int | None = None
    ts_max: int | None = None

    for record in reader:
        if record.isControl():
            if record.isStart():
                start_data = record.getStartData()
                entries[start_data.entry] = (start_data.name, start_data.type)
                if start_data.name == enable_topic and start_data.type == "boolean":
                    enable_entry_id = start_data.entry
            continue

        ts = record.getTimestamp()
        ts_min = ts if ts_min is None else min(ts_min, ts)
        ts_max = ts if ts_max is None else max(ts_max, ts)

        if enable_entry_id is None:
            continue
        if record.getEntry() != enable_entry_id:
            continue
        try:
            samples.append((ts, record.getBoolean()))
        except (TypeError, ValueError):
            continue

    span = (ts_min, ts_max) if ts_min is not None and ts_max is not None else None
    return samples, span


def count_brownouts(match_dir: Path, enable_topic: str) -> int:
    """
    Count brownouts in one match folder.
    Brownout = disabled period (RobotEnable false) lasting < 1.0 second.
    """
    path_groups = discover_wpilog_paths(match_dir)
    if not path_groups:
        return 0

    merged_samples: list[tuple[int, bool]] = []

    # Stitch continuations only within each path group; do not append separate
    # canbus/hoot logs end-to-end, since they represent the same match timeline.
    for file_list, _ in path_groups:
        group_samples: list[tuple[int, bool]] = []
        prev_end_us: int | None = None
        group_start_us: int | None = None
        for wpilog in file_list:
            samples, span = _read_enable_samples_and_span(wpilog, enable_topic)
            if span is None:
                continue
            span_start, span_end = span
            offset_us = (prev_end_us - span_start) if prev_end_us is not None else 0
            prev_end_us = (prev_end_us or span_start) + (span_end - span_start)
            adjusted = [(ts + offset_us, enabled) for ts, enabled in samples]
            if adjusted and group_start_us is None:
                group_start_us = adjusted[0][0]
            group_samples.extend(adjusted)

        if not group_samples:
            continue

        # Normalize each group to t=0 so parallel logs overlap instead of duplicating.
        assert group_start_us is not None
        merged_samples.extend(
            (ts - group_start_us, enabled) for ts, enabled in group_samples
        )

    if not merged_samples:
        return 0

    merged_samples.sort(key=lambda item: item[0])
    dedup: dict[int, bool] = {}
    for ts, enabled in merged_samples:
        dedup[ts] = enabled
    samples = sorted(dedup.items())

    brownouts = 0
    disabled_start: int | None = None
    prev_enabled = samples[0][1]
    if not prev_enabled:
        disabled_start = samples[0][0]

    for ts, enabled in samples[1:]:
        if prev_enabled and not enabled:
            disabled_start = ts
        elif (not prev_enabled) and enabled and disabled_start is not None:
            duration_s = (ts - disabled_start) / 1e6
            if duration_s < 1.0:
                brownouts += 1
            disabled_start = None
        prev_enabled = enabled

    return brownouts


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create match-level power/temperature summary charts from match subfolders."
    )
    parser.add_argument(
        "root",
        type=Path,
        help="Folder containing per-match subfolders (e.g. MILIV_Q21), each with .wpilog files.",
    )
    parser.add_argument(
        "-c",
        "--config",
        type=Path,
        default=None,
        help=f"Config file for group ordering (default: {DEFAULT_CONFIG_NAME} in cwd or script dir).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output PNG path. Defaults to <root_name>_match_summary.png in cwd.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Checkpoint JSON path. Defaults to <root>/.summarize_matches_checkpoint.json.",
    )
    args = parser.parse_args()

    if not args.root.exists() or not args.root.is_dir():
        print(
            f"Error: root must be an existing directory: {args.root}", file=sys.stderr
        )
        sys.exit(1)

    config = load_config(args.config)
    if not config.get("groups"):
        print(
            "Error: config must define [groups] to control plotting order.",
            file=sys.stderr,
        )
        sys.exit(1)

    match_dirs = [p for p in args.root.iterdir() if p.is_dir()]
    if not match_dirs:
        print(f"Error: no subfolders found under {args.root}", file=sys.stderr)
        sys.exit(1)
    match_dirs.sort(key=lambda p: extract_match_key(p.name))
    checkpoint_path = args.checkpoint or (
        args.root / ".summarize_matches_checkpoint.json"
    )
    checkpoint = load_checkpoint(checkpoint_path)

    group_order = resolve_group_order(config)
    if not group_order:
        print(
            "Error: no configured groups matched any devices in logs.", file=sys.stderr
        )
        sys.exit(1)

    labels: list[str] = []
    energy_rows: list[list[float]] = []
    temp_rows: list[list[float]] = []
    brownout_counts: list[int] = []

    for match_dir in match_dirs:
        match_name = match_dir.name
        signature = compute_match_signature(match_dir)
        record = checkpoint["matches"].get(match_name, {})
        if not isinstance(record, dict):
            record = {}

        label = extract_match_label(match_name)
        energy_by_group: dict[str, float] | None = None
        temp_by_group: dict[str, float] | None = None
        brownouts: int | None = None

        cache_valid = record.get("signature") == signature
        if cache_valid:
            cached_energy = record.get("energy_by_group")
            cached_temp = record.get("temp_by_group")
            cached_brownouts = record.get("brownouts")
            if isinstance(cached_energy, dict):
                energy_by_group = {
                    g: float(cached_energy.get(g, 0.0)) for g in group_order
                }
            if isinstance(cached_temp, dict):
                temp_by_group = {
                    g: float(cached_temp[g])
                    if g in cached_temp and cached_temp[g] is not None
                    else np.nan
                    for g in group_order
                }
            if isinstance(cached_brownouts, int):
                brownouts = cached_brownouts

        try:
            if energy_by_group is None or temp_by_group is None:
                energy_by_group, temp_by_group = summarize_match(
                    match_dir,
                    group_order,
                    config.get("groups", {}),
                    config.get("include_ungrouped", False),
                )
            if brownouts is None:
                brownouts = count_brownouts(match_dir, config["robot_enable_topic"])
        except ValueError as exc:
            print(f"Skipping {match_name}: {exc}", file=sys.stderr)
            continue

        checkpoint["matches"][match_name] = {
            "signature": signature,
            "label": label,
            "energy_by_group": {g: float(energy_by_group[g]) for g in group_order},
            "temp_by_group": {
                g: (None if np.isnan(temp_by_group[g]) else float(temp_by_group[g]))
                for g in group_order
            },
            "brownouts": int(brownouts),
        }
        save_checkpoint(checkpoint_path, checkpoint)

        labels.append(label)
        energy_rows.append([energy_by_group[g] for g in group_order])
        temp_rows.append([temp_by_group[g] for g in group_order])
        brownout_counts.append(brownouts)

    if not labels:
        print("Error: no valid match data found to plot.", file=sys.stderr)
        sys.exit(1)

    # Convert integrated energy from joules to watt-hours for plotting.
    energy_data = np.array(energy_rows, dtype=float) / 3600.0
    x = np.arange(len(labels))

    plt = _get_plt()
    if plt is None:
        print(
            "Error: matplotlib is required. Install with: pip install matplotlib",
            file=sys.stderr,
        )
        sys.exit(1)

    fig, axes = plt.subplots(2, 1, figsize=(max(12, len(labels) * 0.8), 10))

    # Use one consistent high-contrast color per mechanism across both charts.
    mechanism_palette = [
        "#0072B2",  # blue
        "#D55E00",  # vermillion
        "#009E73",  # bluish green
        "#CC79A7",  # reddish purple
        "#E69F00",  # orange
        "#56B4E9",  # sky blue
        "#F0E442",  # yellow
        "#000000",  # black
        "#8C564B",  # brown
        "#17BECF",  # cyan
    ]
    group_colors = {
        group_name: mechanism_palette[i % len(mechanism_palette)]
        for i, group_name in enumerate(group_order)
    }

    # Top chart: stacked energy bars
    bottoms = np.zeros(len(labels), dtype=float)
    for idx, group_name in enumerate(group_order):
        values = energy_data[:, idx]
        axes[0].bar(
            x, values, bottom=bottoms, label=group_name, color=group_colors[group_name]
        )
        bottoms += values
    axes[0].set_ylabel("Total supply energy (Wh)")
    axes[0].set_title("Total Power Use by Match (stacked by group)")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(loc="upper left", ncol=2, fontsize=8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=45, ha="right")
    axes[0].set_xlabel("Match")
    totals = energy_data.sum(axis=1)
    label_pad = max(float(np.nanmax(totals)) * 0.02, 1.0)
    for i, count in enumerate(brownout_counts):
        axes[0].text(
            x[i],
            totals[i] + label_pad,
            f"BO: {count}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    # Bottom chart: per-mechanism box-and-whisker of match max temperatures
    box_data: list[np.ndarray] = []
    box_labels: list[str] = []
    box_colors: list[str] = []
    for idx, group_name in enumerate(group_order):
        values = np.array([row[idx] for row in temp_rows], dtype=float)
        valid = values[~np.isnan(values)]
        if valid.size == 0:
            continue
        box_data.append(valid)
        box_labels.append(group_name)
        box_colors.append(group_colors[group_name])

    if box_data:
        bp = axes[1].boxplot(
            box_data, tick_labels=box_labels, showmeans=True, patch_artist=True
        )
        for patch, color in zip(bp["boxes"], box_colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
    else:
        axes[1].text(
            0.5,
            0.5,
            "No temperature data",
            ha="center",
            va="center",
            transform=axes[1].transAxes,
        )
    axes[1].set_ylabel("Max device temperature (C)")
    axes[1].set_title("Maximum Temperature Distribution by Mechanism")
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].tick_params(axis="x", rotation=45)
    axes[1].set_xlabel("Mechanism")

    fig.suptitle(f"Match Summary: {args.root.name}", fontsize=13)
    plt.tight_layout()

    out_path = args.output or (Path.cwd() / f"{args.root.name}_match_summary.png")
    plt.savefig(out_path, dpi=150)
    print(f"Plot saved to {out_path}")


if __name__ == "__main__":
    main()
