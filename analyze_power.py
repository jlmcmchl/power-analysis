#!/usr/bin/env python3
"""
Analyze power use and current draw from WPILog files.

Reads Phoenix6/*/SupplyCurrent, StatorCurrent, SupplyVoltage, MotorVoltage, DeviceTemp topics
and plots:
  - Total supply current over time
  - Integrated supply power (supply current * supply voltage * dt)
  - Total stator current over time (from StatorCurrent signal)
  - Integrated stator power (stator current * abs(motor voltage) * dt)
  - Device temperature (avg per group, and per device within each group)

Optional --wattage --group NAME (requires analyze_power.toml groups): two plots of
supply power (W) vs time — group total and per-motor — instead of the default
integrated-energy dashboard.
"""

import argparse
import fnmatch
import re
import sys
import tomllib
from collections import defaultdict
from pathlib import Path

import numpy as np

try:
    from wpiutil.log import DataLogReader
except ImportError:
    print(
        "Error: robotpy-wpiutil is required. Install with: pip install robotpy-wpiutil (or uv add robotpy)",
        file=sys.stderr,
    )
    sys.exit(1)


def _get_plt():
    try:
        import matplotlib

        matplotlib.use("Agg")  # Non-interactive; we always save to file
        import matplotlib.pyplot as plt

        return plt
    except ImportError:
        return None


# Topic patterns to match (fnmatch style)
SUPPLY_CURRENT_PATTERN = "Phoenix6/*/SupplyCurrent"
STATOR_CURRENT_PATTERN = "Phoenix6/*/StatorCurrent"
SUPPLY_VOLTAGE_PATTERN = "Phoenix6/*/SupplyVoltage"
MOTOR_VOLTAGE_PATTERN = "Phoenix6/*/MotorVoltage"
DEVICE_TEMP_PATTERN = "Phoenix6/*/DeviceTemp"

# RobotEnable topic names to try (Driver Station and common variants)
ROBOT_ENABLE_TOPICS = ("DS:enabled", "/Robot/RobotEnable", "RobotEnable")

# Default max gap (seconds) between enabled ranges to consider logs "reasonably close"
DEFAULT_ENABLE_TOLERANCE_S = 60.0

# Default config filename (searched in cwd, then script dir)
DEFAULT_CONFIG_NAME = "analyze_power.toml"


def _normalize_device_ref(ref: str) -> str:
    """Extract device name from 'TalonFX1' or 'Phoenix6/TalonFX1'."""
    ref = ref.strip()
    if "/" in ref:
        return ref.split("/")[-1]
    return ref


def load_config(config_path: Path | None) -> dict:
    """
    Load config from path. If None, search analyze_power.toml in cwd then script dir.
    Returns dict with keys: groups, include_ungrouped, enable_tolerance, robot_enable_topic.
    groups: dict[str, list[str]] - group_name -> list of device refs
    """
    defaults = {
        "groups": {},
        "include_ungrouped": True,
        "enable_tolerance": DEFAULT_ENABLE_TOLERANCE_S,
        "robot_enable_topic": ROBOT_ENABLE_TOPICS[0],
    }
    if config_path is None:
        for base in [Path.cwd(), Path(__file__).resolve().parent]:
            candidate = base / DEFAULT_CONFIG_NAME
            if candidate.exists():
                config_path = candidate
                break
    if config_path is None or not config_path.exists():
        return defaults

    with open(config_path, "rb") as f:
        raw = tomllib.load(f)

    groups_raw = raw.get("groups", {})
    include_ungrouped = groups_raw.get(
        "include_ungrouped", raw.get("include_ungrouped", defaults["include_ungrouped"])
    )
    groups = {}
    for name, refs in groups_raw.items():
        if name == "include_ungrouped":
            continue
        if isinstance(refs, list):
            groups[name] = [
                _normalize_device_ref(r) for r in refs if isinstance(r, str)
            ]
        elif isinstance(refs, str):
            groups[name] = [_normalize_device_ref(refs)]

    return {
        "groups": groups,
        "include_ungrouped": bool(include_ungrouped)
        if include_ungrouped is not None
        else defaults["include_ungrouped"],
        "enable_tolerance": float(
            raw.get("enable_tolerance", defaults["enable_tolerance"])
        ),
        "robot_enable_topic": str(
            raw.get("robot_enable_topic", defaults["robot_enable_topic"])
        ),
    }


def build_device_to_group(
    available_devices: set[str],
    config_groups: dict[str, list[str]],
    include_ungrouped: bool,
) -> dict[str, str]:
    """Map each device to its group name. Ungrouped devices go to 'Ungrouped' or are excluded."""
    device_to_group: dict[str, str] = {}
    used_devices: set[str] = set()

    for group_name, refs in config_groups.items():
        for ref in refs:
            # Support fnmatch for flexible matching
            matched = [
                d for d in available_devices if fnmatch.fnmatch(d, ref) or d == ref
            ]
            for d in matched:
                device_to_group[d] = group_name
                used_devices.add(d)

    if include_ungrouped:
        for d in available_devices:
            if d not in device_to_group:
                device_to_group[d] = "Ungrouped"

    return device_to_group


def match_topic(name: str, pattern: str) -> bool:
    """Check if topic name matches pattern (Phoenix6/*/SupplyCurrent etc)."""
    return fnmatch.fnmatch(name, pattern)


def get_enabled_time_range(wpilog_path: str) -> tuple[int, int] | None:
    """
    Find (t_start_us, t_end_us) when robot is enabled.
    Returns None if no RobotEnable topic found.
    """
    reader = DataLogReader(wpilog_path)
    if not reader.isValid():
        return None

    entries: dict[int, tuple[str, str]] = {}
    enable_entry_id: int | None = None

    for record in reader:
        if record.isControl() and record.isStart():
            start_data = record.getStartData()
            entries[start_data.entry] = (start_data.name, start_data.type)
            if start_data.name in ROBOT_ENABLE_TOPICS and start_data.type == "boolean":
                enable_entry_id = start_data.entry

    if enable_entry_id is None:
        return None

    # Second pass: collect (ts, enabled) for the enable entry
    reader = DataLogReader(wpilog_path)
    enabled_pts: list[tuple[int, bool]] = []
    for record in reader:
        if record.isControl():
            continue
        if record.getEntry() != enable_entry_id:
            continue
        try:
            enabled_pts.append((record.getTimestamp(), record.getBoolean()))
        except (TypeError, ValueError):
            continue

    if not enabled_pts:
        return None

    first_enabled = next((ts for ts, v in enabled_pts if v), None)
    if first_enabled is None:
        return None

    last_enabled = max(ts for ts, v in enabled_pts if v)
    return (first_enabled, last_enabled)


def parse_continuation_name(path: Path) -> tuple[str, int]:
    """
    Parse filename for continuation pattern: base.wpilog (seq=1), base.2.wpilog (seq=2).
    Returns (base_name, sequence_number).
    """
    stem = path.stem  # e.g. "foo.2" for foo.2.wpilog
    m = re.search(r"\.(\d+)$", stem)
    if m:
        base = stem[: -len(m.group(1)) - 1]  # strip .N
        return (base, int(m.group(1)))
    return (stem, 1)


def offset_signals(
    signals: dict[str, dict[str, list[tuple[int, float]]]],
    offset_us: int,
) -> dict[str, dict[str, list[tuple[int, float]]]]:
    """Add offset_us to all timestamps in signals."""
    result = {}
    for category, topics in signals.items():
        result[category] = {
            name: [(t + offset_us, v) for t, v in pts] for name, pts in topics.items()
        }
    return result


def stitch_continuations(
    file_paths: list[Path],
) -> tuple[dict, tuple[int, int], list[tuple[Path, tuple[int, int] | None]]]:
    """
    Stitch continuation files (base.wpilog, base.2.wpilog, ...) into one dataset.
    Later files' timestamps are offset so they append after earlier files.
    Returns (stitched_signals, combined_time_range, file_metadata_for_logging).
    """
    if not file_paths:
        return (
            {
                "supply_current": {},
                "stator_current": {},
                "supply_voltage": {},
                "motor_voltage": {},
                "device_temp": {},
            },
            (0, 0),
            [],
        )

    file_paths = sorted(
        file_paths,
        key=lambda p: (parse_continuation_name(p)[0], parse_continuation_name(p)[1]),
    )

    merged_signals: dict[str, dict[str, list[tuple[int, float]]]] = {
        "supply_current": {},
        "stator_current": {},
        "supply_voltage": {},
        "motor_voltage": {},
        "device_temp": {},
    }
    combined_start: int | None = None
    combined_end: int | None = None
    metadata: list[tuple[Path, tuple[int, int] | None]] = []
    prev_end_us: int | None = None

    for path in file_paths:
        time_range = get_enabled_time_range(str(path))
        signals = load_phoenix6_signals(str(path), time_range)
        metadata.append((path, time_range))

        if time_range:
            t_start, t_end = time_range
            # Offset so this file continues after the previous
            offset_us = (prev_end_us - t_start) if prev_end_us is not None else 0
            prev_end_us = (prev_end_us or t_start) + (t_end - t_start)
        else:
            all_ts = []
            for topics in signals.values():
                for pts in topics.values():
                    all_ts.extend(t for t, _ in pts)
            if all_ts:
                t_min, t_max = min(all_ts), max(all_ts)
                offset_us = (prev_end_us - t_min) if prev_end_us is not None else 0
                prev_end_us = (prev_end_us or t_min) + (t_max - t_min)
            else:
                offset_us = prev_end_us or 0

        signals_offset = offset_signals(signals, offset_us)
        if combined_start is None and time_range:
            combined_start = time_range[0] + offset_us
        elif combined_start is None:
            all_ts = []
            for topics in signals_offset.values():
                for pts in topics.values():
                    all_ts.extend(t for t, _ in pts)
            if all_ts:
                combined_start = min(all_ts)
        if prev_end_us is not None:
            combined_end = prev_end_us

        # Merge signals_offset into merged_signals (concat and sort per topic)
        for category in merged_signals:
            for name, pts in signals_offset.get(category, {}).items():
                if name not in merged_signals[category]:
                    merged_signals[category][name] = []
                merged_signals[category][name].extend(pts)

    # Sort and deduplicate each topic by timestamp
    for category in merged_signals:
        for name in merged_signals[category]:
            by_ts: dict[int, float] = {}
            for t, v in merged_signals[category][name]:
                by_ts[t] = v
            merged_signals[category][name] = sorted(by_ts.items())

    time_range = (combined_start or 0, combined_end or 0)
    return (merged_signals, time_range, metadata)


def discover_wpilog_paths(path: Path) -> list[tuple[list[Path], str]]:
    """
    Resolve path to a list of (file_list, display_name) for processing.
    - If path is a file: [(path,), path.name]
    - If path is a directory: find all .wpilog, group by continuation base,
      return [(stitched_files, base_name), ...] for each base.
    """
    if path.is_file():
        return [([path], path.stem)]

    if not path.is_dir():
        return []

    # Collect all .wpilog files (exclude macOS resource forks and hidden)
    wpilogs = sorted(p for p in path.glob("*.wpilog") if not p.name.startswith("._"))
    if not wpilogs:
        return []

    # Group by base name (for continuation stitching)
    groups: dict[str, list[Path]] = {}
    for p in wpilogs:
        base, _ = parse_continuation_name(p)
        if base not in groups:
            groups[base] = []
        groups[base].append(p)

    # Sort each group by sequence number
    for base in groups:
        groups[base] = sorted(groups[base], key=lambda p: parse_continuation_name(p)[1])

    return [(files, base) for base, files in sorted(groups.items())]


def filter_signals_to_range(
    signals: dict[str, dict[str, list[tuple[int, float]]]],
    t_start_us: int,
    t_end_us: int,
) -> dict[str, dict[str, list[tuple[int, float]]]]:
    """Filter all signal data to timestamps within [t_start_us, t_end_us]."""
    filtered = {}
    for category, topics in signals.items():
        filtered[category] = {}
        for name, pts in topics.items():
            filtered[category][name] = [
                (t, v) for t, v in pts if t_start_us <= t <= t_end_us
            ]
    return filtered


def check_enabled_ranges_close(
    ranges: list[tuple[int, int]],
    tolerance_s: float = DEFAULT_ENABLE_TOLERANCE_S,
) -> bool:
    """
    Return True if all enabled ranges overlap or have gaps <= tolerance_s.
    Ranges are (t_start_us, t_end_us).
    """
    if len(ranges) <= 1:
        return True
    tolerance_us = int(tolerance_s * 1e6)
    # All ranges must overlap: latest start <= earliest end
    if max(r[0] for r in ranges) <= min(r[1] for r in ranges):
        return True
    # Or gaps between consecutive (sorted by start) ranges must be <= tolerance
    sorted_r = sorted(ranges, key=lambda r: r[0])
    for i in range(1, len(sorted_r)):
        gap = sorted_r[i][0] - sorted_r[i - 1][1]
        if gap > tolerance_us:
            return False
    return True


def merge_signals(
    file_signals: list[tuple[dict, tuple[int, int] | None]],
) -> dict:
    """
    Merge signals from multiple files into one dataset.
    Each file_signals item is (signals_dict, time_range).
    Timestamps are normalized to a common base (min of all t_starts).
    For duplicate topic+timestamp, last value wins.
    """
    if not file_signals:
        return {
            "supply_current": {},
            "stator_current": {},
            "supply_voltage": {},
            "motor_voltage": {},
            "device_temp": {},
        }

    # Find common time base: min of all first-enabled timestamps
    t_base_us: int | None = None
    for signals, time_range in file_signals:
        if time_range:
            t_start = time_range[0]
            if t_base_us is None or t_start < t_base_us:
                t_base_us = t_start
        else:
            # No enable filter - use min timestamp from data
            all_ts = []
            for topics in signals.values():
                for pts in topics.values():
                    all_ts.extend(t for t, _ in pts)
            if all_ts:
                t_min = min(all_ts)
                if t_base_us is None or t_min < t_base_us:
                    t_base_us = t_min

    if t_base_us is None:
        t_base_us = 0

    merged: dict[str, dict[str, list[tuple[int, float]]]] = {
        "supply_current": {},
        "stator_current": {},
        "supply_voltage": {},
        "motor_voltage": {},
        "device_temp": {},
    }

    for signals, _ in file_signals:
        for category in merged:
            for name, pts in signals.get(category, {}).items():
                normalized = [(t - t_base_us, v) for t, v in pts]
                if name not in merged[category]:
                    merged[category][name] = []
                merged[category][name].extend(normalized)

    # Sort and deduplicate by timestamp (keep last value)
    for category in merged:
        for name in merged[category]:
            pts = merged[category][name]
            by_ts: dict[int, float] = {}
            for t, v in pts:
                by_ts[t] = v
            merged[category][name] = sorted(by_ts.items())

    return merged


def load_phoenix6_signals(
    wpilog_path: str,
    time_range: tuple[int, int] | None = None,
) -> dict:
    """
    Read wpilog and extract Phoenix6 current/voltage signals.
    Returns dict with keys: supply_current, stator_current, supply_voltage, motor_voltage, device_temp
    Each value is a dict: {topic_name: [(timestamp_us, value), ...]}
    If time_range (t_start_us, t_end_us) is given, only data within that range is kept.
    """
    reader = DataLogReader(wpilog_path)
    if not reader.isValid():
        raise ValueError(f"Invalid or corrupted wpilog: {wpilog_path}")

    # entry_id -> (name, type)
    entries: dict[int, tuple[str, str]] = {}
    # entry_id -> list of (timestamp_us, value)
    data: dict[int, list[tuple[int, float]]] = defaultdict(list)

    for record in reader:
        if record.isControl():
            if record.isStart():
                start_data = record.getStartData()
                entries[start_data.entry] = (start_data.name, start_data.type)
            continue

        entry_id = record.getEntry()
        if entry_id not in entries:
            continue

        name, dtype = entries[entry_id]
        ts = record.getTimestamp()

        try:
            if dtype == "double":
                val = record.getDouble()
            elif dtype == "float":
                val = record.getFloat()
            elif dtype == "int64":
                val = float(record.getInteger())
            else:
                continue
        except (TypeError, ValueError):
            continue

        data[entry_id].append((ts, val))

    # Group by signal type
    result = {
        "supply_current": {},
        "stator_current": {},
        "supply_voltage": {},
        "motor_voltage": {},
        "device_temp": {},
    }

    for entry_id, (name, _) in entries.items():
        if not data[entry_id]:
            continue
        if match_topic(name, SUPPLY_CURRENT_PATTERN):
            result["supply_current"][name] = data[entry_id]
        elif match_topic(name, STATOR_CURRENT_PATTERN):
            result["stator_current"][name] = data[entry_id]
        elif match_topic(name, SUPPLY_VOLTAGE_PATTERN):
            result["supply_voltage"][name] = data[entry_id]
        elif match_topic(name, MOTOR_VOLTAGE_PATTERN):
            result["motor_voltage"][name] = data[entry_id]
        elif match_topic(name, DEVICE_TEMP_PATTERN):
            result["device_temp"][name] = data[entry_id]

    if time_range is not None:
        result = filter_signals_to_range(result, time_range[0], time_range[1])

    return result


def _device(topic: str) -> str:
    """Extract device name from Phoenix6/DeviceName/Signal topic."""
    parts = topic.split("/")
    return parts[1] if len(parts) >= 2 else topic


def supply_aggregation(
    signals: dict,
    device_to_group: dict[str, str] | None = None,
) -> (
    tuple[
        np.ndarray,
        dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
        dict[str, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]],
    ]
    | None
):
    """
    Supply: compute power per device, then aggregate by group.
    Returns (time_s, per_group, per_device_by_group).
    per_group: group_name -> (I, P, integrated)
    per_device_by_group: group_name -> device_name -> (I, P, integrated)
    """
    supply_current = signals["supply_current"]
    supply_voltage = signals["supply_voltage"]
    if not supply_current or not supply_voltage:
        return None

    devices = set(_device(t) for t in supply_current) & set(
        _device(t) for t in supply_voltage
    )
    if not devices:
        return None

    if device_to_group:
        devices = {d for d in devices if d in device_to_group}
        if not devices:
            return None
    else:
        device_to_group = {d: d for d in devices}

    all_ts = set()
    for pts in supply_current.values():
        for t, _ in pts:
            all_ts.add(t)
    for pts in supply_voltage.values():
        for t, _ in pts:
            all_ts.add(t)

    time_us = np.array(sorted(all_ts))
    time_s = (time_us - time_us.min()) / 1e6

    def interp(pts: list[tuple[int, float]]) -> np.ndarray:
        if not pts:
            return np.zeros_like(time_us)
        arr = np.array(pts)
        idx = np.searchsorted(arr[:, 0], time_us, side="right") - 1
        idx = np.clip(idx, 0, len(arr) - 1)
        return arr[idx, 1]

    dt = np.diff(time_s, prepend=time_s[0])
    per_device: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    for d in sorted(devices):
        c_topic = next(t for t in supply_current if _device(t) == d)
        v_topic = next(t for t in supply_voltage if _device(t) == d)
        I = interp(supply_current[c_topic])
        V = interp(supply_voltage[v_topic])
        P = I * V
        integrated = np.cumsum(P * dt)
        per_device[d] = (I, P, integrated)

    # Aggregate by group
    per_group: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    per_device_by_group: dict[
        str, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]
    ] = {}

    for group_name in sorted(set(device_to_group.values())):
        group_devices = [
            d for d, g in device_to_group.items() if g == group_name and d in per_device
        ]
        if not group_devices:
            continue
        gI = np.sum(np.stack([per_device[d][0] for d in group_devices]), axis=0)
        gP = np.sum(np.stack([per_device[d][1] for d in group_devices]), axis=0)
        gE = np.cumsum(gP * dt)
        per_group[group_name] = (gI, gP, gE)
        per_device_by_group[group_name] = {d: per_device[d] for d in group_devices}

    return time_s, per_group, per_device_by_group


def stator_aggregation(
    signals: dict,
    device_to_group: dict[str, str] | None = None,
) -> (
    tuple[
        np.ndarray,
        dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
        dict[str, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]],
    ]
    | None
):
    """Stator: compute power per device (StatorCurrent × abs(MotorVoltage)), then aggregate by group. Returns (time_s, per_group, per_device_by_group)."""
    stator_current = signals["stator_current"]
    motor_voltage = signals["motor_voltage"]
    if not stator_current or not motor_voltage:
        return None

    devices = set(_device(t) for t in stator_current) & set(
        _device(t) for t in motor_voltage
    )
    if not devices:
        return None

    if device_to_group:
        devices = {d for d in devices if d in device_to_group}
        if not devices:
            return None
    else:
        device_to_group = {d: d for d in devices}

    all_ts = set()
    for pts in stator_current.values():
        for ts, _ in pts:
            all_ts.add(ts)
    for pts in motor_voltage.values():
        for ts, _ in pts:
            all_ts.add(ts)

    time_us = np.array(sorted(all_ts))
    time_s = (time_us - time_us.min()) / 1e6

    def interp(pts: list[tuple[int, float]]) -> np.ndarray:
        if not pts:
            return np.zeros_like(time_us)
        arr = np.array(pts)
        idx = np.searchsorted(arr[:, 0], time_us, side="right") - 1
        idx = np.clip(idx, 0, len(arr) - 1)
        return arr[idx, 1]

    dt = np.diff(time_s, prepend=time_s[0])
    per_device: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    for d in sorted(devices):
        c_topic = next(t for t in stator_current if _device(t) == d)
        v_topic = next(t for t in motor_voltage if _device(t) == d)
        I = interp(stator_current[c_topic])
        V = interp(motor_voltage[v_topic])
        P = I * np.abs(V)
        integrated = np.cumsum(P * dt)
        per_device[d] = (I, P, integrated)

    per_group: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    per_device_by_group: dict[
        str, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]
    ] = {}

    for group_name in sorted(set(device_to_group.values())):
        group_devices = [
            d for d, g in device_to_group.items() if g == group_name and d in per_device
        ]
        if not group_devices:
            continue
        gI = np.sum(np.stack([per_device[d][0] for d in group_devices]), axis=0)
        gP = np.sum(np.stack([per_device[d][1] for d in group_devices]), axis=0)
        gE = np.cumsum(gP * dt)
        per_group[group_name] = (gI, gP, gE)
        per_device_by_group[group_name] = {d: per_device[d] for d in group_devices}

    return time_s, per_group, per_device_by_group


def temperature_aggregation(
    signals: dict,
    device_to_group: dict[str, str] | None = None,
) -> (
    tuple[
        np.ndarray,
        dict[str, np.ndarray],
        dict[str, dict[str, np.ndarray]],
    ]
    | None
):
    """
    Device temperature: interpolate per device, compute average per group, return per-device by group.
    Returns (time_s, per_group_avg, per_device_by_group).
    per_group_avg: group_name -> temp array (average of devices in group at each time)
    per_device_by_group: group_name -> device_name -> temp array
    """
    device_temp = signals.get("device_temp", {})
    if not device_temp:
        return None

    devices = set(_device(t) for t in device_temp)
    if not devices:
        return None

    if device_to_group:
        devices = {d for d in devices if d in device_to_group}
        if not devices:
            return None
    else:
        device_to_group = {d: d for d in devices}

    all_ts = set()
    for pts in device_temp.values():
        for t, _ in pts:
            all_ts.add(t)

    time_us = np.array(sorted(all_ts))
    time_s = (time_us - time_us.min()) / 1e6

    def interp(pts: list[tuple[int, float]]) -> np.ndarray:
        if not pts:
            return np.zeros_like(time_us)
        arr = np.array(pts)
        idx = np.searchsorted(arr[:, 0], time_us, side="right") - 1
        idx = np.clip(idx, 0, len(arr) - 1)
        return arr[idx, 1]

    per_device: dict[str, np.ndarray] = {}
    for d in sorted(devices):
        t_topic = next(t for t in device_temp if _device(t) == d)
        per_device[d] = interp(device_temp[t_topic])

    per_group_avg: dict[str, np.ndarray] = {}
    per_device_by_group: dict[str, dict[str, np.ndarray]] = {}

    for group_name in sorted(set(device_to_group.values())):
        group_devices = [
            d for d, g in device_to_group.items() if g == group_name and d in per_device
        ]
        if not group_devices:
            continue
        avg_temp = np.mean([per_device[d] for d in group_devices], axis=0)
        per_group_avg[group_name] = avg_temp
        per_device_by_group[group_name] = {d: per_device[d] for d in group_devices}

    return time_s, per_group_avg, per_device_by_group


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze Phoenix6 power use and current draw from WPILog files"
    )
    parser.add_argument(
        "path",
        type=Path,
        help="Path to a single .wpilog file or a folder containing .wpilog files. "
        "Continuations (base.2.wpilog, base.3.wpilog, ...) are stitched in sequence.",
    )
    parser.add_argument("-o", "--output", type=Path, help="Save plot to file")
    parser.add_argument(
        "--no-plot", action="store_true", help="Only print summary, no plot"
    )
    parser.add_argument(
        "--enable-tolerance",
        type=float,
        default=None,
        metavar="SEC",
        help=f"Max gap (seconds) between enabled ranges (default: {DEFAULT_ENABLE_TOLERANCE_S} or from config)",
    )
    parser.add_argument(
        "-c",
        "--config",
        type=Path,
        default=None,
        help=f"Config file for device groups (default: {DEFAULT_CONFIG_NAME} in cwd or script dir)",
    )
    parser.add_argument(
        "--wattage",
        action="store_true",
        help="Plot supply wattage (W) at each timestep instead of integrated energy; requires --group.",
    )
    parser.add_argument(
        "--group",
        type=str,
        default=None,
        metavar="NAME",
        help="Single group name from config (required with --wattage).",
    )
    args = parser.parse_args()

    if args.wattage and not args.group:
        print("Error: --wattage requires --group NAME", file=sys.stderr)
        sys.exit(1)
    if args.group and not args.wattage:
        print("Error: --group is only valid with --wattage", file=sys.stderr)
        sys.exit(1)

    if not args.path.exists():
        print(f"Error: path not found: {args.path}", file=sys.stderr)
        sys.exit(1)

    config = load_config(args.config)
    enable_tolerance = (
        args.enable_tolerance
        if args.enable_tolerance is not None
        else config["enable_tolerance"]
    )

    # Discover files: single file or folder with optional continuations
    path_groups = discover_wpilog_paths(args.path)
    if not path_groups:
        print(f"Error: no .wpilog files found in {args.path}", file=sys.stderr)
        sys.exit(1)

    # Load/stitch each group into (label, signals, time_range)
    file_data: list[tuple[str, dict, tuple[int, int] | None]] = []
    for file_list, display_name in path_groups:
        if len(file_list) == 1:
            path = file_list[0]
            time_range = get_enabled_time_range(str(path))
            signals = load_phoenix6_signals(str(path), time_range)
            label = path.name
            file_data.append((label, signals, time_range))
        else:
            signals, time_range, metadata = stitch_continuations(file_list)
            label = f"{display_name} ({len(file_list)} files stitched)"
            file_data.append((label, signals, time_range))

    # When merging multiple groups, require all to have RobotEnable and ranges to be close
    if len(path_groups) >= 2:
        missing = [label for label, _, tr in file_data if not tr or tr[1] <= tr[0]]
        if missing:
            print(
                f"Error: when merging multiple logs, all must have RobotEnable. Missing in: {', '.join(missing)}",
                file=sys.stderr,
            )
            sys.exit(1)
        ranges = [tr for _, _, tr in file_data if tr and tr != (0, 0)]
        if len(ranges) >= 2 and not check_enabled_ranges_close(
            ranges, enable_tolerance
        ):
            print(
                f"Error: RobotEnable ranges are not reasonably close (tolerance: {enable_tolerance}s). "
                "Logs may be from different matches.",
                file=sys.stderr,
            )
            for label, _, tr in file_data:
                if tr:
                    print(
                        f"  {label}: {tr[0] / 1e6:.1f}s - {tr[1] / 1e6:.1f}s",
                        file=sys.stderr,
                    )
            sys.exit(1)

    # Merge signals from all groups
    to_merge = [(sig, tr) for _, sig, tr in file_data]
    signals = merge_signals(to_merge)

    if len(path_groups) > 1:
        print(f"Merged {len(path_groups)} log groups")
    for label, _, tr in file_data:
        if tr and tr != (0, 0):
            print(f"  {label}: enabled {tr[0] / 1e6:.1f}s - {tr[1] / 1e6:.1f}s")
        else:
            print(f"  {label}: no RobotEnable, full log")

    n_supply = len(signals["supply_current"])
    n_stator = len(signals["stator_current"])
    n_sv = len(signals["supply_voltage"])
    n_mv = len(signals["motor_voltage"])

    print(
        f"Found {n_supply} SupplyCurrent, {n_stator} StatorCurrent, {n_sv} SupplyVoltage, {n_mv} MotorVoltage topics"
    )

    if n_supply == 0 and n_stator == 0:
        print(
            "No Phoenix6 current topics found. Ensure the log contains Phoenix6/*/SupplyCurrent or StatorCurrent.",
            file=sys.stderr,
        )
        sys.exit(1)

    # Build device-to-group mapping when config has groups
    device_to_group: dict[str, str] | None = None
    if config["groups"]:
        supply_devices = set(_device(t) for t in signals["supply_current"]) & set(
            _device(t) for t in signals["supply_voltage"]
        )
        stator_devices = set(_device(t) for t in signals["stator_current"]) & set(
            _device(t) for t in signals["motor_voltage"]
        )
        temp_devices = set(_device(t) for t in signals.get("device_temp", {}))
        all_devices = supply_devices | stator_devices | temp_devices
        device_to_group = build_device_to_group(
            all_devices,
            config["groups"],
            config["include_ungrouped"],
        )
        if device_to_group:
            print(f"Using {len(config['groups'])} groups from config")

    supply_result = supply_aggregation(signals, device_to_group)
    stator_result = stator_aggregation(signals, device_to_group)
    temp_result = temperature_aggregation(signals, device_to_group)

    t_sup = per_group_sup = per_dev_sup = None
    t_sta = per_group_sta = per_dev_sta = None
    t_temp = per_group_temp = per_dev_temp = None
    if supply_result:
        t_sup, per_group_sup, per_dev_sup = supply_result
    if stator_result:
        t_sta, per_group_sta, per_dev_sta = stator_result
    if temp_result:
        t_temp, per_group_temp, per_dev_temp = temp_result

    # Report per-group current stats: average, 90th percentile, max (supply and stator)
    if per_group_sup:
        for group_name in sorted(per_group_sup):
            current = per_group_sup[group_name][0]
            avg = float(np.mean(current))
            p90 = float(np.percentile(current, 90))
            mx = float(np.max(current))
            print(
                f"{group_name} (supply): avg {avg:.1f} A, 90% {p90:.1f} A, max {mx:.1f} A"
            )
    if per_group_sta:
        for group_name in sorted(per_group_sta):
            current = per_group_sta[group_name][0]
            avg = float(np.mean(current))
            p90 = float(np.percentile(current, 90))
            mx = float(np.max(current))
            print(
                f"{group_name} (stator): avg {avg:.1f} A, 90% {p90:.1f} A, max {mx:.1f} A"
            )

    if args.no_plot:
        return

    plt = _get_plt()
    if plt is None:
        print(
            "Warning: matplotlib not available, skipping plot. Install with: pip install matplotlib",
            file=sys.stderr,
        )
        return

    if args.wattage:
        if not config.get("groups"):
            print(
                "Error: --wattage requires a config file with [groups].",
                file=sys.stderr,
            )
            sys.exit(1)
        if args.group not in config["groups"]:
            valid = ", ".join(sorted(config["groups"]))
            print(
                f"Error: unknown group {args.group!r}; valid: {valid}", file=sys.stderr
            )
            sys.exit(1)
        if device_to_group is None:
            print(
                "Error: --wattage requires device groups from config.", file=sys.stderr
            )
            sys.exit(1)
        if not supply_result or args.group not in supply_result[1]:
            print(
                f"Error: no supply current/voltage data for group {args.group!r} "
                "(need overlapping SupplyCurrent and SupplyVoltage for devices in this group).",
                file=sys.stderr,
            )
            sys.exit(1)

        t_w, per_group_sup_w, per_dev_sup_w = supply_result
        _, gP, _ = per_group_sup_w[args.group]
        fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
        axes[0].plot(t_w, gP, color="C0")
        axes[0].set_ylabel("Power (W)")
        axes[0].set_title(f"{args.group}: Total supply power (all motors)")
        axes[0].grid(True, alpha=0.3)

        for dev_name, (_, P, _) in sorted(per_dev_sup_w[args.group].items()):
            axes[1].plot(t_w, P, label=dev_name)
        axes[1].set_ylabel("Power (W)")
        axes[1].set_xlabel("Time (s)")
        axes[1].set_title(f"{args.group}: Supply power per motor")
        axes[1].legend(loc="upper left", fontsize=8)
        axes[1].grid(True, alpha=0.3)

        first_name = path_groups[0][1] if path_groups else "unknown"
        title = (
            f"Supply wattage: {args.group} — {first_name}"
            if len(path_groups) == 1
            else f"Supply wattage: {args.group} — {len(path_groups)} log groups merged"
        )
        fig.suptitle(title, fontsize=12)
        plt.tight_layout()

        out_path = args.output or Path.cwd() / f"{first_name}_wattage.png"
        plt.savefig(out_path, dpi=150)
        print(f"Plot saved to {out_path}")
        return

    # Layout: row 0 = aggregate (supply, stator, temp avg); rows 1+ = per-group (supply, stator, temp per motor)
    n_groups = max(
        len(per_group_sup or {}),
        len(per_group_sta or {}),
        len(per_group_temp or {}),
    )
    n_rows = 1 + max(n_groups, 1)
    fig, axes = plt.subplots(n_rows, 3, figsize=(16, 4 + 2.5 * n_groups), sharex="col")

    # Row 0: Aggregate integrated power (supply, stator) and average temperature per group
    if per_group_sup and t_sup is not None:
        for group_name, (_, _, gE) in per_group_sup.items():
            axes[0, 0].plot(t_sup, gE, label=group_name)
        axes[0, 0].set_ylabel("Integrated energy (J)")
        axes[0, 0].set_xlabel("Time (s)")
        axes[0, 0].set_title("Supply: Integrated Power by Group")
        axes[0, 0].legend(loc="upper left", fontsize=8)
        axes[0, 0].grid(True, alpha=0.3)
    else:
        axes[0, 0].text(0.5, 0.5, "No supply data", ha="center", va="center")

    if per_group_sta and t_sta is not None:
        for group_name, (_, _, gE) in per_group_sta.items():
            axes[0, 1].plot(t_sta, gE, label=group_name)
        axes[0, 1].set_ylabel("Integrated energy (J)")
        axes[0, 1].set_xlabel("Time (s)")
        axes[0, 1].set_title("Stator: Integrated Power by Group")
        axes[0, 1].legend(loc="upper left", fontsize=8)
        axes[0, 1].grid(True, alpha=0.3)
    else:
        axes[0, 1].text(0.5, 0.5, "No stator data", ha="center", va="center")

    if per_group_temp and t_temp is not None:
        for group_name, avg_temp in per_group_temp.items():
            axes[0, 2].plot(t_temp, avg_temp, label=group_name)
        axes[0, 2].set_ylabel("Temperature (°C)")
        axes[0, 2].set_xlabel("Time (s)")
        axes[0, 2].set_title("Device Temperature: Avg per Group")
        axes[0, 2].legend(loc="upper left", fontsize=8)
        axes[0, 2].grid(True, alpha=0.3)
    else:
        axes[0, 2].text(0.5, 0.5, "No temperature data", ha="center", va="center")

    # Rows 1+: Per-group integrated power per motor and per-device temperature
    common_groups = sorted(
        (
            set(per_group_sup or {})
            | set(per_group_sta or {})
            | set(per_group_temp or {})
        )
    )
    for row, group_name in enumerate(common_groups, start=1):
        if row >= n_rows:
            break
        if per_dev_sup and group_name in per_dev_sup:
            for dev_name, (_, _, gE) in per_dev_sup[group_name].items():
                axes[row, 0].plot(t_sup, gE, label=dev_name)
            axes[row, 0].set_ylabel("Integrated energy (J)")
            axes[row, 0].set_xlabel("Time (s)")
            axes[row, 0].set_title(f"{group_name}: Supply per motor")
            axes[row, 0].legend(loc="upper left", fontsize=8)
            axes[row, 0].grid(True, alpha=0.3)
        else:
            axes[row, 0].text(
                0.5, 0.5, f"No supply: {group_name}", ha="center", va="center"
            )
        if per_dev_sta and group_name in per_dev_sta:
            for dev_name, (_, _, gE) in per_dev_sta[group_name].items():
                axes[row, 1].plot(t_sta, gE, label=dev_name)
            axes[row, 1].set_ylabel("Integrated energy (J)")
            axes[row, 1].set_xlabel("Time (s)")
            axes[row, 1].set_title(f"{group_name}: Stator per motor")
            axes[row, 1].legend(loc="upper left", fontsize=8)
            axes[row, 1].grid(True, alpha=0.3)
        else:
            axes[row, 1].text(
                0.5, 0.5, f"No stator: {group_name}", ha="center", va="center"
            )
        if per_dev_temp and group_name in per_dev_temp:
            for dev_name, temp_arr in per_dev_temp[group_name].items():
                axes[row, 2].plot(t_temp, temp_arr, label=dev_name)
            axes[row, 2].set_ylabel("Temperature (°C)")
            axes[row, 2].set_xlabel("Time (s)")
            axes[row, 2].set_title(f"{group_name}: Device Temperature")
            axes[row, 2].legend(loc="upper left", fontsize=8)
            axes[row, 2].grid(True, alpha=0.3)
        else:
            axes[row, 2].text(
                0.5, 0.5, f"No temp: {group_name}", ha="center", va="center"
            )

    # Hide unused rows
    for row in range(len(common_groups) + 1, n_rows):
        axes[row, 0].set_visible(False)
        axes[row, 1].set_visible(False)
        axes[row, 2].set_visible(False)

    first_name = path_groups[0][1] if path_groups else "unknown"
    title = (
        f"Power Analysis: {first_name}"
        if len(path_groups) == 1
        else f"Power Analysis: {len(path_groups)} log groups merged"
    )
    fig.suptitle(title, fontsize=12)
    plt.tight_layout()

    out_path = args.output or Path.cwd() / f"{first_name}_power.png"
    plt.savefig(out_path, dpi=150)
    print(f"Plot saved to {out_path}")


if __name__ == "__main__":
    main()
