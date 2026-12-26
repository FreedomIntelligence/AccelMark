"""Enflame GCU platform support via efsmi; no CUDA dependency."""
from __future__ import annotations

import re
import subprocess

ID = "enflame"
DISPLAY_NAME = "Enflame GCU"
VENDOR_LABEL = "Enflame"
PRIORITY = 35

_HEADER = re.compile(r"^\s*\|\s*(\d+)\s+(Enflame\s+[^|]+?)\s*\|\s*([^|]+?)\s*\|\s*([^|]+)", re.I)
_METRICS = re.compile(r"^\s*\|[^|]*?([\d.]+)\s*W\s*/\s*[\d.]+\s*W\s*\|\s*(\d+)\s*MiB\b", re.I)
_DRIVER = re.compile(r"Driver\s+Ver:\s*([\w.\-]+)", re.I)
_EFSMI = re.compile(r"EFSMI:\s*([\w.\-]+)", re.I)

def _read_efsmi() -> str:
    try:
        return subprocess.run(["efsmi"], capture_output=True, text=True,
                              timeout=10, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return ""

def _parse_efsmi(raw: str) -> tuple[list[dict], list[float]]:
    driver = _DRIVER.search(raw)
    devices, powers = [], []
    current = None
    for line in raw.splitlines():
        match = _HEADER.match(line)
        if match:
            index, name, firmware, _bus = match.groups()
            current = {
                "index": int(index), "name": name.strip(), "vendor": VENDOR_LABEL,
                "memory_gb": None,
                "driver_version": driver.group(1) if driver else None,
                "firmware_version": firmware.strip(),
                "supports_bf16": True if "s60" in name.lower() else None,
            }
            devices.append(current)
            continue
        metrics = _METRICS.match(line)
        if metrics and current is not None:
            power, memory = metrics.groups()
            current["memory_gb"] = round(int(memory) / 1024, 2)
            powers.append(float(power))
            current = None
    return devices, powers

def collect() -> list[dict]:
    return _parse_efsmi(_read_efsmi())[0]

def detect_runtime_version() -> str | None:
    from importlib.metadata import PackageNotFoundError, version
    versions = []
    for name in ("torch-gcu", "vllm-gcu"):
        try:
            versions.append(f"{name} {version(name)}")
        except PackageNotFoundError:
            pass
    match = _EFSMI.search(_read_efsmi())
    if match:
        versions.append(f"EFSMI {match.group(1)}")
    return "; ".join(versions) or None

def sample_power_watts() -> float | None:
    devices, powers = _parse_efsmi(_read_efsmi())
    return sum(powers) if devices and len(powers) == len(devices) else None

def diagnostics(env: dict, accelerators: list[dict]) -> list[str]:
    if not accelerators:
        return ["No Enflame accelerator found by efsmi."]
    if any(a.get("memory_gb") is None for a in accelerators):
        return ["efsmi reported a device but its memory row could not be parsed."]
    return []
