"""NVIDIA GPU platform plug-in."""
from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

ID = "nvidia"
DISPLAY_NAME = "NVIDIA"
VENDOR_LABEL = "NVIDIA"
PRIORITY = 10


_MISSING_TOKENS = {"", "[n/a]", "n/a", "[not supported]", "[unknown]"}


def _read_proc_meminfo_gb() -> float | None:
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        return round(int(parts[1]) / (1024 ** 2), 1)
    except Exception:
        pass
    return None


def _parse_memory_gb(mem_str: str, gpu_index: int) -> float | None:
    """Parse nvidia-smi memory.total (MiB), falling back for unified-memory SoCs (e.g. GB10)."""
    cleaned = (mem_str or "").strip()
    if cleaned.lower() not in _MISSING_TOKENS:
        try:
            val_mib = float(cleaned)
            if val_mib > 0:
                return round(val_mib / 1024, 1)
        except ValueError:
            pass

    try:
        import torch

        if torch.cuda.is_available():
            total_bytes = int(torch.cuda.get_device_properties(gpu_index).total_memory)
            if total_bytes > 0:
                return round(total_bytes / (1024 ** 3), 1)
    except Exception:
        pass

    return _read_proc_meminfo_gb()


def collect() -> list[dict]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,driver_version,compute_cap",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
    except Exception:
        return []

    accelerators: list[dict] = []
    for raw_line in out.strip().splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [x.strip() for x in line.split(",")]
        if len(parts) < 5:
            continue
        idx_s, name, mem, driver, compute_cap = parts[:5]
        try:
            idx = int(idx_s)
        except ValueError:
            continue
        driver_val = None if driver.lower() in _MISSING_TOKENS else driver
        cc_val = None if compute_cap.lower() in _MISSING_TOKENS else compute_cap
        try:
            cc_float = float(cc_val) if cc_val else 0.0
            supports_bf16 = cc_float >= 8.0
        except (ValueError, TypeError):
            supports_bf16 = True
        accelerators.append(
            {
                "index": idx,
                "name": name,
                "vendor": VENDOR_LABEL,
                "memory_gb": _parse_memory_gb(mem, idx),
                "driver_version": driver_val,
                "firmware_version": None,
                "compute_capability": cc_val,
                "supports_bf16": supports_bf16,
            }
        )
    return accelerators


def detect_runtime_version() -> str | None:
    try:
        import torch

        if torch.version.cuda:
            return f"CUDA {torch.version.cuda}"
    except ImportError:
        pass

    try:
        out = subprocess.check_output(
            ["nvcc", "--version"], text=True, stderr=subprocess.STDOUT
        )
        for line in out.splitlines():
            if "release" in line.lower():
                parts = line.split("release")
                if len(parts) > 1:
                    version = parts[1].split(",")[0].strip()
                    return f"CUDA {version}"
    except Exception:
        pass

    for env_var in ("CUDA_HOME", "CUDA_PATH"):
        cuda_home = os.environ.get(env_var)
        if not cuda_home:
            continue
        version_file = Path(cuda_home) / "version.txt"
        if version_file.exists():
            return version_file.read_text().strip()
        version_json = Path(cuda_home) / "version.json"
        if version_json.exists():
            try:
                data = json.loads(version_json.read_text())
                cuda = data.get("cuda", {}).get("version", "")
                if cuda:
                    return f"CUDA {cuda}"
            except Exception:
                pass

    return None


def detect_pcie_gen() -> str | None:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=pcie.link.gen.current",
                "--format=csv,noheader",
            ],
            text=True,
        )
        gen = out.strip().splitlines()[0].strip()
        if gen.isdigit():
            return f"PCIe Gen {gen}"
    except Exception:
        pass
    return None


def detect_topology() -> str | None:
    try:
        return subprocess.check_output(
            ["nvidia-smi", "topo", "-m", "--no-color"], text=True
        )
    except Exception:
        pass
    try:
        out = subprocess.check_output(["nvidia-smi", "topo", "-m"], text=True)
        return re.sub(r"\x1b\[[0-9;]*m", "", out)
    except Exception:
        return None


def detect_intra_node_interconnect() -> str | None:
    """Returns 'NVLink' when nvidia-smi topology contains NV# fabric links."""
    for cmd in (["nvidia-smi", "topo", "-m", "--no-color"], ["nvidia-smi", "topo", "-m"]):
        try:
            out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL)
        except Exception:
            continue
        if re.search(r"\bNV\d+\b", out):
            return "NVLink"
    return None


def sample_power_watts() -> float | None:
    """Return instantaneous total board power (watts) summed across all
    visible NVIDIA GPUs, or None if unavailable. Respects CUDA_VISIBLE_DEVICES
    in both integer-index and UUID formats."""
    import os

    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,power.draw",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
    except Exception:
        return None

    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    visible_indices = _resolve_visible_indices(visible) if visible else None

    total = 0.0
    found = 0
    for line in out.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [x.strip() for x in line.split(",")]
        if len(parts) < 2:
            continue
        try:
            idx = int(parts[0])
        except ValueError:
            continue
        if visible_indices is not None and idx not in visible_indices:
            continue
        val = parts[1]
        if val.lower() in ("[not supported]", "[unknown]", "0.0", "n/a"):
            continue
        try:
            total += float(val)
            found += 1
        except ValueError:
            continue

    return round(total, 1) if found > 0 else None


def _resolve_visible_indices(visible: str) -> set[int] | None:
    """Parse CUDA_VISIBLE_DEVICES into a set of GPU indices.

    Handles both integer indices (``"0,1,2"``) and GPU UUIDs
    (``"GPU-abc123-def,..."``) by cross-referencing nvidia-smi.
    Returns None if the value is empty or cannot be resolved.
    """
    tokens = [x.strip() for x in visible.split(",") if x.strip()]
    if not tokens:
        return None

    # Integer indices — common case
    try:
        return {int(t) for t in tokens}
    except ValueError:
        pass

    # UUID form — cross-reference nvidia-smi for index mapping
    try:
        mapping = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=uuid,index",
                "--format=csv,noheader",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
    except Exception:
        print(
            "WARNING: CUDA_VISIBLE_DEVICES contains non-integer values but "
            "nvidia-smi is unavailable for UUID→index resolution. "
            "Power sampling will include all GPUs — may over-count on "
            "shared nodes."
        )
        return None

    uuid_to_index: dict[str, int] = {}
    for line in mapping.strip().splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) >= 2 and parts[1].isdigit():
            uuid_to_index[parts[0]] = int(parts[1])

    indices: set[int] = set()
    unresolved: list[str] = []
    for token in tokens:
        if token in uuid_to_index:
            indices.add(uuid_to_index[token])
        elif token.startswith("GPU-"):
            unresolved.append(token)

    if unresolved:
        print(
            f"WARNING: CUDA_VISIBLE_DEVICES contains UUIDs not found in "
            f"nvidia-smi output: {unresolved}. These devices may not exist "
            f"or may be inaccessible."
        )

    return indices if indices else None


def diagnostics(env: dict, accelerators: list[dict]) -> list[str]:
    notes: list[str] = []
    pytorch_v = env.get("pytorch_version") or ""
    runtime = env.get("runtime_version") or ""
    pcie = env.get("pcie_generation") or ""

    if pytorch_v == "unknown":
        notes.append(
            "PyTorch is not installed — pytorch_version is unknown. For GPU stack "
            "metadata: pip install torch (match your CUDA environment)."
        )
    if runtime == "unknown":
        notes.append(
            "Could not detect CUDA/runtime (tried PyTorch CUDA, nvcc, CUDA_HOME, "
            "nvidia-smi paths). runtime_version is unknown — install a CUDA toolkit "
            "or PyTorch with CUDA."
        )
    if pcie == "unknown":
        notes.append(
            "Could not read PCIe generation from nvidia-smi — pcie_generation is unknown."
        )
    if env.get("accelerator_topology") is None and accelerators:
        notes.append(
            "accelerator_topology is null — nvidia-smi topo did not return data."
        )
    if accelerators and sample_power_watts() is None:
        notes.append(
            "Power sampling returned None — nvidia-smi power.draw is unavailable. "
            "tokens_per_sec_per_watt will not be computed."
        )
    return notes
