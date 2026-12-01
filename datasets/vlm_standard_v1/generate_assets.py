#!/usr/bin/env python3
"""
Deterministic synthetic visual workload + VQA gate generator for `vlm_standard_v1`.

Zero external dependencies (uses Python stdlib `struct` + `zlib` to encode valid
8-bit RGB PNG files on demand so git stays lightweight without binary blobs).

Usage:
    # Materialize all PNG images referenced by requests.jsonl and vqa_gate.jsonl
    python datasets/vlm_standard_v1/generate_assets.py

    # Also regenerate requests.jsonl and vqa_gate.jsonl manifests deterministically
    python datasets/vlm_standard_v1/generate_assets.py --write-manifests
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import zlib
from pathlib import Path

DATASET_DIR = Path(__file__).resolve().parent
IMAGES_DIR = DATASET_DIR / "images"
REQUESTS_PATH = DATASET_DIR / "requests.jsonl"
VQA_GATE_PATH = DATASET_DIR / "vqa_gate.jsonl"

# 60 serving requests: 40% 512x512 (24), 40% 1024x768 (24), 20% 1536x1024 (12)
_SERVE_SPECS: list[tuple[int, int]] = (
    [(512, 512)] * 24 + [(1024, 768)] * 24 + [(1536, 1024)] * 12
)

_PALETTE: dict[str, tuple[int, int, int]] = {
    "Red": (220, 48, 48),
    "Blue": (45, 110, 230),
    "Green": (40, 175, 90),
    "Yellow": (240, 200, 40),
}
_COLOR_NAMES = list(_PALETTE.keys())

_SERVE_PROMPTS = [
    "Describe the geometric layout, dominant color regions, and visual contrast of this dashboard figure in two structured paragraphs.",
    "Summarize the spatial hierarchy, grid alignment, and color coding visible in this image for an accessibility report.",
    "Analyze the visual patterns in this graphic and explain what kind of metric chart or UI widget layout it resembles.",
    "Provide a concise caption and a 4-bullet structural breakdown of the colored regions and borders in the image.",
    "Compare the top and bottom halves of this image in terms of brightness, color balance, and segmentation.",
]


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(tag + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)


def _write_rgb_png(path: Path, width: int, height: int, rows_bytes: list[bytes]) -> None:
    """Write a valid 8-bit RGB PNG from pre-built per-row RGB byte buffers."""
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = b"".join(b"\x00" + r for r in rows_bytes)
    compressed = zlib.compress(raw, level=6)
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", compressed)
        + _png_chunk(b"IEND", b"")
    )
    path.write_bytes(png)


def _make_serve_image(path: Path, idx: int, width: int, height: int) -> None:
    """Synthesize a crisp deterministic multi-band texture PNG for serving workloads."""
    seed = hashlib.sha256(f"serve-{idx}-{width}x{height}".encode()).digest()
    c1 = (60 + seed[0] % 160, 60 + seed[1] % 160, 60 + seed[2] % 160)
    c2 = (40 + seed[3] % 180, 40 + seed[4] % 180, 40 + seed[5] % 180)
    c3 = (220 - seed[6] % 100, 120 + seed[7] % 100, 80 + seed[8] % 140)
    mid_x = width // 2
    mid_y = height // 2
    tile = max(32, 32 + (idx % 4) * 16)

    # Prebuild distinct template rows for upper and lower halves with diagonal texture
    rows: list[bytes] = []
    # Base row segments
    for y in range(height):
        band = (y // tile) % 2
        left_rgb = c1 if (y < mid_y) else c3
        right_rgb = c2 if (y < mid_y) else c1
        if band == 1:
            left_rgb = tuple(min(255, v + 22) for v in left_rgb)
            right_rgb = tuple(max(0, v - 18) for v in right_rgb)
        if y % (tile * 2) < 4 or abs(y - mid_y) < 2:
            row = bytes((245, 245, 245)) * width
        else:
            row = bytes(left_rgb) * mid_x + bytes((245, 245, 245)) * 2 + bytes(right_rgb) * max(0, width - mid_x - 2)
            row = row[: width * 3]
        rows.append(row)
    _write_rgb_png(path, width, height, rows)


def _vqa_spec(idx: int) -> dict:
    """Deterministic spec for each of the 30 4-choice VQA gate items."""
    kind = idx % 3
    w = h = 512
    c_idx = idx % len(_COLOR_NAMES)
    primary = _COLOR_NAMES[c_idx]
    secondary = _COLOR_NAMES[(c_idx + 1) % len(_COLOR_NAMES)]

    if kind == 0:
        # Dominant full/border color identification
        question = "What is the dominant primary background color shown in the main canvas of this image?"
        choices = list(_COLOR_NAMES)
        answer = "ABCD"[choices.index(primary)]
        spec = {"mode": "dominant", "primary": primary, "secondary": secondary}
    elif kind == 1:
        # Number of distinct horizontal stripes (2, 3, 4, or 5)
        n_stripes = 2 + (idx % 4)
        question = "How many distinct colored horizontal bands appear from top to bottom in this image?"
        choices = ["2", "3", "4", "5"]
        answer = "ABCD"[choices.index(str(n_stripes))]
        spec = {"mode": "stripes", "count": n_stripes, "primary": primary, "secondary": secondary}
    else:
        # Spatial position of the highlighted accent square (top-left, top-right, bottom-left, bottom-right)
        positions = ["Top-Left", "Top-Right", "Bottom-Left", "Bottom-Right"]
        pos_idx = (idx // 3) % 4
        question = f"In which quadrant is the bright {secondary.lower()} square located?"
        choices = positions
        answer = "ABCD"[pos_idx]
        spec = {"mode": "quadrant", "pos": positions[pos_idx], "primary": primary, "secondary": secondary}

    return {
        "question_id": f"vqa_{idx:03d}",
        "image": f"datasets/vlm_standard_v1/images/vqa_{idx:03d}.png",
        "width": w,
        "height": h,
        "question": question,
        "choices": choices,
        "answer": answer,
        "render_spec": spec,
    }


def _make_vqa_image(path: Path, item: dict) -> None:
    w, h = item.get("width", 512), item.get("height", 512)
    spec = item["render_spec"]
    mode = spec["mode"]
    p_rgb = _PALETTE[spec["primary"]]
    s_rgb = _PALETTE[spec["secondary"]]
    bg_dark = (28, 32, 38)
    rows: list[bytes] = []

    if mode == "dominant":
        center_row = bytes(p_rgb) * w
        frame_row = bytes(s_rgb) * 16 + bytes(p_rgb) * (w - 32) + bytes(s_rgb) * 16
        for y in range(h):
            rows.append(bytes(s_rgb) * w if (y < 16 or y >= h - 16) else frame_row)
    elif mode == "stripes":
        n = spec["count"]
        band_h = h // n
        for y in range(h):
            bi = min(n - 1, y // band_h)
            if y % band_h < 4 or y >= h - 4:
                rows.append(bytes((250, 250, 250)) * w)
            else:
                rgb = _PALETTE[_COLOR_NAMES[(bi + _COLOR_NAMES.index(spec["primary"])) % len(_COLOR_NAMES)]]
                rows.append(bytes(rgb) * w)
    else:
        pos = spec["pos"]
        half_w, half_h = w // 2, h // 2
        pad = 40
        target_top = (pos in ("Top-Left", "Top-Right"))
        target_left = (pos in ("Top-Left", "Bottom-Left"))
        for y in range(h):
            in_top = y < half_h
            if abs(y - half_h) < 3:
                rows.append(bytes((240, 240, 240)) * w)
                continue
            row = bytearray(bytes(bg_dark) * w)
            in_box_y = (
                (pad <= y < half_h - pad) if target_top else (half_h + pad <= y < h - pad)
            )
            if in_box_y and (in_top == target_top):
                x0 = pad if target_left else half_w + pad
                x1 = (half_w - pad) if target_left else (w - pad)
                row[x0 * 3 : x1 * 3] = bytes(s_rgb) * (x1 - x0)
            row[(half_w - 2) * 3 : (half_w + 2) * 3] = bytes((240, 240, 240)) * 4
            rows.append(bytes(row))

    _write_rgb_png(path, w, h, rows)


def build_manifests() -> tuple[list[dict], list[dict]]:
    requests: list[dict] = []
    for idx, (w, h) in enumerate(_SERVE_SPECS):
        patch_tokens = (w // 28) * (h // 28)
        prompt = _SERVE_PROMPTS[idx % len(_SERVE_PROMPTS)]
        requests.append({
            "request_id": idx,
            "prompt": f"{prompt} [Sample #{idx:02d}, resolution {w}x{h}]",
            "images": [f"datasets/vlm_standard_v1/images/serve_{idx:03d}.png"],
            "input_tokens": patch_tokens + 42,
            "image_resolution": f"{w}x{h}",
            "prompt_type": "vlm_visual_analysis",
        })

    vqa_items = [_vqa_spec(i) for i in range(30)]
    return requests, vqa_items


def write_manifests() -> tuple[list[dict], list[dict]]:
    requests, vqa_items = build_manifests()
    with open(REQUESTS_PATH, "w", encoding="utf-8") as f:
        for row in requests:
            f.write(json.dumps(row) + "\n")
    with open(VQA_GATE_PATH, "w", encoding="utf-8") as f:
        for item in vqa_items:
            f.write(json.dumps(item) + "\n")
    return requests, vqa_items


def ensure_assets(force: bool = False) -> Path:
    """Materialize any missing PNG images referenced by requests.jsonl / vqa_gate.jsonl."""
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    if not REQUESTS_PATH.exists() or not VQA_GATE_PATH.exists():
        requests, vqa_items = write_manifests()
    else:
        requests = [json.loads(line) for line in REQUESTS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
        vqa_items = [json.loads(line) for line in VQA_GATE_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]

    repo_root = DATASET_DIR.parent.parent
    for idx, row in enumerate(requests):
        w, h = _SERVE_SPECS[idx % len(_SERVE_SPECS)]
        if "image_resolution" in row and "x" in str(row["image_resolution"]):
            parts = str(row["image_resolution"]).split("x")
            w, h = int(parts[0]), int(parts[1])
        rel = (row.get("images") or [f"datasets/vlm_standard_v1/images/serve_{idx:03d}.png"])[0]
        img_path = repo_root / rel
        if force or not img_path.exists():
            _make_serve_image(img_path, idx, w, h)

    for idx, item in enumerate(vqa_items):
        rel = item.get("image") or f"datasets/vlm_standard_v1/images/vqa_{idx:03d}.png"
        img_path = repo_root / rel
        if force or not img_path.exists():
            if "render_spec" not in item:
                item = _vqa_spec(idx)
            _make_vqa_image(img_path, item)

    return IMAGES_DIR


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate vlm_standard_v1 images and manifests.")
    parser.add_argument("--write-manifests", action="store_true", help="Rewrite requests.jsonl and vqa_gate.jsonl")
    parser.add_argument("--force", action="store_true", help="Regenerate PNG images even if already present")
    args = parser.parse_args()
    if args.write_manifests:
        write_manifests()
    out = ensure_assets(force=args.force)
    png_count = len(list(out.glob("*.png")))
    print(f"Ready: {png_count} PNG image(s) in {out}")


if __name__ == "__main__":
    main()
