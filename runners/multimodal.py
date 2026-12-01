"""
Multimodal (Vision-Language Model) helper utilities for AccelMark runners.

Opt-in runners that declare ``SUPPORTS_MULTIMODAL = True`` use these helpers
to resolve image paths from ``InferenceRequest.images`` and convert them into
framework-native payloads (vLLM ``multi_modal_data`` or OpenAI chat-completions
base64 ``image_url`` blocks).
"""

from __future__ import annotations

import base64
import mimetypes
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent


def resolve_image_paths(
    image_paths: list[str] | tuple[str, ...] | None,
    repo_root: Path | None = None,
) -> list[Path]:
    """Resolve image path strings relative to the repository root."""
    if not image_paths:
        return []
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    resolved: list[Path] = []
    for raw in image_paths:
        p = Path(raw)
        if not p.is_absolute():
            p = root / p
        resolved.append(p)
    return resolved


def load_pil_images(
    image_paths: list[str] | tuple[str, ...] | None,
    repo_root: Path | None = None,
) -> list[Any]:
    """Load RGB PIL.Image objects for each image path on an InferenceRequest."""
    paths = resolve_image_paths(image_paths, repo_root=repo_root)
    if not paths:
        return []
    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError(
            "Pillow is required for multimodal suites (`pip install pillow`)."
        ) from exc

    images = []
    for p in paths:
        if not p.exists():
            raise FileNotFoundError(
                f"Multimodal image asset not found: {p}. "
                f"Run `python datasets/vlm_standard_v1/generate_assets.py` to materialize assets."
            )
        with Image.open(p) as im:
            images.append(im.convert("RGB"))
    return images


def to_vllm_multimodal_input(request: Any, repo_root: Path | None = None) -> dict[str, Any] | str:
    """Convert an InferenceRequest into vLLM LLM.generate / AsyncLLMEngine input."""
    imgs = load_pil_images(getattr(request, "images", None), repo_root=repo_root)
    if not imgs:
        return request.prompt
    return {
        "prompt": request.prompt,
        "multi_modal_data": {"image": imgs[0] if len(imgs) == 1 else imgs},
    }


def to_openai_multimodal_messages(request: Any, repo_root: Path | None = None) -> list[dict[str, Any]]:
    """Convert an InferenceRequest into OpenAI Vision ChatCompletions messages."""
    paths = resolve_image_paths(getattr(request, "images", None), repo_root=repo_root)
    if not paths:
        return [{"role": "user", "content": request.prompt}]

    content: list[dict[str, Any]] = []
    for p in paths:
        if not p.exists():
            raise FileNotFoundError(
                f"Multimodal image asset not found: {p}. "
                f"Run `python datasets/vlm_standard_v1/generate_assets.py` to materialize assets."
            )
        mime, _ = mimetypes.guess_type(str(p))
        mime = mime or "image/png"
        b64 = base64.b64encode(p.read_bytes()).decode("ascii")
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:{mime};base64,{b64}"},
        })
    content.append({"type": "text", "text": request.prompt})
    return [{"role": "user", "content": content}]
