"""Multimodal inline base64 image validation, SSRF prevention, and 1.6MP downscaling."""

from __future__ import annotations

import base64
import hashlib
import io
import math
from dataclasses import dataclass
from typing import Any

from PIL import Image, ImageStat

from .schemas import EdithAPIError

MAX_IMAGES_PER_REQUEST = 16
MAX_TOTAL_IMAGE_BYTES = 20 * 1024 * 1024  # 20 MB decoded
MAX_SOURCE_PIXELS = 50_000_000  # 50 MP
TARGET_MAX_PIXELS = 1_638_400  # 1.6 MP
MAX_ASPECT_RATIO = 200.0
ALLOWED_FORMATS = {"PNG", "JPEG", "WEBP", "GIF"}


@dataclass
class ProcessedImage:
    index: int
    mime_type: str
    width: int
    height: int
    tokens: int
    sha256: str
    data_url: str
    visual_summary: str


def _decode_inline_base64(raw_str: str, dialect: str, param: str) -> bytes:
    val = raw_str.strip()
    if val.startswith(("http://", "https://")):
        raise EdithAPIError(
            422 if dialect == "jev" else 400,
            "image_url_not_supported",
            "Remote http/https image URLs are not supported. Send inline base64 data: URLs.",
            param=param,
            dialect=dialect,
        )
    if val.startswith("data:"):
        comma = val.find(",")
        if comma == -1 or ";base64" not in val[:comma].lower():
            raise EdithAPIError(
                422 if dialect == "jev" else 400,
                "invalid_image",
                "Malformed data: URL for image; expected data:<mime>;base64,<payload>.",
                param=param,
                dialect=dialect,
            )
        b64_part = val[comma + 1 :]
    else:
        b64_part = val

    if not b64_part:
        raise EdithAPIError(
            422 if dialect == "jev" else 400,
            "invalid_image",
            "Empty base64 image payload.",
            param=param,
            dialect=dialect,
        )
    try:
        return base64.b64decode(b64_part, validate=True)
    except Exception as exc:
        raise EdithAPIError(
            422 if dialect == "jev" else 400,
            "invalid_image",
            f"Invalid base64 image encoding: {exc}",
            param=param,
            dialect=dialect,
        ) from exc


def validate_and_process_images(
    raw_images: list[tuple[str, str]],
    dialect: str = "openai",
) -> list[ProcessedImage]:
    """Validate and auto-downscale inline base64 images per edith-1.1 security rules.

    raw_images: list of (base64_or_data_url, param_path)
    """
    status = 422 if dialect == "jev" else 400
    if len(raw_images) > MAX_IMAGES_PER_REQUEST:
        raise EdithAPIError(
            status,
            "too_many_images",
            f"At most {MAX_IMAGES_PER_REQUEST} images are allowed per request (got {len(raw_images)}).",
            param="input",
            dialect=dialect,
        )

    total_bytes = 0
    processed: list[ProcessedImage] = []
    # Guard Pillow decompression bomb threshold manually at 50 MP
    Image.MAX_IMAGE_PIXELS = MAX_SOURCE_PIXELS + 1000

    for idx, (raw_str, param) in enumerate(raw_images, start=1):
        raw_bytes = _decode_inline_base64(raw_str, dialect=dialect, param=param)
        total_bytes += len(raw_bytes)
        if total_bytes > MAX_TOTAL_IMAGE_BYTES:
            raise EdithAPIError(
                status,
                "image_too_large",
                "Total decoded image bytes exceed 20 MB per request.",
                param=param,
                dialect=dialect,
            )

        try:
            with Image.open(io.BytesIO(raw_bytes)) as img:
                fmt = (img.format or "").upper()
                if fmt not in ALLOWED_FORMATS:
                    raise EdithAPIError(
                        status,
                        "invalid_image",
                        f"Unsupported image format '{fmt or 'unknown'}'. Use PNG, JPEG, WEBP, or GIF.",
                        param=param,
                        dialect=dialect,
                    )
                w, h = img.size
                if w <= 0 or h <= 0:
                    raise EdithAPIError(
                        status, "invalid_image", "Image has zero dimension.", param=param, dialect=dialect
                    )
                pixels = w * h
                if pixels > MAX_SOURCE_PIXELS:
                    raise EdithAPIError(
                        status,
                        "image_too_large",
                        f"Image resolution ({pixels} px) exceeds 50 MP maximum.",
                        param=param,
                        dialect=dialect,
                    )
                aspect = max(w / h, h / w)
                if aspect > MAX_ASPECT_RATIO:
                    raise EdithAPIError(
                        status,
                        "invalid_image",
                        f"Image aspect ratio ({aspect:.1f}:1) exceeds 200:1 maximum.",
                        param=param,
                        dialect=dialect,
                    )

                img.load()
                work = img.convert("RGB")
                # Downscale above 1.6 MP preserving aspect ratio
                if pixels > TARGET_MAX_PIXELS:
                    scale = math.sqrt(TARGET_MAX_PIXELS / float(pixels))
                    new_w = max(1, int(round(w * scale)))
                    new_h = max(1, int(round(h * scale)))
                    resized = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
                    out_buf = io.BytesIO()
                    if fmt == "PNG":
                        resized.save(out_buf, format="PNG")
                        out_mime = "image/png"
                    else:
                        resized.convert("RGB").save(out_buf, format="JPEG", quality=95)
                        out_mime = "image/jpeg"
                    final_bytes = out_buf.getvalue()
                    final_w, final_h = new_w, new_h
                    work = resized.convert("RGB")
                else:
                    final_bytes = raw_bytes
                    final_w, final_h = w, h
                    out_mime = f"image/{fmt.lower()}"

                stat = ImageStat.Stat(work)
                r_m, g_m, b_m = (round(v, 1) for v in stat.mean[:3])
                # Token estimate matching Edith spec: 256x256 -> 64 tokens, 1.6MP -> ~1600 tokens
                tokens = max(64, int(round((final_w * final_h) / 1024.0)))
                digest = hashlib.sha256(raw_bytes).hexdigest()
                b64_out = base64.b64encode(final_bytes).decode("ascii")
                summary = (
                    f"[Image {idx}: {fmt} {final_w}x{final_h}px, mean_rgb=({r_m},{g_m},{b_m})]"
                )
                processed.append(
                    ProcessedImage(
                        index=idx,
                        mime_type=out_mime,
                        width=final_w,
                        height=final_h,
                        tokens=tokens,
                        sha256=digest,
                        data_url=f"data:{out_mime};base64,{b64_out}",
                        visual_summary=summary,
                    )
                )
        except EdithAPIError:
            raise
        except Image.DecompressionBombError as exc:
            raise EdithAPIError(
                status,
                "image_too_large",
                "Image exceeds 50 MP decompression limit.",
                param=param,
                dialect=dialect,
            ) from exc
        except Exception as exc:
            raise EdithAPIError(
                status,
                "invalid_image",
                f"Corrupt or unreadable image bytes: {exc}",
                param=param,
                dialect=dialect,
            ) from exc

    return processed


def extract_messages_and_images(
    raw_input: Any,
    dialect: str = "openai",
) -> tuple[str, list[tuple[str, str]]]:
    """Parse OpenAI / SGLang message or part arrays into rendered text + raw base64 image list."""
    if not isinstance(raw_input, list):
        raise EdithAPIError(
            400, "invalid_request", "Expected message or content array.", param="input", dialect=dialect
        )
    if len(raw_input) == 0:
        raise EdithAPIError(
            400, "invalid_request", "'input' array must not be empty.", param="input", dialect=dialect
        )

    lines: list[str] = []
    images: list[tuple[str, str]] = []

    # SGLang supports flat content part arrays directly in `input`
    is_flat_parts = all(
        isinstance(item, dict) and "role" not in item and "type" in item for item in raw_input
    )
    if is_flat_parts:
        t, imgs = _extract_content_parts(raw_input, dialect=dialect, base_param="input")
        if t:
            lines.append(t)
        images.extend(imgs)
        return "\n".join(lines), images

    allowed_roles = {"system", "developer", "user", "assistant", "tool"}
    for idx, msg in enumerate(raw_input):
        p = f"input[{idx}]"
        if not isinstance(msg, dict):
            raise EdithAPIError(
                400, "invalid_request", f"{p} must be a message object.", param=p, dialect=dialect
            )
        role = msg.get("role")
        if role not in allowed_roles:
            raise EdithAPIError(
                400,
                "invalid_request",
                f"{p}.role must be system, developer, user, or assistant.",
                param=f"{p}.role",
                dialect=dialect,
            )
        content = msg.get("content")
        if isinstance(content, str):
            lines.append(f"{role.upper()}: {content}")
        elif isinstance(content, list):
            txt, imgs = _extract_content_parts(content, dialect=dialect, base_param=f"{p}.content")
            lines.append(f"{role.upper()}: {txt}" if txt else f"{role.upper()}: [image]")
            images.extend(imgs)
        else:
            raise EdithAPIError(
                400,
                "invalid_request",
                f"{p}.content must be a string or content part array.",
                param=f"{p}.content",
                dialect=dialect,
            )

    return "\n".join(lines), images


def _extract_content_parts(
    parts: list[Any],
    dialect: str,
    base_param: str,
) -> tuple[str, list[tuple[str, str]]]:
    texts: list[str] = []
    images: list[tuple[str, str]] = []
    for j, part in enumerate(parts):
        pp = f"{base_param}[{j}]"
        if not isinstance(part, dict):
            raise EdithAPIError(
                400, "invalid_request", f"{pp} must be an object.", param=pp, dialect=dialect
            )
        if "file_id" in part:
            raise EdithAPIError(
                400,
                "invalid_request",
                "file_id parts are not supported; pass inline base64 images.",
                param=pp,
                dialect=dialect,
            )
        ptype = part.get("type")
        if ptype in ("input_text", "output_text", "text"):
            txt = part.get("text")
            if not isinstance(txt, str):
                raise EdithAPIError(
                    400, "invalid_request", f"{pp}.text must be a string.", param=pp, dialect=dialect
                )
            texts.append(txt)
        elif ptype == "input_image":
            iurl = part.get("image_url")
            if isinstance(iurl, dict):
                iurl = iurl.get("url")
            if not isinstance(iurl, str):
                raise EdithAPIError(
                    400, "invalid_image", f"{pp}.image_url must be a base64 string.", param=pp, dialect=dialect
                )
            images.append((iurl, pp))
        elif ptype == "image_url":
            iurl = part.get("image_url")
            if isinstance(iurl, dict):
                iurl = iurl.get("url")
            if not isinstance(iurl, str):
                raise EdithAPIError(
                    400, "invalid_image", f"{pp}.image_url.url must be a base64 string.", param=pp, dialect=dialect
                )
            images.append((iurl, pp))
        elif ptype == "image":
            src = part.get("source")
            if not isinstance(src, dict):
                raise EdithAPIError(
                    400, "invalid_image", f"{pp}.source must be an object.", param=pp, dialect=dialect
                )
            if src.get("type") == "url" or str(src.get("url", "")).startswith(("http://", "https://")):
                raise EdithAPIError(
                    400,
                    "image_url_not_supported",
                    "Anthropic URL image sources are not supported; use base64.",
                    param=pp,
                    dialect=dialect,
                )
            data = src.get("data")
            media = src.get("media_type", "image/png")
            if not isinstance(data, str):
                raise EdithAPIError(
                    400, "invalid_image", f"{pp}.source.data must be a base64 string.", param=pp, dialect=dialect
                )
            images.append((f"data:{media};base64,{data}", pp))
        else:
            raise EdithAPIError(
                400,
                "invalid_request",
                f"Unsupported content part type '{ptype}'.",
                param=pp,
                dialect=dialect,
            )
    return "\n".join(texts), images
