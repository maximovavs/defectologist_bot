from __future__ import annotations

import base64
from dataclasses import dataclass
import hashlib
import json
from io import BytesIO
import os
import re
import time
from typing import Callable, Dict, Iterable, Tuple
from urllib.parse import quote

import requests
from PIL import Image, ImageFilter, ImageOps

from src.services.image_builder import (
    build_fallback_cover_buffer,
    sanitize_cover_title,
    validate_generated_image_bytes,
)


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name, str(default)).strip()
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return default
    return max(0, value)


POLLINATIONS_TIMEOUT_SECONDS = _env_int("POLLINATIONS_TIMEOUT_SECONDS", 10)
POLLINATIONS_MAX_RETRIES = max(1, _env_int("POLLINATIONS_MAX_RETRIES", 3))
POLLINATIONS_RETRY_SLEEP_SECONDS = _env_int("POLLINATIONS_RETRY_SLEEP_SECONDS", 5)
POLLINATIONS_MODEL = os.getenv("POLLINATIONS_MODEL", "flux").strip() or "flux"

# Финальный размер обложки
POLLINATIONS_WIDTH = _env_int("POLLINATIONS_WIDTH", 1280)
POLLINATIONS_HEIGHT = _env_int("POLLINATIONS_HEIGHT", 720)

# Размер генерации — предпочтительный landscape под финальную обложку.
POLLINATIONS_GEN_WIDTH = _env_int("POLLINATIONS_GEN_WIDTH", 1280)
POLLINATIONS_GEN_HEIGHT = _env_int("POLLINATIONS_GEN_HEIGHT", 720)

# Сила блюра для фоновой подложки
POLLINATIONS_BLUR_RADIUS = _env_int("POLLINATIONS_BLUR_RADIUS", 18)
POLLINATIONS_FOREGROUND_SCALE_PERCENT = 88
POLLINATIONS_NEAR_ASPECT_TOLERANCE = 0.08

# Visual QA routinely needs more than the old 12-second budget on GitHub-hosted runners.
# Keep this independently overridable, but use a safer default for production.
GEMINI_VISUAL_QA_TIMEOUT_SECONDS = _env_int("GEMINI_VISUAL_QA_TIMEOUT_SECONDS", 25)
# Visual QA uses gemini-2.5-flash as the production/default model. Natural
# schedule runs #513, #515 and #516 put gemini-3.8-flash on the primary path and
# produced, respectively, timeout / HTTP 503 / timeout -- 0 usable primary
# verdicts in this bounded sample. The same 2.5 contract returned usable verdicts
# in #513 and #515, and in #516 recovered with a passing object-QA verdict after
# one human-QA timeout. This is resilience evidence, not a provider-wide outage.
# Keep 3.8 out of the mandatory production path; it may be revalidated later only
# through an explicit override/canary. Timeout, request shape, key fallback,
# required-rubric QA, the build-local circuit and human->object->text safety
# semantics remain unchanged.
# The visual-QA primary is configured only by GEMINI_VISUAL_QA_MODEL or this
# default: it deliberately does not inherit the text-generation GEMINI_MODEL,
# which stays gemini-3.7-flash.
DEFAULT_GEMINI_VISUAL_QA_MODEL = "gemini-2.5-flash"
DEFAULT_GEMINI_VISUAL_QA_FALLBACK_MODEL = "gemini-2.5-flash"
GEMINI_VISUAL_QA_MODEL = (
    os.getenv("GEMINI_VISUAL_QA_MODEL", DEFAULT_GEMINI_VISUAL_QA_MODEL).strip()
    or DEFAULT_GEMINI_VISUAL_QA_MODEL
)
GEMINI_VISUAL_QA_FALLBACK_MODEL = (
    os.getenv(
        "GEMINI_VISUAL_QA_FALLBACK_MODEL",
        os.getenv("GEMINI_FALLBACK_MODEL", DEFAULT_GEMINI_VISUAL_QA_FALLBACK_MODEL),
    ).strip()
    or DEFAULT_GEMINI_VISUAL_QA_FALLBACK_MODEL
)
VISUAL_QA_REQUIRED_RUBRICS_DEFAULT = (
    "method_piggybank,tip_of_day,play_and_speak,question_week,myth_fact,"
    "bilingual_corner,bilingual_parents,age_norms"
)

HEADERS = {
    "User-Agent": "logoped-channel-bot/visual-pipeline/1.2",
    "Accept": "image/*",
}

# Legacy compiled style contract. It is intentionally kept stable because the
# visual-brief parser and existing validation tests use this exact tail.
VISUAL_STYLE_TAIL = (
    "Warm soft editorial illustration, 2D hand-painted watercolor and gouache on subtle paper texture; warm muted pastels, "
    "soft daylight, gentle educational mood, clean composition, natural human proportions. Ordinary casual professional indoor clothing; "
    "no medical/industrial PPE, face shields, surgical masks, respirators, high-vis vests, hard hats, safety helmets or lab coats. "
    "Simple naturally posed hands away from the camera. Not photorealistic; no 3D, anime or glossy art. "
    "No readable text, gibberish, pseudo-text, malformed glyph-like writing, letters, numbers, captions, subtitles, signs, "
    "labels, posters, logos, brand marks, watermarks, UI/interface elements or browser/app/screenshot chrome. "
    "No wide-angle distortion, stretched anatomy or clutter."
)

# Shorter positive provider-facing style. Pollinations gets this instead of the
# long negative-token catalogue above so we do not accidentally prime the model
# with masks, helmets, vests, etc. QA remains responsible for hard rejection.
POLLINATIONS_GENERATION_STYLE_TAIL = (
    "Warm soft editorial illustration, 2D hand-painted watercolor and gouache with visible washes, painterly edges "
    "and simplified painted surfaces on matte watercolor paper; "
    "warm muted pastel palette, soft natural daylight, gentle friendly educational mood, clean simple composition, "
    "natural human proportions. Ordinary home or educational environment and simple casual indoor clothing. "
    "No medical or industrial context or equipment. Not photography, not photorealistic, not 3D, not anime, not glossy digital art. "
    "No readable text, gibberish, pseudo-text, malformed glyph-like writing, letters, numbers, captions, subtitles, signs, "
    "labels, posters, logos, brand marks, watermarks, UI/interface elements or browser/app/screenshot chrome."
)

# Provider style used only by the single human retry when QA rejected the first
# image as photographic / not an illustration. Same scene, much louder painting
# instructions, so the retry prompt and its seed really differ.
POLLINATIONS_STYLE_RETRY_TAIL = (
    "Unmistakably hand-painted 2D watercolor and gouache editorial illustration on matte textured watercolor paper. "
    "Visible watercolor washes with soft bleeding edges, opaque gouache brush shapes, clearly painterly edges, "
    "simplified painted surfaces and visible brush strokes; warm muted pastel palette, soft natural daylight, "
    "gentle friendly educational mood, clean simple composition, natural human proportions. "
    "Ordinary home or educational environment and simple casual indoor clothing. "
    "No medical or industrial context or equipment. This is a painting, not photography: "
    "not photorealistic, no photographic lighting or depth of field, not realistic 3D, not glossy CGI, "
    "not glossy digital rendering, not anime. No readable text, gibberish, pseudo-text, malformed glyph-like writing, "
    "letters, numbers, captions, subtitles, signs, labels, posters, logos, brand marks, watermarks, UI/interface elements "
    "or browser/app/screenshot chrome."
)

# Compiled role rules are clipped to this length; retry clarifiers must fit
# so the trailing "no other people" constraint is never cut off.
VISUAL_ROLE_RULE_MAX_CHARS = 220

VISUAL_CAMERA_TEMPLATE = (
    "eye-level {shot}, normal 50mm perspective, subjects centered with breathing room, clearly separated without overlap"
)

# Technical marker carried by the compiled object-only prompt. It keeps the scene
# category and the per-publication variation id available to the provider layer
# (seed selection, composition choice) without ever reaching the image model:
# `_prepare_pollinations_prompt` strips it from every provider prompt.
OBJECT_SCENE_MARKER_TEMPLATE = "[object_scene:{category}|{variation_id}]"
OBJECT_SCENE_MARKER_RE = re.compile(r"\[object_scene:([a-z_]+)\|([0-9a-f]*)\]")

# Same idea for the style retry: a technical flag on the compiled retry prompt
# that swaps the provider style tail and is stripped before the request.
VISUAL_STYLE_RETRY_MARKER = "[style_retry]"
VISUAL_STYLE_RETRY_MARKER_RE = re.compile(r"\[style_retry\]")

# And for the action retry. Run #513 (37347011941) rejected both human attempts
# with action_mismatch: the retry kept the brief verbatim and added nothing, so
# it compiled to the very same internal prompt and therefore the very same
# deterministic Pollinations seed -- a no-op regeneration. The brief must stay
# byte-identical (QA judges against the same expected action), so the retry is
# differentiated only by this technical marker, which changes the internal prompt
# and with it the seed, and by a provider-only emphasis of the already-named
# action. The marker never reaches the provider, and the emphasis never reaches
# the QA expected brief.
VISUAL_ACTION_RETRY_MARKER = "[action_retry]"
VISUAL_ACTION_RETRY_MARKER_RE = re.compile(r"\[action_retry\]")
VISUAL_ACTION_RETRY_REASONS = frozenset({"action_mismatch", "action_match_unknown"})
POLLINATIONS_ACTION_RETRY_EMPHASIS = "Make the named action the unmistakable central visible interaction."

# And for a text-specific human retry. Its technical flag changes the
# deterministic request seed, and its provider-only reminder discourages
# pseudo-writing WITHOUT changing the educational action/roles/props or QA.
VISUAL_TEXT_RETRY_MARKER = "[text_retry]"
VISUAL_TEXT_RETRY_MARKER_RE = re.compile(r"\[text_retry\]")
VISUAL_TEXT_RETRY_REASONS = frozenset({"object_contains_text", "human_text_detected"})
POLLINATIONS_TEXT_RETRY_EMPHASIS = (
    "Depict picture details only as clearly painted pictorial shapes, with all "
    "surfaces free of written marks or glyph-like strokes. "
)


# Compact provider-facing object style. The compiled prompt stays verbose for
# deterministic parsing/tests; Pollinations only receives this short version.
# Wording is deliberately painterly: photographic composition vocabulary here
# ("still life", "flat-lay", "tabletop view", "soft shadows") was pulling the
# generator towards product photography.
OBJECT_PROVIDER_STYLE = (
    "2D hand-painted watercolor and gouache editorial illustration, subtle watercolor paper texture, matte and non-glossy, "
    "visible watercolor washes, opaque gouache brush shapes, painterly edges, simplified illustrated surfaces, "
    "warm muted pastel palette, soft natural daylight, gentle friendly educational mood, clean simple composition, "
    "not photorealistic, 16:9 landscape."
)

# A style-specific second object attempt after an exact object_style_mismatch.
# Keep the same objects, category, exclusions and two-attempt budget.
OBJECT_PROVIDER_STYLE_RETRY = (
    "Clearly a hand-painted 2D watercolor-and-gouache editorial illustration, not product photography: "
    "visible brushstrokes, watercolor pigment washes on matte paper grain, soft painted edges and simplified "
    "gouache-painted object surfaces; warm muted pastels, gentle daylight, clean child-friendly 16:9 composition."
)

OBJECT_PROVIDER_NEGATIVES = (
    "No people, no face, no hands, no human body, no text, no letters, no numbers, no watermark, "
    "no PPE, no medical or industrial gear."
)

OBJECT_PROVIDER_SCENE_PREFIX = "Painted arrangement of objects only:"

OBJECT_PROVIDER_COMPOSITIONS = (
    "painted arrangement with generous blank paper space",
    "illustrated arrangement with clearly separated objects",
    "calm painted grouping on a plain pastel background",
    "clear illustrated focal object with smaller painted objects beside it",
    "balanced painted arrangement with soft watercolor shading",
    "loosely painted arrangement with one offset accent object",
)

# Raised from 650: the painterly style block and the blank/unmarked surface
# guards below need the room. Still shorter than the compiled prompt.
OBJECT_PROVIDER_PROMPT_MAX_CHARS = 880


@dataclass(frozen=True)
class VisualBrief:
    rubric_id: str
    role_rule: str
    age_descriptor: str
    setting: str
    action: str
    props: tuple[str, ...]


REJECTED_IMAGE_DIAGNOSTIC_MAX = 4


class PollinationsImageError(RuntimeError):
    def __init__(
        self,
        reason: str,
        *,
        status_code: int = 0,
        content_type: str = "",
        body_hint: str = "",
        retryable: bool = False,
        exception_type: str = "",
        validation_reason: str = "",
        rejected_bytes: bytes = b"",
    ) -> None:
        super().__init__(reason)
        self.reason = reason
        self.status_code = status_code
        self.content_type = content_type
        self.body_hint = body_hint
        self.retryable = retryable
        self.exception_type = exception_type or self.__class__.__name__
        self.validation_reason = validation_reason
        self.rejected_bytes = rejected_bytes


def _sanitize_rejected_image_diagnostic_bytes(image_bytes: bytes) -> bytes:
    if not image_bytes:
        return b""
    try:
        with Image.open(BytesIO(image_bytes)) as img:
            img.load()
            rendered = img.convert("RGBA") if "A" in img.getbands() else img.convert("RGB")
            # Rebuild from pixel bytes rather than copying the Pillow image object:
            # this deliberately drops EXIF, comments, text chunks, ICC/provider
            # metadata and any embedded prompt before diagnostic persistence.
            clean = Image.frombytes(rendered.mode, rendered.size, rendered.tobytes())
            output = BytesIO()
            clean.save(output, format="PNG", optimize=True)
            return output.getvalue()
    except Exception:
        return b""


def _capture_rejected_image_diagnostic(
    base_meta: Dict[str, object],
    exc: Exception,
    *,
    stage: str,
    attempt: int,
) -> None:
    diagnostics = base_meta.get("_rejected_image_diagnostics")
    if not isinstance(diagnostics, list) or len(diagnostics) >= REJECTED_IMAGE_DIAGNOSTIC_MAX:
        return
    if not isinstance(exc, PollinationsImageError):
        return

    image_bytes = exc.rejected_bytes
    content_type = (exc.content_type or "").split(";", 1)[0].strip().lower()
    validation_reason = (exc.validation_reason or "").strip()
    if not image_bytes or content_type not in {"image/jpeg", "image/png", "image/webp"} or not validation_reason:
        return

    sanitized_bytes = _sanitize_rejected_image_diagnostic_bytes(image_bytes)
    if not sanitized_bytes:
        return

    safe_stage = stage if stage in {"human", "human_retry", "object"} else "unknown"
    safe_attempt = 1 if int(attempt) <= 1 else 2
    diagnostics.append(
        {
            "stage": safe_stage,
            "attempt": safe_attempt,
            "validation_reason": validation_reason,
            "content_type": "image/png",
            "image_bytes": sanitized_bytes,
        }
    )


def _short_log_message(value: object, max_len: int = 180) -> str:
    text = " ".join(str(value or "").replace("\r", " ").replace("\n", " ").split())
    text = re.sub(r"([?&]key=)[^&\s]+", r"\1<redacted>", text)
    text = re.sub(r"/prompt/[^?\s]+", "/prompt/<redacted>", text)
    if len(text) > max_len:
        text = text[: max_len - 3].rstrip() + "..."
    return text


def _response_body_hint(raw_bytes: bytes, max_len: int = 120) -> str:
    if not raw_bytes:
        return "empty"
    text = raw_bytes[:320].decode("utf-8", errors="ignore")
    text = _short_log_message(text, max_len=max_len)
    return text or f"bytes={len(raw_bytes)}"


@dataclass
class _PollinationsBuildCircuit:
    """Stop provider calls for this cover only after a confirmed balance error."""

    terminal_error: PollinationsImageError | None = None

    def download(self, *, prompt: str, token: str) -> Tuple[BytesIO, Dict[str, str]]:
        if self.terminal_error is not None:
            raise self.terminal_error
        try:
            return download_pollinations_image_with_meta(prompt=prompt, token=token)
        except PollinationsImageError as exc:
            body = (exc.body_hint or "").lower()
            if (
                exc.status_code == 402
                and not exc.retryable
                and re.search(
                    r"\b(?:insufficient balance|balance too low\. one balance must cover|"
                    r"this model needs a paid balance above the estimate|"
                    r"this request needs \$[0-9]+(?:\.[0-9]+)? available\. one balance must cover it)\b",
                    body,
                )
                and "queue full" not in body
            ):
                self.terminal_error = exc
            raise


def _is_retryable_status(status_code: int, body_hint: str = "") -> bool:
    body_lower = (body_hint or "").lower()
    if status_code == 402 and "queue full" in body_lower:
        return True
    if status_code == 429:
        return True
    if 500 <= status_code <= 599:
        return True
    return False


def _is_retryable_exception(exc: Exception | None) -> bool:
    if exc is None:
        return False
    if isinstance(exc, PollinationsImageError):
        return exc.retryable
    return isinstance(
        exc,
        (
            requests.Timeout,
            requests.ConnectionError,
            requests.exceptions.ChunkedEncodingError,
        ),
    )


def _clean_cover_title(raw_title: str, fallback: str) -> str:
    title = " ".join((raw_title or "").replace("\r\n", "\n").split()).strip()
    if not title:
        return fallback

    # Remove numbering and bullet prefixes that can leak from generated headings.
    title = re.sub(r"^\s*[•\-–—*]\s+", "", title)
    title = re.sub(r"^\s*\d+[\.)]\s*", "", title)
    title = title.strip(" \t\n\r")
    for opening, closing in (("«", "»"), ('"', '"'), ("'", "'")):
        if len(title) >= 2 and title.startswith(opening) and title.endswith(closing):
            title = title[1:-1].strip()
            break

    # If the heading is a long explanatory construction, keep the strong title part.
    for sep in (" — ", " – ", " - ", ": "):
        if sep in title:
            left, right = title.split(sep, 1)
            if 8 <= len(left.strip()) <= 58 and len(right.strip()) >= 12:
                title = left.strip()
                break

    title = title.rstrip(".。;；")

    if len(title) > 64:
        cut = title[:64].rsplit(" ", 1)[0].strip()
        title = cut or title[:64].strip()
        title = title.rstrip(",:;—–-")

    if len(title) < 4:
        return fallback
    return title


def _enhance_image_prompt(prompt: str) -> str:
    cleaned = " ".join((prompt or "").split()).strip()
    if not cleaned:
        return ""

    if VISUAL_STYLE_TAIL.lower() in cleaned.lower():
        return cleaned

    return f"{cleaned.rstrip(' .')}. {VISUAL_STYLE_TAIL}"


def _prepare_pollinations_prompt(prompt: str) -> str:
    """Convert the validated internal prompt into a shorter provider-facing prompt.

    The internal visual contract remains strict and verbose for deterministic
    parsing/tests. The image model receives a concise positive scene description
    so prohibited PPE terms do not become accidental visual anchors. The style
    marker replacement also handles legacy compiled prompts truncated at 900
    characters, where the complete VISUAL_STYLE_TAIL is no longer present.
    """
    cleaned = " ".join((prompt or "").split()).strip()
    if not cleaned:
        return ""

    style_retry = bool(VISUAL_STYLE_RETRY_MARKER_RE.search(cleaned))
    if style_retry:
        cleaned = " ".join(VISUAL_STYLE_RETRY_MARKER_RE.sub(" ", cleaned).split()).strip()

    action_retry = bool(VISUAL_ACTION_RETRY_MARKER_RE.search(cleaned))
    if action_retry:
        cleaned = " ".join(VISUAL_ACTION_RETRY_MARKER_RE.sub(" ", cleaned).split()).strip()

    text_retry = bool(VISUAL_TEXT_RETRY_MARKER_RE.search(cleaned))
    if text_retry:
        cleaned = " ".join(VISUAL_TEXT_RETRY_MARKER_RE.sub(" ", cleaned).split()).strip()

    marker_match = OBJECT_SCENE_MARKER_RE.search(cleaned)
    if marker_match:
        # Technical fields never reach the provider.
        cleaned = " ".join(OBJECT_SCENE_MARKER_RE.sub(" ", cleaned).split()).strip()

    if marker_match or cleaned.startswith("Object-only educational still life."):
        if marker_match:
            category = marker_match.group(1)
            variation_id = marker_match.group(2)
        else:
            # Legacy or truncated compiled prompt without the technical marker.
            scene_match = re.search(r"Scene category:\s*([a-z_]+)", cleaned)
            category = scene_match.group(1) if scene_match else "default"
            variation_id = ""
        return build_object_provider_prompt(category, variation_id, style_retry=style_retry)

    provider_style = POLLINATIONS_STYLE_RETRY_TAIL if style_retry else POLLINATIONS_GENERATION_STYLE_TAIL
    # Provider-only: emphasises the action the scene already names, adds nothing.
    action_emphasis = f"{POLLINATIONS_ACTION_RETRY_EMPHASIS} " if action_retry else ""
    text_emphasis = POLLINATIONS_TEXT_RETRY_EMPHASIS if text_retry else ""

    style_marker = "Warm soft editorial illustration"
    if style_marker in cleaned:
        scene_prefix = cleaned.split(style_marker, 1)[0].rstrip(" .")
        return " ".join(f"{scene_prefix}. {action_emphasis}{text_emphasis}{provider_style}".split())

    if style_retry:
        return " ".join(f"{cleaned.rstrip(' .')}. {action_emphasis}{provider_style}".split())

    if text_retry:
        return " ".join(f"{cleaned.rstrip(' .')}. {text_emphasis}{provider_style}".split())

    if action_retry:
        return " ".join(f"{cleaned.rstrip(' .')}. {POLLINATIONS_ACTION_RETRY_EMPHASIS}".split())

    return " ".join(cleaned.split())


def _attach_file_metadata(
    buffer: BytesIO,
    filename: str = "cover.png",
    mime_type: str = "image/png",
) -> BytesIO:
    buffer.seek(0)
    buffer.name = filename  # type: ignore[attr-defined]
    buffer.mime_type = mime_type  # type: ignore[attr-defined]
    return buffer


def _build_aspect_preserved_cover(img: Image.Image) -> BytesIO:
    base = img.convert("RGB")
    target_size = (POLLINATIONS_WIDTH, POLLINATIONS_HEIGHT)

    source_aspect = base.width / max(1, base.height)
    target_aspect = POLLINATIONS_WIDTH / max(1, POLLINATIONS_HEIGHT)
    aspect_delta = abs(source_aspect - target_aspect) / target_aspect

    if aspect_delta <= POLLINATIONS_NEAR_ASPECT_TOLERANCE:
        full_frame = ImageOps.fit(base, target_size, method=Image.Resampling.LANCZOS)
        buffer = BytesIO()
        full_frame.save(buffer, format="PNG", optimize=True)
        return _attach_file_metadata(buffer, filename="cover_ai.png", mime_type="image/png")

    background = ImageOps.fit(
        base,
        target_size,
        method=Image.Resampling.LANCZOS,
    )
    background = background.filter(ImageFilter.GaussianBlur(POLLINATIONS_BLUR_RADIUS))

    foreground_box = (
        max(1, POLLINATIONS_WIDTH * POLLINATIONS_FOREGROUND_SCALE_PERCENT // 100),
        max(1, POLLINATIONS_HEIGHT * POLLINATIONS_FOREGROUND_SCALE_PERCENT // 100),
    )
    foreground = ImageOps.contain(
        base,
        foreground_box,
        method=Image.Resampling.LANCZOS,
    )

    x = (POLLINATIONS_WIDTH - foreground.width) // 2
    y = (POLLINATIONS_HEIGHT - foreground.height) // 2
    background.paste(foreground, (x, y))

    buffer = BytesIO()
    background.save(buffer, format="PNG", optimize=True)
    return _attach_file_metadata(buffer, filename="cover_ai.png", mime_type="image/png")


def _normalize_pollinations_image(raw_bytes: bytes) -> BytesIO:
    with Image.open(BytesIO(raw_bytes)) as img:
        return _build_aspect_preserved_cover(img)


def _pollinations_request_once(
    prompt: str,
    token: str = "",
    timeout_seconds: int = POLLINATIONS_TIMEOUT_SECONDS,
) -> BytesIO:
    cleaned_prompt = _prepare_pollinations_prompt(prompt)
    if not cleaned_prompt:
        raise PollinationsImageError("empty_image_prompt", retryable=False)

    encoded_prompt = quote(cleaned_prompt, safe="")
    url = f"https://gen.pollinations.ai/image/{encoded_prompt}"
    # The seed is derived from the internal prompt, which still carries the
    # technical variation marker. That keeps retries visually different without
    # leaking the marker into the provider prompt above.
    seed_source = " ".join((prompt or "").split()).strip() or cleaned_prompt
    stable_seed = int(hashlib.sha256(seed_source.encode("utf-8")).hexdigest()[:8], 16) % 2147483647

    params = {
        "model": POLLINATIONS_MODEL,
        "width": str(POLLINATIONS_GEN_WIDTH),
        "height": str(POLLINATIONS_GEN_HEIGHT),
        "safe": "true",
        "private": "true",
        "enhance": "false",
        "seed": str(stable_seed),
    }
    request_headers = dict(HEADERS)
    if token:
        request_headers["Authorization"] = f"Bearer {token}"

    try:
        response = requests.get(
            url,
            params=params,
            headers=request_headers,
            timeout=timeout_seconds,
        )
    except (requests.Timeout, requests.ConnectionError, requests.exceptions.ChunkedEncodingError) as e:
        raise PollinationsImageError(
            f"pollinations_request_failed:{_short_log_message(e)}",
            retryable=True,
            exception_type=e.__class__.__name__,
        ) from e
    except requests.RequestException as e:
        raise PollinationsImageError(
            f"pollinations_request_failed:{_short_log_message(e)}",
            retryable=False,
            exception_type=e.__class__.__name__,
        ) from e

    content_type = response.headers.get("Content-Type", "")
    body_hint = _response_body_hint(response.content)

    if response.status_code >= 400:
        retryable = _is_retryable_status(response.status_code, body_hint)
        raise PollinationsImageError(
            f"pollinations_http_error:status={response.status_code}:content_type={content_type}:body={body_hint}",
            status_code=response.status_code,
            content_type=content_type,
            body_hint=body_hint,
            retryable=retryable,
            exception_type="HTTPError",
        )

    ok, reason = validate_generated_image_bytes(
        response.content,
        content_type,
    )
    if not ok:
        normalized_content_type = (content_type or "").split(";", 1)[0].strip().lower()
        rejected_bytes = response.content if normalized_content_type.startswith("image/") else b""
        validation_reason = (reason or "").split(":", 1)[0].strip() or "validation_rejected"
        raise PollinationsImageError(
            f"invalid_pollinations_image:{validation_reason}:content_type={normalized_content_type or 'unknown'}",
            status_code=response.status_code,
            content_type=normalized_content_type,
            body_hint=body_hint,
            retryable=False,
            exception_type="InvalidImage",
            validation_reason=validation_reason,
            rejected_bytes=rejected_bytes,
        )

    return _normalize_pollinations_image(response.content)


def download_pollinations_image(
    prompt: str,
    token: str = "",
    timeout_seconds: int = POLLINATIONS_TIMEOUT_SECONDS,
) -> BytesIO:
    buffer, _ = download_pollinations_image_with_meta(
        prompt=prompt,
        token=token,
        timeout_seconds=timeout_seconds,
    )
    return buffer


def download_pollinations_image_with_meta(
    prompt: str,
    token: str = "",
    timeout_seconds: int = POLLINATIONS_TIMEOUT_SECONDS,
) -> Tuple[BytesIO, Dict[str, str]]:
    cleaned_prompt = (prompt or "").strip()
    if not cleaned_prompt:
        raise PollinationsImageError("empty_image_prompt", retryable=False)
    provider_prompt = _prepare_pollinations_prompt(cleaned_prompt)

    attempts = 0
    last_error: Exception | None = None

    for attempt in range(1, POLLINATIONS_MAX_RETRIES + 1):
        attempts = attempt
        try:
            buffer = _pollinations_request_once(
                prompt=cleaned_prompt,
                token=token,
                timeout_seconds=timeout_seconds,
            )
            return buffer, {
                "attempts_used": str(attempts),
                "retryable_error": "False",
                "final_reason": "ok",
                "pollinations_status": "200",
                "exception_type": "",
                "prompt_len": str(len(provider_prompt)),
                "provider_prompt_len": str(len(provider_prompt)),
            }
        except Exception as e:
            last_error = e
            retryable = _is_retryable_exception(e)
            if not retryable or attempt >= POLLINATIONS_MAX_RETRIES:
                break
            time.sleep(POLLINATIONS_RETRY_SLEEP_SECONDS * attempt)

    if isinstance(last_error, PollinationsImageError):
        reason = last_error.reason
        status = str(last_error.status_code or "")
        retryable_str = str(bool(last_error.retryable))
        exception_type = last_error.exception_type
        content_type = last_error.content_type
        body_hint = last_error.body_hint
        validation_reason = last_error.validation_reason
        rejected_bytes = last_error.rejected_bytes
    else:
        reason = _short_log_message(last_error or "unknown_pollinations_error")
        status = ""
        retryable_str = str(_is_retryable_exception(last_error))
        exception_type = (last_error.__class__.__name__ if last_error else "UnknownError")
        content_type = ""
        body_hint = ""
        validation_reason = ""
        rejected_bytes = b""

    raise PollinationsImageError(
        f"{reason}:attempts={attempts}",
        status_code=int(status) if status.isdigit() else 0,
        content_type=content_type,
        body_hint=body_hint,
        retryable=retryable_str == "True",
        exception_type=exception_type,
        validation_reason=validation_reason,
        rejected_bytes=rejected_bytes,
    )


PARENT_VISUAL_RUBRICS = frozenset(
    {
        "tip_of_day",
        "play_and_speak",
        "question_week",
        "myth_fact",
        "bilingual_corner",
        "bilingual_parents",
    }
)

CHARACTER_ROLE_VISUAL_RUBRICS = frozenset(
    {
        *PARENT_VISUAL_RUBRICS,
        "method_piggybank",
        "age_norms",
    }
)


def build_visual_role_rule(
    rubric_id: str,
    age_descriptor: str = "",
    *,
    adult_required: bool = False,
) -> str:
    rubric = (rubric_id or "").strip().lower()
    age = " ".join((age_descriptor or "").split()).strip()

    if rubric == "method_piggybank":
        return "Exactly one adult speech specialist and exactly one clearly younger child, no other people."
    if rubric == "age_norms":
        child = age or "young child"
        if adult_required:
            return f"Exactly one adult parent and exactly one {child}, no other people."
        return f"Exactly one {child}, no adults and no other people."
    if rubric in PARENT_VISUAL_RUBRICS:
        if age:
            return (
                f"Exactly one adult parent and exactly one {age}, visibly different in age and height, "
                "no other people."
            )
        return "Exactly one adult parent and exactly one clearly younger child, no other people."
    return "Exactly one adult and exactly one clearly younger child, no other people."


def _clean_visual_brief_fragment(value: object, max_len: int) -> str:
    text = " ".join(str(value or "").replace("\r", " ").replace("\n", " ").split()).strip()
    text = text.strip(" \t\"'.,;:-")
    text = re.sub(r"\s+", " ", text)
    if len(text) > max_len:
        text = text[:max_len].rsplit(" ", 1)[0].strip() or text[:max_len].strip()
    return text


def _clean_visual_props(props: Iterable[object]) -> tuple[str, ...]:
    cleaned: list[str] = []
    for value in props:
        prop = _clean_visual_brief_fragment(value, 32).lower()
        if not prop or prop in cleaned:
            continue
        cleaned.append(prop)
        if len(cleaned) >= 3:
            break
    return tuple(cleaned)


# A child-only role rule forbids any adult, so an adult-directed instruction
# ("Show the child ...", "Point to ... and wait for the child ...") contradicts
# the scene: the illustration would have to contain the acting adult.
_CHILD_ONLY_ROLE_RE = re.compile(r"^\s*exactly one\b(?!.*\badult\b).*\bno adults\b", re.IGNORECASE)

_CHILD_SUBJECT_ACTION_RE = re.compile(
    r"^\s*(?:the|a|an|one)\s+(?:[\w-]+\s+){0,3}?(?:child|toddler|baby|infant|preschooler|boy|girl)\b",
    re.IGNORECASE,
)

_ADULT_MENTION_RE = re.compile(
    r"\b(?:parent|adult|mother|father|mom|mum|dad|caregiver|grown-?up|teacher|specialist|therapist)\b",
    re.IGNORECASE,
)

# Imperatives addressed to an adult, plus "... the child to ..." constructions.
_ADULT_DIRECTED_ACTION_RE = re.compile(
    r"\b(?:the\s+child|them|him|her)\s+to\b"
    r"|\b(?:show|give|hand|offer|read|ask|tell|encourage|invite|prompt|help|praise|model|wait|repeat)\s+"
    r"(?:the\s+child|them|him|her)\b"
    r"|^\s*(?:point|show|give|hand|offer|read|ask|tell|encourage|invite|prompt|help|praise|model|name|hold|wait|"
    r"repeat|say|place|put|sing|count|let)\b",
    re.IGNORECASE,
)

# Ordered: the first intent found in the original action wins.
_CHILD_ONLY_ACTION_VERBS = (
    (re.compile(r"\bpoint(?:s|ing|ed)?\b", re.IGNORECASE), "points to"),
    (re.compile(r"\b(?:stack|build|sort|arrange|nest)(?:s|ing|ed)?\b", re.IGNORECASE), "plays with"),
    (re.compile(r"\b(?:read|look|watch|see|show)(?:s|ing|ed)?\b|\bpicture\b|\bbook\b", re.IGNORECASE), "looks at"),
    (re.compile(r"\b(?:give|gives|giving|given|hand|hands|offer|offers|hold|holds|take|takes|bring|brings)\b", re.IGNORECASE), "holds"),
)

_CHILD_SPEECH_CUE_RE = re.compile(
    r"\b(?:say|says|saying|said|name|names|naming|word|words|phrase|phrases|repeat|repeats|talk|talks|speak|speaks|"
    r"tell|tells|answer|answers|babble|babbles)\b",
    re.IGNORECASE,
)

_CHILD_ONLY_SPEECH_CLAUSE = "while saying a simple word or short two-word phrase"


def _child_only_visual_subject(role_rule: str, age_descriptor: str) -> str:
    descriptor = _clean_visual_brief_fragment(age_descriptor, 48)
    if not descriptor:
        match = re.search(r"exactly one\s+(.+?)\s*(?:,|$)", role_rule or "", flags=re.IGNORECASE)
        descriptor = _clean_visual_brief_fragment(match.group(1) if match else "", 48)
    return f"The {descriptor}" if descriptor else "The young child"


def _child_only_visual_object(props: Iterable[str]) -> str:
    for prop in props:
        cleaned = _clean_visual_brief_fragment(prop, 32).lower()
        if cleaned:
            # Reuse an already validated prop so the rewrite cannot introduce a
            # prop the post never mentioned.
            return f"the {cleaned}"
    return "a familiar everyday object"


def _normalize_child_only_visual_action(
    action: str,
    *,
    role_rule: str,
    age_descriptor: str,
    props: Iterable[str],
) -> str:
    """Rewrite an adult-directed instruction as the child's own visible action.

    Only applies to child-only scenes, where the role rule forbids adults. The
    result keeps the original intent (pointing, holding, looking, speaking) but
    never asks for an adult, readable text, or a developmental claim.
    """
    cleaned = _clean_visual_brief_fragment(action, 280)
    if not cleaned or not _CHILD_ONLY_ROLE_RE.search(role_rule or ""):
        return cleaned

    mentions_adult = bool(_ADULT_MENTION_RE.search(cleaned))
    if _CHILD_SUBJECT_ACTION_RE.match(cleaned) and not mentions_adult:
        return cleaned
    if not mentions_adult and not _ADULT_DIRECTED_ACTION_RE.search(cleaned):
        return cleaned

    verb = "holds"
    for pattern, child_verb in _CHILD_ONLY_ACTION_VERBS:
        if pattern.search(cleaned):
            verb = child_verb
            break

    subject = _child_only_visual_subject(role_rule, age_descriptor)
    rewritten = f"{subject} {verb} {_child_only_visual_object(props)}"
    if _CHILD_SPEECH_CUE_RE.search(cleaned):
        rewritten = f"{rewritten} {_CHILD_ONLY_SPEECH_CLAUSE}"
    return _clean_visual_brief_fragment(rewritten, 280)


def _compile_visual_prompt(brief: VisualBrief) -> str:
    role_rule = _clean_visual_brief_fragment(brief.role_rule, VISUAL_ROLE_RULE_MAX_CHARS)
    action = _normalize_child_only_visual_action(
        brief.action,
        role_rule=role_rule,
        age_descriptor=brief.age_descriptor,
        props=brief.props,
    )
    action = _clean_visual_brief_fragment(action, 280)
    setting = _clean_visual_brief_fragment(brief.setting, 120) or "simple uncluttered play area"
    props = _clean_visual_props(brief.props)
    if not role_rule or not action:
        return ""

    role_sentence = f"{role_rule.rstrip('.')}."
    props_text = ", ".join(props) if props else "none"
    role_lower = role_rule.lower()
    has_child_subject = any(
        descriptor in role_lower
        for descriptor in ("child", "toddler")
    )
    requires_adult_and_child = (
        role_lower.startswith("exactly one adult ")
        and " and exactly one " in role_lower
        and has_child_subject
    )
    shot = "medium two-shot" if requires_adult_and_child else "medium shot"
    camera = VISUAL_CAMERA_TEMPLATE.format(shot=shot)
    prompt = (
        f"{role_sentence} "
        f"Action: {action}; allowed props: {props_text}. "
        f"{setting.capitalize()}, {camera}. "
        f"{VISUAL_STYLE_TAIL}"
    )
    if len(prompt) <= 900:
        return prompt

    shorter_action = _clean_visual_brief_fragment(action, 180)
    return (
        f"{role_sentence} "
        f"Action: {shorter_action}; allowed props: {props_text}. "
        f"{setting.capitalize()}, {camera}. "
        f"{VISUAL_STYLE_TAIL}"
    )[:900].rstrip()


# The child descriptors production can actually build (see build_visual_role_rule
# and the age extraction in llm_generator). Bounded on purpose: an open ".+?"
# span between "exactly one" and the descriptor swallowed the adult role.
VISUAL_AGE_DESCRIPTOR_RE = re.compile(
    r"exactly one\s+(?P<age>(?:\d{1,2}-year-old\s+)?"
    r"(?:toddler|preschool child|school-age child|young child|clearly younger child|child))\b",
    flags=re.IGNORECASE,
)


def _parse_compiled_visual_prompt(prompt: str, rubric_id: str = "") -> VisualBrief | None:
    cleaned = " ".join((prompt or "").split()).strip()
    marker = "Warm soft editorial illustration"
    pattern = re.compile(
        rf"^(?P<role>.+?\.)\s+Action:\s*(?P<action>.+?);\s*allowed props:\s*"
        rf"(?P<props>.+?)\.\s+(?P<setting>.+?)\.\s+{re.escape(marker)}",
        flags=re.IGNORECASE,
    )
    match = pattern.search(cleaned)
    if not match:
        return None

    props_raw = match.group("props").strip()
    props = () if props_raw.lower() == "none" else _clean_visual_props(props_raw.split(","))
    role_rule = match.group("role").strip()
    # Take the last "exactly one <child descriptor>": in a parent role the first
    # "exactly one" introduces the adult, and a greedy span between them used to
    # swallow "adult parent and exactly one ..." into the descriptor.
    age_matches = list(VISUAL_AGE_DESCRIPTOR_RE.finditer(role_rule))
    age_descriptor = age_matches[-1].group("age").strip() if age_matches else ""
    setting = match.group("setting").split(", eye-level", 1)[0].strip()
    return VisualBrief(
        rubric_id=(rubric_id or "").strip().lower(),
        role_rule=role_rule,
        age_descriptor=age_descriptor,
        setting=setting,
        action=match.group("action").strip(),
        props=props,
    )


def _known_visual_props_in_action(action: str) -> set[str]:
    text = (action or "").lower()
    patterns = (
        ("picture cards", r"\bpicture\s+cards?\b"),
        ("toy car", r"\btoy\s+cars?\b"),
        ("light indicator", r"\blight\s+indicators?\b"),
        ("book", r"\b(?:(?:a|the|one)\s+books?|page\s+in\s+(?:a|the)\s+book)\b"),
        ("picture", r"\b(?:a|the|one|matching)\s+pictures?\b(?!\s+cards?\b)"),
        ("toy", r"\btoys?\b(?!\s+cars?\b)"),
        ("ball", r"\bballs?\b"),
        ("mirror", r"\b(?:a|the)\s+mirrors?\b"),
        ("tablet", r"\btablets?\b"),
        ("computer", r"\bcomputers?\b"),
        ("headphones", r"\bheadphones?\b"),
        ("notebook", r"\bnotebooks?\b"),
        ("cup", r"\bcups?\b"),
        ("water", r"\bwater\b"),
        ("drum", r"\bdrums?\b"),
        ("tambourine", r"\btambourines?\b"),
        ("metronome", r"\bmetronomes?\b"),
        ("pencil", r"\bpencils?\b"),
        ("paper", r"\bpaper\b"),
        (
            "blocks",
            r"\b(?:(?:toy|wooden|building|colored)\s+blocks|(?:stacks?|sorts?|arranges?)\s+(?:the\s+)?blocks)\b",
        ),
        ("puzzle", r"\bpuzzles?\b"),
    )
    return {label for label, pattern in patterns if re.search(pattern, text)}


def _validate_compiled_visual_prompt(
    prompt: str,
    rubric_id: str,
    *,
    allowed_props: Iterable[str] | None = None,
) -> tuple[bool, str]:
    cleaned = " ".join((prompt or "").split()).strip()
    if not cleaned:
        return False, "empty"
    if len(cleaned) > 900:
        return False, "too_long"

    brief = _parse_compiled_visual_prompt(cleaned, rubric_id=rubric_id)
    if brief is None:
        return False, "invalid_visual_brief"
    if not cleaned.startswith(brief.role_rule):
        return False, "role_rule_not_first"
    if len(brief.action) < 8:
        return False, "missing_action"

    rubric = (rubric_id or "").strip().lower()
    role = brief.role_rule.lower()
    if rubric in PARENT_VISUAL_RUBRICS:
        if not role.startswith("exactly one adult parent and exactly one "):
            return False, "invalid_parent_roles"
        if not re.search(r"(?:toddler|preschool child|school-age child|young child|clearly younger child)", role):
            return False, "invalid_parent_child_descriptor"
    elif rubric == "method_piggybank":
        if "exactly one adult speech specialist" not in role or "exactly one clearly younger child" not in role:
            return False, "invalid_method_roles"
    elif rubric == "age_norms":
        valid_child_only = role.startswith("exactly one ") and "no adults" in role
        valid_with_adult = role.startswith("exactly one adult parent and exactly one ")
        if not (valid_child_only or valid_with_adult):
            return False, "invalid_age_norm_roles"

    prompt_lower = cleaned.lower()
    contradictions = (
        "two adults",
        "two women",
        "family group",
        "classroom group",
        "siblings",
        "background people",
    )
    if any(phrase in prompt_lower for phrase in contradictions):
        return False, "contradictory_roles"

    action_lower = brief.action.lower()
    if rubric in PARENT_VISUAL_RUBRICS and re.search(
        r"\b(?:speech specialist|speech therapist|therapist|teacher|second adult|mother\s+and\s+(?:the\s+)?father)\b",
        action_lower,
    ):
        return False, "action_role_mismatch"
    if rubric == "method_piggybank" and re.search(
        r"\b(?:parent|mother|father|family)\b",
        action_lower,
    ):
        return False, "action_role_mismatch"
    if re.search(r"\b(?:written text|random letters|logo|watermark)\b", action_lower):
        return False, "visual_text_instruction"
    if re.search(r"\b(?:oral probe|speech probe|spatula|tongue depressor|intraoral tool|spoon)\b", prompt_lower):
        return False, "risky_oral_tool"
    if len(brief.props) > 3:
        return False, "too_many_props"
    if not _known_visual_props_in_action(brief.action).issubset(set(brief.props)):
        return False, "action_unsupported_visual_prop"
    if allowed_props is not None:
        allowed = {str(prop).strip().lower() for prop in allowed_props if str(prop).strip()}
        if not set(brief.props).issubset(allowed):
            return False, "unsupported_visual_prop"
    return True, "ok"


def _build_visual_qa_expected_brief(prompt: str, rubric_id: str) -> str:
    brief = _parse_compiled_visual_prompt(prompt, rubric_id=rubric_id)
    if brief is None:
        return f"Expected roles: {_visual_people_rule(rubric_id)}\nExpected action: {prompt[:240]}\nAllowed props: none"
    props = ", ".join(brief.props) if brief.props else "none"
    return (
        f"Expected roles: {brief.role_rule}\n"
        f"Expected action: {brief.action}\n"
        f"Allowed props: {props}"
    )


def _visual_people_rule(rubric_id: str) -> str:
    return build_visual_role_rule(rubric_id)


def _visual_people_limit(rubric_id: str) -> int:
    return {
        "method_piggybank": 2,
        "tip_of_day": 2,
        "play_and_speak": 2,
        "question_week": 2,
        "myth_fact": 2,
        "bilingual_corner": 2,
        "bilingual_parents": 2,
        "age_norms": 2,
    }.get((rubric_id or "").strip().lower(), 2)


def _visual_qa_required_rubrics() -> set[str]:
    raw = os.getenv("VISUAL_QA_REQUIRED_RUBRICS", VISUAL_QA_REQUIRED_RUBRICS_DEFAULT)
    return {
        item.strip().lower()
        for item in re.split(r"[,;\s]+", raw or "")
        if item.strip()
    }


def _visual_qa_is_required(rubric_id: str) -> bool:
    return (rubric_id or "").strip().lower() in _visual_qa_required_rubrics()


def _coerce_people_count(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def _visual_count_value(result: Dict[str, object], key: str) -> int | None:
    return _coerce_people_count(result.get(key))


def _coerce_bool(value: object) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in {0, 1}:
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "yes", "1"}:
            return True
        if normalized in {"false", "no", "0"}:
            return False
    return None


VISUAL_QA_HARD_REASONS = frozenset(
    {
        "too_many_people",
        "ghosted_figure",
        "duplicate_figure",
        "merged_people",
        "partial_human_figure",
        "action_mismatch",
        "action_match_unknown",
        "adult_only_scene",
        "stretched_face",
        "stretched_body",
        "widened_torso",
        "horizontal_stretch",
        "missing_required_child",
        "too_many_adults",
        "wrong_character_roles",
        "character_counts_unknown",
        "character_roles_unknown",
        "human_text_detected",
        "human_text_unknown",
        "human_ui_artifact_detected",
        "human_ui_artifact_unknown",
        "style_mismatch",
        "style_match_unknown",
        "deformed_hands",
        "extra_limbs",
        "missing_limbs",
        "panoramic_distortion",
        "unexpected_ppe",
        "object_contains_person",
        "object_counts_unknown",
        "object_contains_text",
        "object_text_unknown",
        "object_style_mismatch",
        "object_style_unknown",
        "object_topic_mismatch",
    }
)


def _normalize_visual_qa_reason(value: object) -> str:
    return re.sub(r"[\s-]+", "_", str(value or "").strip().lower())


def _enforce_production_human_character_roles(result: Dict[str, object]) -> Dict[str, object]:
    """Fail closed when production human QA cannot verify Expected roles.

    This gate is intentionally applied only inside evaluate_visual_quality for
    qa_mode=human. Custom/offline QA callables keep their legacy contract.
    """
    normalized = {**result}
    if str(normalized.get("status", "")).strip().lower() == "skipped":
        return normalized

    role_match = _coerce_bool(normalized.get("character_roles_match"))
    normalized["character_roles_match"] = role_match if role_match is not None else "unknown"
    reason = _normalize_visual_qa_reason(normalized.get("reason"))

    if reason in VISUAL_QA_HARD_REASONS:
        return normalized
    if role_match is False:
        normalized.update({"status": "fail", "pass": False, "reason": "wrong_character_roles"})
    elif role_match is None and bool(normalized.get("pass", False)):
        normalized.update({"status": "fail", "pass": False, "reason": "character_roles_unknown"})
    return normalized


def _enforce_production_human_action(result: Dict[str, object]) -> Dict[str, object]:
    """Fail closed when production human QA cannot verify the exact Expected action.

    Applied only after the production human role gate. Custom/offline QA callables
    and object QA keep their existing contracts.
    """
    normalized = {**result}
    if str(normalized.get("status", "")).strip().lower() == "skipped":
        return normalized

    action_match = _coerce_bool(normalized.get("action_match"))
    normalized["action_match"] = action_match if action_match is not None else "unknown"
    reason = _normalize_visual_qa_reason(normalized.get("reason"))

    # Existing hard failures — especially the P3A role verdicts — keep priority.
    if reason in VISUAL_QA_HARD_REASONS:
        return normalized
    if action_match is False:
        normalized.update({"status": "fail", "pass": False, "reason": "action_mismatch"})
    elif action_match is None and bool(normalized.get("pass", False)):
        normalized.update({"status": "fail", "pass": False, "reason": "action_match_unknown"})
    return normalized


def _enforce_production_human_surface_quality(result: Dict[str, object]) -> Dict[str, object]:
    """Fail closed on production human roles, action, text, UI, and style."""
    normalized = _enforce_production_human_character_roles(result)
    normalized = _enforce_production_human_action(normalized)
    if str(normalized.get("status", "")).strip().lower() == "skipped":
        return normalized

    text_detected = _coerce_bool(normalized.get("text_detected"))
    ui_artifact_detected = _coerce_bool(normalized.get("ui_artifact_detected"))
    style_match = _coerce_bool(normalized.get("illustration_style_match"))
    normalized["text_detected"] = text_detected if text_detected is not None else "unknown"
    normalized["ui_artifact_detected"] = (
        ui_artifact_detected if ui_artifact_detected is not None else "unknown"
    )
    normalized["illustration_style_match"] = style_match if style_match is not None else "unknown"
    reason = _normalize_visual_qa_reason(normalized.get("reason"))

    if reason in VISUAL_QA_HARD_REASONS:
        return normalized
    if text_detected is True:
        normalized.update({"status": "fail", "pass": False, "reason": "human_text_detected"})
    elif text_detected is None and bool(normalized.get("pass", False)):
        normalized.update({"status": "fail", "pass": False, "reason": "human_text_unknown"})
    elif ui_artifact_detected is True:
        normalized.update({"status": "fail", "pass": False, "reason": "human_ui_artifact_detected"})
    elif ui_artifact_detected is None and bool(normalized.get("pass", False)):
        normalized.update({"status": "fail", "pass": False, "reason": "human_ui_artifact_unknown"})
    elif style_match is False:
        normalized.update({"status": "fail", "pass": False, "reason": "style_mismatch"})
    elif style_match is None and bool(normalized.get("pass", False)):
        normalized.update({"status": "fail", "pass": False, "reason": "style_match_unknown"})
    return normalized


def _enforce_visual_qa_hard_failures(result: Dict[str, object], rubric_id: str) -> Dict[str, object]:
    rubric = (rubric_id or "").strip().lower()
    qa_status = str(result.get("status", "")).strip().lower()
    reason = _normalize_visual_qa_reason(result.get("reason"))
    normalized = {**result, "reason": reason}
    if reason in VISUAL_QA_HARD_REASONS:
        normalized["status"] = "fail"
        normalized["pass"] = False

    ppe_detected = _coerce_bool(result.get("ppe_detected"))
    if ppe_detected is not None:
        normalized["ppe_detected"] = ppe_detected
    if ppe_detected is True:
        normalized.update({"status": "fail", "pass": False, "reason": "unexpected_ppe"})

    people_count = _coerce_people_count(result.get("people_count"))
    if people_count is not None and people_count > _visual_people_limit(rubric_id):
        normalized.update(
            {
                "status": "fail",
                "pass": False,
                "reason": "too_many_people",
            }
        )
    adult_count = _visual_count_value(result, "adult_count")
    child_count = _visual_count_value(result, "child_count")
    if adult_count is not None:
        normalized["adult_count"] = adult_count
    if child_count is not None:
        normalized["child_count"] = child_count

    if (
        qa_status == "pass"
        and rubric in CHARACTER_ROLE_VISUAL_RUBRICS
        and (adult_count is None or child_count is None)
    ):
        normalized.update(
            {
                "status": "fail",
                "pass": False,
                "reason": "character_counts_unknown",
            }
        )

    if normalized.get("reason") not in {"too_many_people", "character_counts_unknown", "unexpected_ppe"}:
        requires_exact_adult_child = rubric == "method_piggybank" or rubric in PARENT_VISUAL_RUBRICS
        if requires_exact_adult_child and child_count == 0:
            normalized.update({"status": "fail", "pass": False, "reason": "missing_required_child"})
        elif requires_exact_adult_child and adult_count is not None and adult_count > 1:
            normalized.update({"status": "fail", "pass": False, "reason": "too_many_adults"})
        elif requires_exact_adult_child and (
            (adult_count is not None and adult_count != 1) or (child_count is not None and child_count != 1)
        ):
            normalized.update({"status": "fail", "pass": False, "reason": "wrong_character_roles"})
        elif rubric == "age_norms":
            if child_count == 0 and adult_count is not None and adult_count > 0:
                normalized.update({"status": "fail", "pass": False, "reason": "adult_only_scene"})
            elif adult_count is not None and adult_count > 1:
                normalized.update({"status": "fail", "pass": False, "reason": "too_many_adults"})
            elif child_count is not None and child_count > 1:
                normalized.update({"status": "fail", "pass": False, "reason": "wrong_character_roles"})
    return normalized


# QA reasons that mean "the picture is not a hand-painted illustration".
# The single human retry stays a retry: only its style contract is sharpened.
VISUAL_STYLE_RETRY_REASONS = frozenset(
    {
        "photorealistic_imagery",
        "photorealistic",
        "photorealistic_image",
        "photorealistic_style",
        "photographic_style",
        "stock_photo_style",
        "wrong_art_style",
        "style_mismatch",
        "object_style_mismatch",
        "glossy_digital_art",
        "realistic_3d_render",
    }
)

_STYLE_RETRY_REASON_HINTS = ("photoreal", "photograph", "stock_photo", "style_mismatch", "3d_render", "cgi", "glossy")


def _is_visual_style_retry_reason(reason: str) -> bool:
    normalized = _normalize_visual_qa_reason(reason)
    if not normalized:
        return False
    if normalized in VISUAL_STYLE_RETRY_REASONS:
        return True
    return any(hint in normalized for hint in _STYLE_RETRY_REASON_HINTS)


def _insert_role_clarifier(base: str, clarifier: str) -> str:
    for tail in (", no adults and no other people", ", no other people"):
        index = base.lower().rfind(tail)
        if index != -1:
            return f"{base[:index]}, {clarifier}{base[index:]}."
    return f"{base}, {clarifier}."


def _role_rule_for_wrong_character_roles(role_rule: str, rubric_id: str) -> str:
    """Sharpen the role rule itself instead of polluting the educational action.

    Keeps the prefixes `_validate_compiled_visual_prompt` and the shot selector
    rely on, and never adds an adult to a child-only scene.
    """
    del rubric_id
    base = " ".join((role_rule or "").split()).strip().rstrip(".")
    if not base:
        return role_rule

    if "no adults" in base.lower():
        candidates = ("clearly childlike height and body proportions",)
    else:
        base = re.sub(
            r"visibly different in age and height",
            "visibly different in age, height, face and body proportions",
            base,
            flags=re.IGNORECASE,
        )
        pair = "the adult unmistakably mature and the child clearly smaller and childlike"
        if "visibly different in age," in base.lower():
            candidates = (pair,)
        else:
            # Longest first; the compiled role rule is clipped at
            # VISUAL_ROLE_RULE_MAX_CHARS and must keep its "no other people" tail.
            candidates = (
                f"{pair}, visibly different in age, height, face and body proportions",
                "the adult unmistakably mature, the child clearly smaller and childlike, "
                "differing in age, height, face and body proportions",
                pair,
            )

    strengthened = _insert_role_clarifier(base, candidates[-1])
    for clarifier in candidates:
        candidate = _insert_role_clarifier(base, clarifier)
        if len(candidate) <= VISUAL_ROLE_RULE_MAX_CHARS:
            return candidate
    return strengthened


def build_visual_retry_prompt(
    prompt: str,
    rubric_id: str = "",
    audience: str = "",
    qa_reason: str = "",
    adult_count: object = "unknown",
    child_count: object = "unknown",
    expected_action: str = "",
) -> str:
    del audience, adult_count, child_count
    brief = _parse_compiled_visual_prompt(prompt, rubric_id=rubric_id)
    if brief is None:
        raw_action = expected_action or prompt
        for style_tail in (VISUAL_STYLE_TAIL, POLLINATIONS_GENERATION_STYLE_TAIL):
            if style_tail.lower() in raw_action.lower():
                raw_action = re.split(re.escape(style_tail), raw_action, maxsplit=1, flags=re.IGNORECASE)[0]
        action = _clean_visual_brief_fragment(raw_action, 280)
        brief = VisualBrief(
            rubric_id=(rubric_id or "").strip().lower(),
            role_rule=build_visual_role_rule(rubric_id),
            age_descriptor="",
            setting=(
                "simple uncluttered speech therapy room"
                if (rubric_id or "").strip().lower() == "method_piggybank"
                else "simple uncluttered home play area"
            ),
            action=action,
            props=(),
        )

    reason = _normalize_visual_qa_reason(qa_reason)
    action = _clean_visual_brief_fragment(expected_action or brief.action, 260)
    correction = ""
    if reason == "missing_required_child":
        correction = "Show one unmistakably young child with clearly childlike height and proportions"
    elif reason in {"too_many_adults", "adult_only_scene"}:
        subject = "specialist" if (rubric_id or "").strip().lower() == "method_piggybank" else "parent"
        correction = f"Remove every additional adult so only one adult {subject} is visible"
    elif reason == "character_counts_unknown":
        correction = "Show both unobstructed figures separately with visible heads and upper bodies"
    elif reason in {"horizontal_stretch", "stretched_body", "widened_torso"}:
        correction = "Keep normal body width and a non-panoramic composition"
    elif reason == "deformed_hands":
        correction = "Keep hands simple and naturally posed, away from the camera and outside the main focal point"
    elif reason in {
        "too_many_people",
        "duplicate_figure",
        "ghosted_figure",
        "partial_human_figure",
    }:
        correction = (
            "Show exactly the required subjects against an empty setting without reflections, portraits, silhouettes "
            "or human-shaped decorations"
        )

    if reason in {"action_mismatch", "action_match_unknown"}:
        retry_action = action
    elif correction:
        retry_action = f"{action}, and {correction[0].lower() + correction[1:]}"
    else:
        retry_action = action

    # #539: a PPE correction belongs to the scene, not the expected action.
    # Keep the educational action byte-identical for the retry QA brief.
    retry_setting = brief.setting
    if reason == "unexpected_ppe":
        retry_setting = f"{brief.setting}, ordinary casual indoor clothing"

    # Role problems are corrected in the role rule; style problems are corrected
    # in the provider style tail. Neither rewrites the educational action.
    retry_role_rule = brief.role_rule
    if reason in {"wrong_character_roles", "character_roles_unknown"}:
        retry_role_rule = _role_rule_for_wrong_character_roles(brief.role_rule, brief.rubric_id or rubric_id)

    retry_brief = VisualBrief(
        rubric_id=brief.rubric_id,
        role_rule=retry_role_rule,
        age_descriptor=brief.age_descriptor,
        setting=retry_setting,
        action=retry_action,
        props=brief.props[:3],
    )
    retry_prompt = _compile_visual_prompt(retry_brief)
    if retry_prompt and _is_visual_style_retry_reason(reason):
        retry_prompt = f"{retry_prompt} {VISUAL_STYLE_RETRY_MARKER}"
    if retry_prompt and reason in VISUAL_ACTION_RETRY_REASONS:
        retry_prompt = f"{retry_prompt} {VISUAL_ACTION_RETRY_MARKER}"
    if retry_prompt and reason in VISUAL_TEXT_RETRY_REASONS:
        retry_prompt = f"{retry_prompt} {VISUAL_TEXT_RETRY_MARKER}"
    return retry_prompt


def _visual_qa_text(payload: Dict[str, object]) -> str:
    candidates = payload.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        return ""
    first = candidates[0]
    if not isinstance(first, dict):
        return ""
    content = first.get("content")
    if not isinstance(content, dict):
        return ""
    parts = content.get("parts")
    if not isinstance(parts, list):
        return ""
    return " ".join(
        str(part.get("text", ""))
        for part in parts
        if isinstance(part, dict) and part.get("text")
    ).strip()


def _parse_visual_qa_response(text: str) -> Dict[str, object]:
    match = re.search(r"\{.*\}", text or "", flags=re.DOTALL)
    if not match:
        return {
            "status": "skipped",
            "pass": True,
            "reason": "invalid_qa_response",
            "people_count": "unknown",
            "adult_count": "unknown",
            "child_count": "unknown",
            "ppe_detected": "unknown",
            "text_detected": "unknown",
            "ui_artifact_detected": "unknown",
            "illustration_style_match": "unknown",
        }
    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {
            "status": "skipped",
            "pass": True,
            "reason": "invalid_qa_response",
            "people_count": "unknown",
            "adult_count": "unknown",
            "child_count": "unknown",
            "ppe_detected": "unknown",
            "text_detected": "unknown",
            "ui_artifact_detected": "unknown",
            "illustration_style_match": "unknown",
        }
    if not isinstance(parsed, dict) or "pass" not in parsed:
        return {
            "status": "skipped",
            "pass": True,
            "reason": "invalid_qa_response",
            "people_count": "unknown",
            "adult_count": "unknown",
            "child_count": "unknown",
            "ppe_detected": "unknown",
            "text_detected": "unknown",
            "ui_artifact_detected": "unknown",
            "illustration_style_match": "unknown",
        }
    passed = parsed.get("pass")
    if isinstance(passed, str):
        passed = passed.strip().lower() in {"true", "yes", "pass", "passed"}
    else:
        passed = bool(passed)
    people_count = parsed.get("people_count", "unknown")
    if not isinstance(people_count, (int, str)) or isinstance(people_count, bool):
        people_count = "unknown"
    adult_count = parsed.get("adult_count", "unknown")
    if not isinstance(adult_count, (int, str)) or isinstance(adult_count, bool):
        adult_count = "unknown"
    child_count = parsed.get("child_count", "unknown")
    if not isinstance(child_count, (int, str)) or isinstance(child_count, bool):
        child_count = "unknown"
    ppe_detected = _coerce_bool(parsed.get("ppe_detected"))
    text_detected = _coerce_bool(parsed.get("text_detected"))
    ui_artifact_detected = _coerce_bool(parsed.get("ui_artifact_detected"))
    style_match = _coerce_bool(parsed.get("illustration_style_match"))
    role_match_present = "character_roles_match" in parsed
    role_match = _coerce_bool(parsed.get("character_roles_match")) if role_match_present else None
    action_match_present = "action_match" in parsed
    action_match = _coerce_bool(parsed.get("action_match")) if action_match_present else None
    topic_present = "object_topic_match" in parsed
    topic_match = _coerce_bool(parsed.get("object_topic_match")) if topic_present else None
    normalized = {
        "status": "pass" if passed else "fail",
        "pass": passed,
        "reason": _normalize_visual_qa_reason(parsed.get("reason") or ("ok" if passed else "visual_quality_rejected")),
        "people_count": people_count,
        "adult_count": adult_count,
        "child_count": child_count,
        "ppe_detected": ppe_detected if ppe_detected is not None else "unknown",
        "text_detected": text_detected if text_detected is not None else "unknown",
        "ui_artifact_detected": (
            ui_artifact_detected if ui_artifact_detected is not None else "unknown"
        ),
        "illustration_style_match": style_match if style_match is not None else "unknown",
    }
    if role_match_present:
        normalized["character_roles_match"] = role_match if role_match is not None else "unknown"
    if action_match_present:
        normalized["action_match"] = action_match if action_match is not None else "unknown"
    if topic_present:
        normalized["object_topic_match"] = topic_match if topic_match is not None else "unknown"
    return normalized


def _visual_qa_key_candidates(explicit_key: str = "") -> tuple[tuple[str, str], ...]:
    candidates = (
        ("explicit", explicit_key),
        ("visual_qa", os.getenv("GEMINI_VISUAL_QA_API_KEY", "")),
        ("general", os.getenv("GEMINI_API_KEY", "")),
    )
    seen: set[str] = set()
    unique: list[tuple[str, str]] = []
    for source_name, raw_key in candidates:
        api_key = (raw_key or "").strip()
        if not api_key or api_key in seen:
            continue
        seen.add(api_key)
        unique.append((source_name, api_key))
    return tuple(unique)


def _runtime_visual_qa_key_candidates(explicit_key: str = "") -> tuple[tuple[str, str], ...]:
    """Prefer the general key when run_publisher passed the same known dedicated QA key explicitly.

    Production currently passes GEMINI_VISUAL_QA_API_KEY as the explicit key. If
    that value is also the dedicated env key, trying it first only adds a known
    403 before the general key. Direct callers without an explicit key retain the
    historical order and test contract.
    """
    candidates = list(_visual_qa_key_candidates(explicit_key))
    explicit = (explicit_key or "").strip()
    dedicated = os.getenv("GEMINI_VISUAL_QA_API_KEY", "").strip()
    general = os.getenv("GEMINI_API_KEY", "").strip()
    if explicit and dedicated and general and explicit == dedicated:
        candidates.sort(key=lambda item: (0 if item[0] == "general" else 1))
    return tuple(candidates)


def _visual_qa_model_candidates(primary_model: str = "") -> tuple[str, ...]:
    seen: set[str] = set()
    candidates: list[str] = []
    for raw_model in (
        primary_model or GEMINI_VISUAL_QA_MODEL,
        GEMINI_VISUAL_QA_FALLBACK_MODEL,
    ):
        model = (raw_model or "").strip()
        if not model or model in seen:
            continue
        seen.add(model)
        candidates.append(model)
    return tuple(candidates)


def _visual_qa_model_unavailable(status_code: int, response_text: str) -> bool:
    text = (response_text or "").lower()
    return status_code in {404, 503} or (
        status_code == 400
        and any(
            marker in text
            for marker in ("model", "not found", "decommissioned", "unsupported", "does not exist")
        )
    )


def _is_primary_visual_qa_model(model: str) -> bool:
    """True when `model` is the configured primary visual QA model."""

    return (model or "").strip() == (GEMINI_VISUAL_QA_MODEL or "").strip()


class _VisualQABuildCircuit:
    """Per-build memory of primary visual-QA model unavailability.

    One instance lives inside a single `build_post_visual` invocation and is
    threaded through that build's QA cycles (human, human retry, required-QA
    fallback, object #1, object #2). Once the configured primary model proves
    technically unavailable, later cycles in the SAME build start directly on
    the existing fallback model instead of paying the primary timeout again.

    The object is deliberately local: no module global, no ContextVar, no
    publisher-run state, no DB, no cache. It dies when the build returns, so a
    new build always tries the primary model again.

    It is model-selection state only. It never turns a missing or failing QA
    verdict into an accepted image -- every AI visual still needs a real
    verdict from an available QA model.
    """

    __slots__ = ("primary_unavailable", "primary_unavailable_reason")

    def __init__(self) -> None:
        self.primary_unavailable: bool = False
        self.primary_unavailable_reason: str = ""

    def mark_primary_unavailable(self, reason: str) -> None:
        if self.primary_unavailable:
            return
        self.primary_unavailable = True
        self.primary_unavailable_reason = (reason or "").strip() or "unavailable"
        print(
            f"[VISUAL][QA_CIRCUIT_OPEN] model={GEMINI_VISUAL_QA_MODEL} "
            f"trigger={self.primary_unavailable_reason}",
            flush=True,
        )


def _visual_qa_key_metadata(
    source_name: str = "",
    attempts: int = 0,
    fallback_used: bool = False,
    fallback_trigger: str = "",
) -> Dict[str, str]:
    metadata = {
        "qa_key_source": source_name,
        "qa_key_attempts": str(attempts),
        "qa_key_fallback_used": str(bool(fallback_used)),
        "qa_key_fallback_trigger": fallback_trigger,
    }
    metadata.update(
        {
            "human_qa_key_source": source_name,
            "human_qa_key_attempts": str(attempts),
            "human_qa_key_fallback_used": str(bool(fallback_used)),
            "human_qa_key_fallback_trigger": fallback_trigger,
        }
    )
    return metadata


def evaluate_visual_quality(
    image_buffer: BytesIO,
    rubric_id: str = "",
    audience: str = "",
    gemini_api_key: str = "",
    model: str = GEMINI_VISUAL_QA_MODEL,
    expected_prompt: str = "",
    qa_mode: str = "human",
    _allow_model_fallback: bool = True,
    _enforce_human_surface_contract: bool = False,
    _build_circuit: "_VisualQABuildCircuit | None" = None,
) -> Dict[str, object]:
    """Run Gemini QA for an AI cover; missing QA credentials are non-blocking."""
    key_candidates = _runtime_visual_qa_key_candidates(gemini_api_key)
    if not key_candidates:
        return {
            "status": "skipped",
            "pass": True,
            "reason": "gemini_key_missing",
            "people_count": "unknown",
            "adult_count": "unknown",
            "child_count": "unknown",
            "ppe_detected": "unknown",
            "text_detected": "unknown",
            **_visual_qa_key_metadata(),
        }

    explicit = (gemini_api_key or "").strip()
    dedicated = os.getenv("GEMINI_VISUAL_QA_API_KEY", "").strip()
    if explicit and dedicated and explicit == dedicated and key_candidates and key_candidates[0][0] == "general":
        print("[VISUAL][QA_KEY_ORDER] primary=general reason=dedicated_visual_key_explicit", flush=True)

    object_only = (qa_mode or "").strip().lower() == "object"
    expected_roles_match = re.search(r"Expected roles:\s*([^\n]+)", expected_prompt or "", flags=re.IGNORECASE)
    expected_roles = expected_roles_match.group(1).strip() if expected_roles_match else _visual_people_rule(rubric_id)

    if object_only:
        semantic_instruction = ""
        if expected_prompt:
            semantic_instruction = (
                "Also return object_topic_match (boolean). Set object_topic_match=true only when at least one clearly recognizable "
                "dominant visible object belongs to the Allowed props or expected object category and no dominant unrelated object "
                "replaces the expected scene. Set object_topic_match=false for generic abstract shapes, unrecognizable blobs, "
                "unrelated stationery, or other dominant objects outside the expected category. Use reason object_topic_mismatch "
                "when this visual correspondence fails. "
                f"Expected object brief: {expected_prompt}. "
            )
        qa_prompt = (
            "Inspect this educational illustration. Return JSON only with keys pass (boolean), reason (short string), "
            "people_count (integer or unknown), adult_count (integer or unknown), child_count (integer or unknown), "
            "ppe_detected (boolean), text_detected (boolean), and illustration_style_match (boolean). "
            "Set illustration_style_match=true only when the image is visibly illustrated rather than photographed: "
            "a 2D hand-painted watercolor and gouache editorial illustration with subtle watercolor paper texture, "
            "warm muted pastel palette, soft natural light, a gentle child-friendly educational mood, and painterly "
            "edges and illustrated shapes instead of photographic surfaces. "
            "Set illustration_style_match=false for photorealistic photography, product or studio product photography, "
            "realistic photographic still life, realistic 3D render, glossy CGI or glossy digital rendering, "
            "stock-photo appearance, or any other clearly non-illustrative visual style. "
            "Pass only if people_count=0, adult_count=0, child_count=0; no human face, head, body, hand, silhouette, reflection, "
            "or partial human figure is visible; no medical or industrial protective equipment or unrelated uniform is visible; "
            "no readable text, logo, label, caption, or watermark is visible; and illustration_style_match=true. "
            "Use reason object_contains_person for any human element, unexpected_ppe for protective gear or unrelated uniform, "
            "object_contains_text for readable text/logo/watermark, object_style_mismatch when the artistic style does not "
            "match, and object_counts_unknown if human counts cannot be determined. "
            f"{semantic_instruction}"
            "Do not evaluate the educational topic. Evaluate only visual object/category correspondence from the Expected object brief "
            "when one is supplied; do not judge pedagogical, developmental, or clinical claims."
        )
    else:
        qa_prompt = (
            "You are a strict visual QA checker for a Telegram educational cover. "
            "Return JSON only with keys pass (boolean), reason (short string), people_count (integer or unknown), "
            "adult_count (integer or unknown), child_count (integer or unknown), ppe_detected (boolean), text_detected (boolean), "
            "ui_artifact_detected (boolean), illustration_style_match (boolean), character_roles_match (boolean), "
            "and action_match (boolean). "
            "Set text_detected=true for any readable text, gibberish or pseudo-text, malformed letters or glyphs, "
            "pseudo-Cyrillic or pseudo-Latin, unintended letters or numbers, labels, signs, posters, captions, "
            "subtitles, logos, brand marks, or watermarks. "
            "Set ui_artifact_detected=true for any app or browser frame, button, menu, interface control, "
            "screenshot-like chrome, UI badge, or other visible interface element. "
            "Set illustration_style_match=true only for the required 2D hand-painted watercolor and gouache "
            "editorial illustration with subtle watercolor paper texture, warm muted pastel colors, soft natural "
            "light, a gentle educational mood, and painterly illustrated shapes. "
            "Count adults, children, and all visible people separately. Count every visible human face, head, torso, "
            "reflection, background person, and partially visible person. "
            "A floating head, disconnected torso, silhouette, duplicate, ghosted, merged, or partially formed human figure counts as a person. "
            "Do not ignore small background figures. "
            "Set character_roles_match=true only when every visible person matches Expected roles; counts alone are not enough. "
            "Distinguish an adult parent from an adult speech specialist, and distinguish adults from children. "
            "Required absence of extra people is part of this verdict. If Expected roles include a child age descriptor, "
            "the visible child must be compatible with that descriptor; a visibly incompatible child age means character_roles_match=false. "
            "Use reason wrong_character_roles whenever character_roles_match=false. "
            "Set action_match=true only when the main visible action materially matches the exact Expected action. "
            "Judge the actor, visible action, target/object/prop relationship, and child/adult interaction when it is part of Expected action. "
            "Matching characters or props alone is not enough. Set action_match=false and use reason action_mismatch when the visible action differs. "
            "Do not require visual proof of invisible speech content or the exact spoken word. For articulation or speech exercises, "
            "accept a clearly depicted exercise when the exercise action is evident; reading, drawing, or ordinary conversation does not match "
            "when Expected action is different. "
            "Pass only when the image is a 2D hand-painted watercolor and gouache editorial illustration with subtle paper texture, "
            "warm muted pastel colors, soft natural daylight, a gentle educational mood, clean composition, natural proportions, "
            "and a professional but approachable appearance. Reject photorealistic imagery, 3D renders, anime, glossy digital art, "
            "or styles that do not match this watercolor-and-gouache direction. "
            "Set ppe_detected=true and fail with reason unexpected_ppe if any person wears or the scene prominently contains "
            "a face shield, surgical mask, respirator, hard hat, safety helmet, reflective vest, high-visibility clothing, medical PPE, "
            "industrial PPE, hospital uniform, construction uniform, or lab coat. These items are never expected for this project. "
            "Fail for stretched faces, widened torsos, elongated arms, oversized or deformed hands, extra or missing limbs, "
            "stretched bodies, horizontal stretching, duplicate, ghosted, merged, or partially generated people, cropped main faces, "
            "fish-eye or panoramic distortion, crowded scenes, unrequired background people, text, letters, logos, or watermarks. "
            "For parent rubrics tip_of_day, play_and_speak, question_week, myth_fact, bilingual_corner, and bilingual_parents, "
            "pass only with exactly one adult parent and exactly one clearly younger child, hard maximum 2 people. "
            "For method_piggybank, pass only with exactly one adult speech specialist and exactly one clearly younger child. "
            "For age_norms, require exactly one child and no adult unless Expected roles explicitly require one adult parent. "
            "Use reason action_mismatch when the main visual action or object does not match the expected prompt. "
            "Use reason missing_required_child when a required child is absent, too_many_adults when more than one adult is visible, "
            "wrong_character_roles when the character composition does not match the rubric, and adult_only_scene when only adults are visible. "
            "If Expected roles explicitly require zero people or an object-only still life, pass only when people_count=0, "
            "adult_count=0, child_count=0, ppe_detected=false, and no face, head, body, hand, human silhouette, or human reflection is visible. "
            "For that object-only case use reason object_contains_person for any visible human element and object_counts_unknown if the counts cannot be determined. "
            "Use one of too_many_people, ghosted_figure, duplicate_figure, merged_people, partial_human_figure, action_mismatch, action_match_unknown, "
            "adult_only_scene, missing_required_child, too_many_adults, wrong_character_roles, stretched_face, widened_torso, "
            "stretched_body, horizontal_stretch, deformed_hands, extra_limbs, missing_limbs, panoramic_distortion, unexpected_ppe, "
            "object_contains_person, object_contains_text, or object_counts_unknown when applicable. "
            f"Rubric: {rubric_id or 'unknown'}. Audience: {audience or 'parents'}. {expected_roles} "
            f"Expected visual brief: {expected_prompt or 'not provided'}. "
            "Compare the image separately with Expected roles, Expected action, and Allowed props. "
            "Do not require literal close-up visibility of tongue movements; accept a clear speech or articulation exercise when the action is evident. "
            "For articulation gymnastics, reject an image whose main scene is only reading, drawing, or ordinary conversation. "
            "Do not invent props that are absent from the expected prompt."
        )

    if (
        _build_circuit is not None
        and _build_circuit.primary_unavailable
        and _is_primary_visual_qa_model(model)
    ):
        circuit_candidates = _visual_qa_model_candidates(model)
        if len(circuit_candidates) > 1:
            skipped_model = model
            model = circuit_candidates[1]
            _allow_model_fallback = False
            print(
                f"[VISUAL][QA_CIRCUIT] skip_primary={skipped_model} using={model} "
                f"reason={_build_circuit.primary_unavailable_reason}",
                flush=True,
            )

    image_bytes = image_buffer.getvalue()
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{quote(model, safe='')}:generateContent"
    payload = {
        "contents": [{
            "parts": [
                {"text": qa_prompt},
                {"inline_data": {"mime_type": "image/png", "data": base64.b64encode(image_bytes).decode("ascii")}},
            ]
        }],
        # Gemini 3.7 Flash no longer accepts the legacy temperature/top-p/top-k
        # sampling controls. Keep the structured-output contract and let the
        # stable model use its supported default thinking level.
        "generationConfig": {"responseMimeType": "application/json"},
    }
    max_attempts = min(2, len(key_candidates))
    last_trigger = ""
    for attempt, (source_name, api_key) in enumerate(key_candidates[:max_attempts], start=1):
        try:
            response = requests.post(
                url,
                headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
                json=payload,
                timeout=GEMINI_VISUAL_QA_TIMEOUT_SECONDS,
            )
        except requests.Timeout:
            status_label = "timeout"
            print(f"[VISUAL][QA_KEY] attempt={attempt} source={source_name} status={status_label}", flush=True)
            last_trigger = status_label
            model_candidates = _visual_qa_model_candidates(model)
            if _build_circuit is not None and _is_primary_visual_qa_model(model):
                _build_circuit.mark_primary_unavailable(status_label)
            if _allow_model_fallback and len(model_candidates) > 1:
                fallback_model = model_candidates[1]
                print(
                    f"[VISUAL][QA_MODEL_FALLBACK] from={model} to={fallback_model} "
                    f"trigger={status_label}",
                    flush=True,
                )
                return evaluate_visual_quality(
                    image_buffer,
                    rubric_id=rubric_id,
                    audience=audience,
                    gemini_api_key=gemini_api_key,
                    model=fallback_model,
                    expected_prompt=expected_prompt,
                    qa_mode=qa_mode,
                    _allow_model_fallback=False,
                    _enforce_human_surface_contract=_enforce_human_surface_contract,
                    _build_circuit=_build_circuit,
                )
            if attempt < max_attempts:
                next_source = key_candidates[attempt][0]
                print(
                    f"[VISUAL][QA_KEY_FALLBACK] from={source_name} to={next_source} trigger={status_label}",
                    flush=True,
                )
                continue
            return {
                "status": "skipped",
                "pass": True,
                "reason": "qa_timeout",
                "people_count": "unknown",
                "adult_count": "unknown",
                "child_count": "unknown",
                "ppe_detected": "unknown",
                "text_detected": "unknown",
                **_visual_qa_key_metadata(source_name, attempt, attempt > 1, last_trigger),
            }
        except requests.RequestException as exc:
            status_label = f"network_{exc.__class__.__name__}"
            print(f"[VISUAL][QA_KEY] attempt={attempt} source={source_name} status={status_label}", flush=True)
            last_trigger = status_label
            if attempt < max_attempts:
                next_source = key_candidates[attempt][0]
                print(
                    f"[VISUAL][QA_KEY_FALLBACK] from={source_name} to={next_source} trigger={status_label}",
                    flush=True,
                )
                continue
            return {
                "status": "skipped",
                "pass": True,
                "reason": f"qa_unavailable:{exc.__class__.__name__}",
                "people_count": "unknown",
                "adult_count": "unknown",
                "child_count": "unknown",
                "ppe_detected": "unknown",
                "text_detected": "unknown",
                **_visual_qa_key_metadata(source_name, attempt, attempt > 1, last_trigger),
            }
        except Exception as exc:
            print(
                f"[VISUAL][QA_KEY] attempt={attempt} source={source_name} status=exception_{exc.__class__.__name__}",
                flush=True,
            )
            return {
                "status": "skipped",
                "pass": True,
                "reason": f"qa_unavailable:{exc.__class__.__name__}",
                "people_count": "unknown",
                "adult_count": "unknown",
                "child_count": "unknown",
                "ppe_detected": "unknown",
                "text_detected": "unknown",
                **_visual_qa_key_metadata(source_name, attempt, attempt > 1, "exception"),
            }

        status_code = int(getattr(response, "status_code", 0) or 0)
        if status_code >= 400:
            status_label = f"http_{status_code}"
            print(f"[VISUAL][QA_KEY] attempt={attempt} source={source_name} status={status_label}", flush=True)
            if status_code in {401, 403}:
                print(f"[WARN][VISUAL][QA_KEY] source={source_name} status={status_label}", flush=True)
            response_text = str(getattr(response, "text", "") or "")
            model_candidates = _visual_qa_model_candidates(model)
            # Reuse the existing model-unavailability semantics verbatim: 404,
            # 503, and 400 only when the current model markers match. 401/403/
            # 429/5xx and ordinary 400 stay key-level failures and never open
            # the circuit.
            model_unavailable = _visual_qa_model_unavailable(status_code, response_text)
            if _build_circuit is not None and model_unavailable and _is_primary_visual_qa_model(model):
                _build_circuit.mark_primary_unavailable(status_label)
            if (
                _allow_model_fallback
                and len(model_candidates) > 1
                and model_unavailable
            ):
                fallback_model = model_candidates[1]
                print(
                    f"[VISUAL][QA_MODEL_FALLBACK] from={model} to={fallback_model} "
                    f"trigger={status_label}",
                    flush=True,
                )
                return evaluate_visual_quality(
                    image_buffer,
                    rubric_id=rubric_id,
                    audience=audience,
                    gemini_api_key=gemini_api_key,
                    model=fallback_model,
                    expected_prompt=expected_prompt,
                    qa_mode=qa_mode,
                    _allow_model_fallback=False,
                    _enforce_human_surface_contract=_enforce_human_surface_contract,
                    _build_circuit=_build_circuit,
                )
            retryable_key_failure = status_code in {401, 403, 429} or 500 <= status_code <= 599
            last_trigger = status_label
            if retryable_key_failure and attempt < max_attempts:
                next_source = key_candidates[attempt][0]
                print(
                    f"[VISUAL][QA_KEY_FALLBACK] from={source_name} to={next_source} trigger={status_label}",
                    flush=True,
                )
                continue
            return {
                "status": "skipped",
                "pass": True,
                "reason": f"qa_http_{status_code}",
                "people_count": "unknown",
                "adult_count": "unknown",
                "child_count": "unknown",
                "ppe_detected": "unknown",
                "text_detected": "unknown",
                **_visual_qa_key_metadata(source_name, attempt, attempt > 1, last_trigger),
            }

        try:
            parsed = _parse_visual_qa_response(_visual_qa_text(response.json()))
        except Exception as exc:
            return {
                "status": "skipped",
                "pass": True,
                "reason": f"qa_unavailable:{exc.__class__.__name__}",
                "people_count": "unknown",
                "adult_count": "unknown",
                "child_count": "unknown",
                "ppe_detected": "unknown",
                "text_detected": "unknown",
                **_visual_qa_key_metadata(source_name, attempt, attempt > 1, "invalid_response"),
            }
        if object_only and expected_prompt and "object_topic_match" not in parsed:
            parsed["object_topic_match"] = "unknown"
        if not object_only:
            parsed = _enforce_visual_qa_hard_failures(parsed, rubric_id)
            if _enforce_human_surface_contract:
                parsed = _enforce_production_human_surface_quality(parsed)
            else:
                parsed = _enforce_production_human_character_roles(parsed)
                parsed = _enforce_production_human_action(parsed)
        normalized = _enforce_visual_qa_hard_failures(parsed, rubric_id)
        normalized.update(_visual_qa_key_metadata(source_name, attempt, attempt > 1, last_trigger))
        print(
            f"[VISUAL][QA_KEY] attempt={attempt} source={source_name} "
            f"status={normalized.get('status', 'skipped')}",
            flush=True,
        )
        return normalized

    return {
        "status": "skipped",
        "pass": True,
        "reason": "qa_unavailable",
        "people_count": "unknown",
        "adult_count": "unknown",
        "child_count": "unknown",
        "ppe_detected": "unknown",
        "text_detected": "unknown",
        **_visual_qa_key_metadata(),
    }


def _safe_visual_qa(
    qa_fn: Callable[..., Dict[str, object]],
    image_buffer: BytesIO,
    rubric_id: str,
    audience: str,
    expected_prompt: str = "",
    visual_qa_api_key: str = "",
    _build_circuit: "_VisualQABuildCircuit | None" = None,
) -> Dict[str, object]:
    try:
        qa_kwargs = {
            "rubric_id": rubric_id,
            "audience": audience,
            "expected_prompt": expected_prompt,
            "gemini_api_key": visual_qa_api_key,
        }
        # Injected test/caller evaluators keep their existing signature: the
        # private circuit parameter is only passed to the production evaluator.
        if qa_fn is evaluate_visual_quality:
            qa_kwargs["_enforce_human_surface_contract"] = True
            qa_kwargs["_build_circuit"] = _build_circuit
        result = qa_fn(image_buffer, **qa_kwargs)
    except Exception as exc:
        result = {
            "status": "skipped",
            "pass": True,
            "reason": f"qa_unavailable:{exc.__class__.__name__}",
            "people_count": "unknown",
            "adult_count": "unknown",
            "child_count": "unknown",
            "ppe_detected": "unknown",
        }
    if not isinstance(result, dict):
        return {
            "status": "skipped",
            "pass": True,
            "reason": "invalid_qa_result",
            "people_count": "unknown",
            "adult_count": "unknown",
            "child_count": "unknown",
            "ppe_detected": "unknown",
        }
    normalized = {
        "status": str(result.get("status") or ("pass" if result.get("pass", True) else "fail")),
        "pass": bool(result.get("pass", True)),
        "reason": str(result.get("reason") or "ok"),
        "people_count": result.get("people_count", "unknown"),
        "adult_count": result.get("adult_count", "unknown"),
        "child_count": result.get("child_count", "unknown"),
        "ppe_detected": result.get("ppe_detected", "unknown"),
        "human_qa_key_source": str(result.get("human_qa_key_source", "")),
        "human_qa_key_attempts": str(result.get("human_qa_key_attempts", "0")),
        "human_qa_key_fallback_used": str(result.get("human_qa_key_fallback_used", "False")),
        "human_qa_key_fallback_trigger": str(result.get("human_qa_key_fallback_trigger", "")),
        "qa_key_source": str(result.get("qa_key_source", result.get("human_qa_key_source", ""))),
        "qa_key_attempts": str(result.get("qa_key_attempts", result.get("human_qa_key_attempts", "0"))),
        "qa_key_fallback_used": str(
            result.get("qa_key_fallback_used", result.get("human_qa_key_fallback_used", "False"))
        ),
        "qa_key_fallback_trigger": str(
            result.get("qa_key_fallback_trigger", result.get("human_qa_key_fallback_trigger", ""))
        ),
    }
    if "character_roles_match" in result:
        normalized["character_roles_match"] = result.get("character_roles_match", "unknown")
    if "action_match" in result:
        normalized["action_match"] = result.get("action_match", "unknown")
    if "text_detected" in result:
        normalized["text_detected"] = result.get("text_detected", "unknown")
    if "ui_artifact_detected" in result:
        normalized["ui_artifact_detected"] = result.get("ui_artifact_detected", "unknown")
    if "illustration_style_match" in result:
        normalized["illustration_style_match"] = result.get("illustration_style_match", "unknown")
    if "object_topic_match" in result:
        normalized["object_topic_match"] = result.get("object_topic_match", "unknown")
    return _enforce_visual_qa_hard_failures(normalized, rubric_id)


def _visual_qa_passed(result: Dict[str, object]) -> bool:
    return bool(result.get("pass", False)) and result.get("status") != "fail"


def _visual_qa_skipped(result: Dict[str, object]) -> bool:
    return str(result.get("status", "")).strip().lower() == "skipped"


def _enforce_object_visual_qa(result: Dict[str, object]) -> Dict[str, object]:
    normalized = {**result}
    reason = _normalize_visual_qa_reason(result.get("reason"))
    normalized["reason"] = reason

    people_count = _coerce_people_count(result.get("people_count"))
    adult_count = _coerce_people_count(result.get("adult_count"))
    child_count = _coerce_people_count(result.get("child_count"))
    ppe_detected = _coerce_bool(result.get("ppe_detected"))
    has_text_field = "text_detected" in result
    text_detected = _coerce_bool(result.get("text_detected")) if has_text_field else None
    # Absent or unverifiable style verdicts stay None so the check below fails closed.
    style_match = _coerce_bool(result.get("illustration_style_match"))
    has_topic_field = "object_topic_match" in result
    topic_match = _coerce_bool(result.get("object_topic_match")) if has_topic_field else None

    if people_count is not None:
        normalized["people_count"] = people_count
    if adult_count is not None:
        normalized["adult_count"] = adult_count
    if child_count is not None:
        normalized["child_count"] = child_count
    if ppe_detected is not None:
        normalized["ppe_detected"] = ppe_detected
    if has_text_field and text_detected is not None:
        normalized["text_detected"] = text_detected
    normalized["illustration_style_match"] = style_match if style_match is not None else "unknown"
    if has_topic_field:
        normalized["object_topic_match"] = topic_match if topic_match is not None else "unknown"

    if ppe_detected is True:
        normalized.update({"status": "fail", "pass": False, "reason": "unexpected_ppe"})
        return normalized

    if has_text_field and text_detected is True:
        normalized.update({"status": "fail", "pass": False, "reason": "object_contains_text"})
        return normalized
    if has_text_field and text_detected is None:
        normalized.update({"status": "fail", "pass": False, "reason": "object_text_unknown"})
        return normalized

    if people_count is None or adult_count is None or child_count is None or ppe_detected is None:
        normalized.update({"status": "fail", "pass": False, "reason": "object_counts_unknown"})
        return normalized

    if people_count != 0 or adult_count != 0 or child_count != 0:
        normalized.update({"status": "fail", "pass": False, "reason": "object_contains_person"})
        return normalized

    # The channel style is mandatory for object covers too: a photorealistic or
    # CGI still life is safe on people/PPE/text and would otherwise publish.
    if style_match is False:
        normalized.update({"status": "fail", "pass": False, "reason": "object_style_mismatch"})
        return normalized
    if style_match is None:
        normalized.update({"status": "fail", "pass": False, "reason": "object_style_unknown"})
        return normalized

    # Production object QA supplies this field whenever an expected object brief
    # exists. Custom/offline legacy QA callables that omit the field keep their
    # historical contract; an explicit false or unknown verdict fails closed.
    if has_topic_field and topic_match is not True:
        normalized.update({"status": "fail", "pass": False, "reason": "object_topic_mismatch"})
        return normalized

    if reason in VISUAL_QA_HARD_REASONS:
        normalized.update({"status": "fail", "pass": False})
        return normalized

    if str(normalized.get("status", "")).strip().lower() != "pass" or not bool(normalized.get("pass", False)):
        normalized.update({"status": "fail", "pass": False})
    return normalized


def _safe_object_visual_qa(
    qa_fn: Callable[..., Dict[str, object]],
    image_buffer: BytesIO,
    *,
    audience: str,
    category: str,
    visual_qa_api_key: str = "",
    _build_circuit: "_VisualQABuildCircuit | None" = None,
) -> Dict[str, object]:
    objects = OBJECT_SCENE_CATEGORIES.get(category, OBJECT_SCENE_CATEGORIES["default"])
    expected_prompt = (
        "Expected roles: zero people, zero adults, zero children; object-only still life.\n"
        "Expected action: show clearly recognizable objects matching the selected object category and allowed props; "
        "generic abstract shapes, unrecognizable blobs, or unrelated dominant objects do not match.\n"
        "Expected style: 2D hand-painted watercolor and gouache illustration, not photography or 3D render.\n"
        f"Allowed props: {objects}"
    )

    if qa_fn is evaluate_visual_quality:
        try:
            result = qa_fn(
                image_buffer,
                rubric_id="",
                audience=audience,
                expected_prompt=expected_prompt,
                gemini_api_key=visual_qa_api_key,
                qa_mode="object",
                _build_circuit=_build_circuit,
            )
        except Exception as exc:
            result = {
                "status": "skipped",
                "pass": True,
                "reason": f"qa_unavailable:{exc.__class__.__name__}",
                "people_count": "unknown",
                "adult_count": "unknown",
                "child_count": "unknown",
                "ppe_detected": "unknown",
                "text_detected": "unknown",
                "illustration_style_match": "unknown",
            }
    else:
        result = _safe_visual_qa(
            qa_fn,
            image_buffer,
            rubric_id="",
            audience=audience,
            expected_prompt=expected_prompt,
            visual_qa_api_key=visual_qa_api_key,
            _build_circuit=_build_circuit,
        )
    return _enforce_object_visual_qa(result)


OBJECT_SCENE_CATEGORIES = {
    # Open books and printed cards are the main source of `object_contains_text`
    # and `object_contains_person` rejections, so this category only allows a
    # closed plain-cover book, blank cards and neutral wooden objects.
    "books_vocab_phrases_stories": (
        "one fully closed children’s book with a completely plain unmarked cover, solid-color blank cards, "
        "small wooden miniatures of everyday objects such as a ball, cup, toy car and apple"
    ),
    "hearing_sounds_music": (
        "toy drum, small bell, wooden rhythm instruments, simple sound-wave shapes without text"
    ),
    # A broad hearing title must not introduce unmentioned bells/drums. These
    # single-prop scenes are permitted only after action AND props agree.
    "hearing_sound_toy_car": "one small plain wooden toy car with smooth unmarked surfaces",
    "hearing_sound_drum": "one small plain toy drum with no label or lettering",
    "hearing_sound_bell": "one simple unmarked small bell",
    "articulation_speech": "tabletop mirror with no human reflection, picture cards, wooden blocks",
    "games_everyday_communication": "basket, ball, wooden blocks, picture cards",
    "bilingual_languages": "two differently colored children’s books, small globe, two empty speech-bubble shapes without text",
    "reading_prep": "picture cards, blank wooden letter-like blocks without readable letters, children’s book, pencil and blank paper",
    "household_routines": "folded T-shirt, small laundry basket, simple cup and plate, kitchen towel, small home storage basket",
    # Reserved for the bounded object retry after an `object_contains_text`
    # rejection: no book, no cards, no letter-like blocks and no pencil/paper,
    # so the scene carries no surface that invites readable or glyph-like text.
    "text_safe_objects": (
        "small wooden and fabric miniatures of everyday objects: a ball, a cup, a toy car, an apple, "
        "a woven basket and a small potted plant"
    ),
    "default": (
        "one fully closed children’s book with a completely plain unmarked cover, solid-color blank cards, "
        "simple wooden toys"
    ),
}

# Extra per-category constraints appended to both the compiled and the provider
# prompt. The guard only carries what the category props above do not already
# state, so the provider prompt stays inside OBJECT_PROVIDER_PROMPT_MAX_CHARS.
OBJECT_SCENE_GUARDS = {
    "books_vocab_phrases_stories": (
        "Book closed, cards blank; miniatures depict everyday objects only. "
        "All surfaces unmarked, no printed words, no glyph-like marks."
    ),
    # Deliberately affirmative: naming the risky props even as negations tends to
    # summon them back into the render, which is exactly what this retry avoids.
    "text_safe_objects": (
        "Solid rounded three-dimensional objects only, no flat printable surfaces; "
        "every surface plain and unmarked, no glyph-like marks."
    ),
    "default": (
        "Book closed, cards blank; all surfaces unmarked, no printed words, no glyph-like marks."
    ),
}

# The single object-QA rejection reason that says the rendered scene itself
# carried readable text. Exactly three text-prone source categories are
# explicitly supported: `reading_prep`, `books_vocab_phrases_stories` and
# `games_everyday_communication`. Only for one of those categories, and only
# after this exact previous object QA reason, may the second (final) object
# attempt be redirected to the text-safe scene. No other category, no other
# rejection reason and no other attempt is affected, and the object attempt
# budget is unchanged.
#
# Run #500 was the production observation that led here, but it is not itself a
# reading_prep publication: its brief was a book/picture scene, and once the
# classifier stopped reading the compiled style tail (see
# `_object_scene_context_semantics`) its clean semantic category is
# `books_vocab_phrases_stories`. Run #501 showed that its correctly classified
# book scene can still fail object QA twice with `object_contains_text`.
OBJECT_TEXT_FAILURE_REASON = "object_contains_text"
OBJECT_TEXT_SAFE_RETRY_SOURCE_CATEGORY = "reading_prep"
OBJECT_TEXT_SAFE_RETRY_BOOK_CATEGORY = "books_vocab_phrases_stories"
# Runs #507 (36586159679) and #509 (36884996239) both reached
# `games_everyday_communication`, whose props carry `picture cards`, and both
# failed object QA with `object_contains_text` (text_detected=True). In #509 the
# second attempt stayed on the same category, so it changed only variation and
# composition while keeping that text-prone prop, and the publication had to fall
# through to the text card. The games category is therefore a third eligible
# source for the SAME exact text failure; nothing else about it changes.
OBJECT_TEXT_SAFE_RETRY_GAMES_CATEGORY = "games_everyday_communication"
OBJECT_TEXT_SAFE_RETRY_CATEGORY = "text_safe_objects"


def _text_safe_object_retry_category(
    derived_category: object,
    previous_object_reason: object,
) -> str:
    """Return the text-safe retry category for a text-prone scene rejection.

    Requires BOTH conditions: the publication was classified as `reading_prep`,
    `books_vocab_phrases_stories` or `games_everyday_communication`, and the
    previous object QA rejected with `object_contains_text`. Returns "" otherwise
    (any other category, any other reason, and a missing/empty reason after a
    generation failure), so the first attempt and every unrelated path keep the
    derived category.
    """
    if str(derived_category or "").strip() not in (
        OBJECT_TEXT_SAFE_RETRY_SOURCE_CATEGORY,
        OBJECT_TEXT_SAFE_RETRY_BOOK_CATEGORY,
        OBJECT_TEXT_SAFE_RETRY_GAMES_CATEGORY,
    ):
        return ""
    if str(previous_object_reason or "").strip() != OBJECT_TEXT_FAILURE_REASON:
        return ""
    return OBJECT_TEXT_SAFE_RETRY_CATEGORY


# Depicted printable surfaces that must never enter a text-safe provider prompt.
# This targets objects drawn in the scene, not the artistic substrate: "subtle
# watercolor paper texture" in OBJECT_PROVIDER_STYLE describes the painting
# medium and is deliberately out of scope here.
OBJECT_TEXT_SAFE_COMPOSITION_BANNED_TOKENS = (
    "paper",
    "page",
    "card",
    "book",
    "sign",
    "label",
    "screen",
    "pencil",
    "letter",
)

# The shared provider pool contains at least one variant that depicts a printable
# surface ("generous blank paper space"), which contradicts the text-safe guard.
# Derive the text-safe pool from the shared one so a later addition there cannot
# silently reintroduce such wording; the literal keeps the pool non-empty.
OBJECT_TEXT_SAFE_PROVIDER_COMPOSITIONS = tuple(
    composition
    for composition in OBJECT_PROVIDER_COMPOSITIONS
    if not any(
        token in composition.lower() for token in OBJECT_TEXT_SAFE_COMPOSITION_BANNED_TOKENS
    )
) or ("calm painted grouping on a plain pastel background",)


OBJECT_SCENE_COMPOSITIONS = (
    "asymmetrical tabletop arrangement with one clear focal object and generous negative space",
    "diagonal flat-lay arrangement with objects separated and no overlap",
    "small shelf vignette with layered depth and a calm uncluttered background",
    "three-quarter tabletop view with one foreground object and two supporting objects",
    "balanced semicircle arrangement with varied object sizes and soft shadows",
    "top-down arrangement with a single accent object offset from center",
)


# `build_post_visual` passes the COMPILED visual prompt as the context hint, and
# every compiled prompt ends with a fixed style tail that says "No readable text
# ... letters ...". The reading markers below look for "read" and "letter", so
# that boilerplate matched "readable"/"letters" and shadowed the publication's
# real semantics with reading_prep (run #500: a book/picture brief classified as
# reading_prep). Classification therefore stops at the style boundary; the same
# literal already marks that boundary in `_prepare_pollinations_prompt` and
# `_parse_compiled_visual_prompt`.
OBJECT_SCENE_CONTEXT_STYLE_MARKER = "Warm soft editorial illustration"


def _object_scene_context_semantics(context_hint: str) -> str:
    """Return only the publication-specific part of a compiled context hint.

    Everything from the style marker onwards is fixed boilerplate, never
    publication semantics. A hint without the marker is returned unchanged, so
    genuine reading words in a title, action or props are still classified.
    """
    text = context_hint or ""
    boundary = text.find(OBJECT_SCENE_CONTEXT_STYLE_MARKER)
    if boundary == -1:
        return text
    return text[:boundary]


def _object_scene_category(title: str, rubric_id: str, context_hint: str = "") -> str:
    del rubric_id
    value = f"{title or ''} {_object_scene_context_semantics(context_hint)}".lower()
    articulation_markers = (
        "артикуля", "положение языка", "движение языка", "язык за зубами", "язык находится за", "губ", "произношение",
        "звукопроизнош", "речевой звук", "speech sound", "pronunciation", "articulation", "tongue position",
        "lip position",
    )
    if any(marker in value for marker in articulation_markers):
        return "articulation_speech"
    bilingual_markers = (
        "билингв", "двуязыч", "два языка", "двух языках", "двух языков", "на двух языках", "домашний язык",
        "родной язык и",
        "multilingual", "bilingual", "two languages", "home language",
    )
    if any(marker in value for marker in bilingual_markers):
        return "bilingual_languages"
    hearing_markers = (
        "слух", "слышит", "слуш", "реакция на звук", "звуковая реакция", "музыка", "ритм", "мелод",
        "песн", "пой", "петь", "колокольчик", "барабан", "hearing", "listen", "listening", "music", "rhythm",
        "melody", "song", "sing", "bell", "drum", "loud sound", "sound reaction",
    )
    if any(marker in value for marker in hearing_markers):
        return "hearing_sounds_music"
    household_markers = (
        "бытов", "бытовые дела", "обычные дела", "обычных дел", "ежедневные дела", "домашние дела", "домашних дел",
        "домашняя рутин", "бытовая рутин", "стир", "одежд", "посуд", "кухн", "уборк", "повседневн",
        "washing machine", "laundry", "household chores", "household routine", "home routine", "daily routine",
        "everyday chores", "everyday tasks", "ordinary chores", "kitchen", "cleaning", "folded t-shirt", "clothes",
    )
    if any(marker in value for marker in household_markers):
        return "household_routines"
    if any(word in value for word in ("чита", "букв", "read", "letter")):
        return "reading_prep"
    if any(word in value for word in ("понимание слов", "слово", "слова", "word understanding", "vocabulary", "words")):
        return "books_vocab_phrases_stories"
    if any(word in value for word in ("игр", "мяч", "game", "общен", "commun")):
        return "games_everyday_communication"
    if any(word in value for word in ("книг", "словар", "фраз", "рассказ", "book", "vocab")):
        return "books_vocab_phrases_stories"
    return "default"


def _object_visual_variation_id(title: str, rubric_id: str, variation_key: str = "") -> str:
    raw = "|".join(
        part.strip().lower()
        for part in (variation_key, rubric_id, title)
        if part and part.strip()
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]


def _object_scene_composition(category: str, variation_id: str) -> str:
    digest = hashlib.sha256(f"{category}|{variation_id}".encode("utf-8")).hexdigest()
    index = int(digest[:8], 16) % len(OBJECT_SCENE_COMPOSITIONS)
    return OBJECT_SCENE_COMPOSITIONS[index]


def _object_provider_composition(category: str, variation_id: str) -> str:
    pool = (
        OBJECT_TEXT_SAFE_PROVIDER_COMPOSITIONS
        if category == OBJECT_TEXT_SAFE_RETRY_CATEGORY
        else OBJECT_PROVIDER_COMPOSITIONS
    )
    digest = hashlib.sha256(f"{category}|{variation_id}".encode("utf-8")).hexdigest()
    index = int(digest[:8], 16) % len(pool)
    return pool[index]


def build_object_provider_prompt(category: str, variation_id: str = "", *, style_retry: bool = False) -> str:
    """Build the short object-only prompt actually sent to the image provider.

    Keeps the channel style and the hard object-only constraints, and stays well
    below the compiled prompt length so the model is not diluted by repetitions
    or internal bookkeeping fields.
    """
    resolved = category if category in OBJECT_SCENE_CATEGORIES else "default"
    objects = OBJECT_SCENE_CATEGORIES[resolved]
    guard = OBJECT_SCENE_GUARDS.get(resolved, "")
    composition = _object_provider_composition(resolved, variation_id)

    def _assemble(scene: str) -> str:
        parts = [OBJECT_PROVIDER_STYLE_RETRY if style_retry else OBJECT_PROVIDER_STYLE, scene]
        if guard:
            parts.append(guard)
        parts.append(OBJECT_PROVIDER_NEGATIVES)
        return " ".join(" ".join(parts).split())

    prompt = _assemble(f"{OBJECT_PROVIDER_SCENE_PREFIX} {objects}, {composition}.")
    if len(prompt) > OBJECT_PROVIDER_PROMPT_MAX_CHARS:
        prompt = _assemble(f"{OBJECT_PROVIDER_SCENE_PREFIX} {objects}.")
    return prompt


def build_object_only_visual_prompt(
    title: str,
    rubric_id: str,
    original_prompt: str = "",
    variation_key: str = "",
    context_hint: str = "",
    category_override: str = "",
) -> str:
    """Build a people-free fallback prompt with stable per-publication variation."""
    del original_prompt
    category = _object_scene_category(title, rubric_id, context_hint=context_hint)
    if category_override and category_override in OBJECT_SCENE_CATEGORIES:
        category = category_override
    objects = OBJECT_SCENE_CATEGORIES[category]
    variation_id = _object_visual_variation_id(title, rubric_id, variation_key)
    composition = _object_scene_composition(category, variation_id)
    guard = OBJECT_SCENE_GUARDS.get(category, "")
    marker = OBJECT_SCENE_MARKER_TEMPLATE.format(category=category, variation_id=variation_id)
    compiled = (
        "Object-only educational still life. No people. No adults. No children. No faces. No hands. "
        "No human figures. No silhouettes. No reflections of people. No text. No letters. No words. "
        "No numbers. No logos. No watermarks. No medical tools. No PPE. No face shield. No surgical mask. "
        "No respirator. No hard hat. No safety helmet. No reflective vest. No high-visibility clothing. "
        "No medical, hospital, industrial, or construction uniforms. Warm soft editorial illustration in a "
        "2D hand-painted watercolor and gouache style, subtle watercolor paper texture, warm muted pastel "
        "palette, soft natural daylight, gentle friendly educational mood, clean simple composition, "
        "professional but approachable. Not photorealistic. No 3D render. No anime. No glossy digital art. "
        "Child-friendly objects. 16:9 landscape. "
        f"Scene category: {category}. Objects: {objects}. Composition: {composition}."
    )
    if guard:
        compiled = f"{compiled} {guard}"
    return f"{compiled} {marker}"


HUMAN_SINGING_ACTION_RE = re.compile(
    r"\b(?:parent|adult|mother|father|mom|dad|caregiver)\b[^.;]{0,40}?\b(?:sings?|is singing|are singing)\b",
    re.IGNORECASE,
)
# An instrument or sound object is exercise material only when the action
# handles it: named, shown, tapped, shaken, played, listened to. The match may
# not cross a clause or reach a merely present object ("a bell rests on the
# shelf", "holding the child's hands, a drum nearby").
SINGING_OBJECT_FOCUS_RE = re.compile(
    r"\b(?:names?|naming|shows?|showing|points? to|pointing to|taps?|tapping|plays?|playing|"
    r"shakes?|shaking|holds?|holding|picks? up|picking up|chooses?|choosing|identifies?|identifying|"
    r"listens? to|listening to|uses?|using|rings?|ringing|strikes?|striking|beats?|beating)\b"
    r"(?:(?!\b(?:and|while|hands?|gestures?|lies|lying|rests?|resting|sits?|sitting|stands?|standing|"
    r"nearby)\b)[^,.;]){0,60}?"
    r"\b(?:instruments?|drums?|bells?|xylophones?|shakers?|rattles?|tambourines?|maracas|pianos?|guitars?|"
    r"whistles?|music (?:player|box)|audio player|speakers?|radio|recordings?|headphones?)\b",
    re.IGNORECASE,
)


def _human_singing_action_requires_text_cover(rubric_id: str, context_hint: str) -> bool:
    """A still life of instruments cannot depict a parent's singing exchange.

    Decided from the structured brief of the compiled prompt: the action must be
    an adult singing, and the action must not handle an instrument or sound
    object (an instrument-naming song keeps its objects). An incidental object,
    or one listed only among the props, is not exercise material.
    """
    if (rubric_id or "").strip().lower() != "play_and_speak":
        return False
    brief = _parse_compiled_visual_prompt(context_hint, rubric_id=rubric_id)
    if brief is None or not HUMAN_SINGING_ACTION_RE.search(brief.action):
        return False
    return not SINGING_OBJECT_FOCUS_RE.search(brief.action)


# Only broad, non-musical question_week titles are scoped. The same headline
# can cover household noises, a drum, or a non-sound exercise; title alone is
# never sufficient evidence for a particular object scene.
QUESTION_WEEK_BROAD_SOUND_TITLE_RE = re.compile(
    r"(?:слыш|слуш|звук|шум|\bsounds?\b|\blisten|\bhear)", re.IGNORECASE
)
QUESTION_WEEK_MUSIC_TITLE_RE = re.compile(
    r"(?:музык|мелод|песн|петь|пой|ритм|колокольчик|барабан|"
    r"\bmusic\b|\bmelod|\bsong|\bsing|\brhythm|\bbell\b|\bdrum\b)",
    re.IGNORECASE,
)
# Obedience is behavioral, not auditory perception. Never reuse the
# legacy instrument fallback for this kind of question-week title.
QUESTION_WEEK_OBEDIENCE_TITLE_RE = re.compile(
    r"\b(?:слушается|слушаются|слушаться|слушался|слушалась|слушались)\b",
    re.IGNORECASE,
)
# Other ways to describe non-compliance must not be treated as hearing games.
QUESTION_WEEK_BEHAVIOR_NOT_LISTENING_RE = re.compile(
    r"\bне\s+слуша(?:ет|ют|л|ла|ли|ть|ешь|ем|ете)\b", re.IGNORECASE,
)
QUESTION_WEEK_SOUND_ACTION_RE = re.compile(
    r"\b(?:listen(?:s|ing)?|hear(?:s|ing)?|sounds?|noises?|imitat(?:e|es|ing)|"
    r"taps?|tapping|beats?|beating|bangs?|banging|rings?|ringing|rattl(?:e|es|ing)|ticking|vroom|beeps?)\b",
    re.IGNORECASE,
)
QUESTION_WEEK_SOUND_PROP_PATTERNS = (
    ("toy car", "hearing_sound_toy_car", r"toy\s+cars?"),
    ("drum", "hearing_sound_drum", r"drums?"),
    ("bell", "hearing_sound_bell", r"bells?"),
)
QUESTION_WEEK_SOUND_OBJECT_VERBS = (
    r"\b(?:rolls?|rolling|pushes?|pushing|shows?|showing|points? to|pointing to|"
    r"taps?|tapping|beats?|beating|bangs?|banging|rings?|ringing|shakes?|shaking|listens? to|listening to|"
    r"hears?|hearing|plays?|playing)\b"
)
# Never reach from a generic action over an unrelated clause or a merely
# present prop ("while a drum rests nearby", "the toy car on the shelf").
QUESTION_WEEK_SOUND_OBJECT_BARRIER = (
    r"\b(?:and|while|hands?|gestures?|lies|lying|rests?|resting|"
    r"sits?|sitting|stands?|standing|nearby)\b"
)
# A mentioned object is not an affirmative action if its controlling verb is
# negated. Check the clause directly before each candidate focus, not the
# entire action: a later affirmative step can still establish the material.
QUESTION_WEEK_NEGATED_OBJECT_FOCUS_RE = re.compile(
    r"\b(?:not(?!\s+only\b)|never|without|cannot|can't|don't|doesn't|didn't|"
    r"won't|wouldn't|shouldn't|mustn't|isn't|aren't|wasn't|weren't|"
    r"avoid(?:s|ed|ing)?|refus(?:e|es|ed|ing)|refrain(?:s|ed|ing)?)\b"
    r"[^,.;]{0,65}$",
    re.IGNORECASE,
)
# These other unperformed-action cues must govern the actual focus verb,
# not an unrelated earlier activity ("parent stops walking as child taps").
QUESTION_WEEK_UNPERFORMED_FOCUS_RE = re.compile(
    r"\b(?:"
    # A subject modifier belongs to 'no one / nobody', not to a later
    # affirmative action ('no one waits while the parent taps a drum').
    r"(?:no\s+(?:one|body|parent|child|adult)|nobody|no-one|neither)"
    r"(?:\s+(?:else|here)|\s+at\s+home)?|"
    r"instead\s+of|rather\s+than|"
    # 'stops all tapping' means no tapping; 'stops to listen' means hearing.
    r"(?:stops?|stopped|stopping|ceases?|ceased|ceasing|quits?|quit|quitting)"
    r"(?:\s+all)?|"
    r"(?:hardly|barely|seldom|rarely|scarcely)(?:\s+if\s+ever)?"
    r")\b(?:\s+(?:ever|even|[a-z]+ly)){0,2}\s*$",
    re.IGNORECASE,
)


def _question_week_sound_object_scene(
    title: str, rubric_id: str, context_hint: str
) -> tuple[str, bool]:
    """Return (specific scene, fail_closed) for broad question_week sound titles.

    A compiled human visual brief is a necessary (not sufficient) proxy for
    the parent exercise: an active material must be in the action AND the
    checked props. Other sounds such as water/clock cannot be safely replaced
    with an invented car/drum scene, so they use the existing text card.
    """
    if (rubric_id or "").strip().lower() != "question_week":
        return "", False
    title_value = (title or "").lower().replace("ё", "е")
    if not QUESTION_WEEK_BROAD_SOUND_TITLE_RE.search(title_value):
        return "", False
    # Only intervene where the legacy classifier would substitute instruments.
    # All other categories and rubrics keep their original routing.
    if _object_scene_category(title, rubric_id, context_hint=context_hint) != "hearing_sounds_music":
        return "", False
    if (QUESTION_WEEK_OBEDIENCE_TITLE_RE.search(title_value)
            or QUESTION_WEEK_BEHAVIOR_NOT_LISTENING_RE.search(title_value)):
        return "", True  # no instrumental still life for non-compliance
    if QUESTION_WEEK_MUSIC_TITLE_RE.search(title_value):
        return "", False  # explicit instrument/song titles keep existing policy

    brief = _parse_compiled_visual_prompt(context_hint, rubric_id=rubric_id)
    if brief is None:
        return "", True
    action = (brief.action or "").lower()
    props = {str(prop).strip().lower() for prop in brief.props}
    if not QUESTION_WEEK_SOUND_ACTION_RE.search(action):
        return "", True

    # Check every supported object mentioned in the action; do not silently
    # select one of two different materials when a single-prop still life
    # cannot represent both. Props alone never establish active use.
    mentioned = [
        (name, scene, pattern) for name, scene, pattern in QUESTION_WEEK_SOUND_PROP_PATTERNS
        if re.search(r"\b" + pattern + r"\b", action)
    ]
    if len(mentioned) != 1:
        return "", True
    name, scene, pattern = mentioned[0]
    if name not in props:
        return "", True
    # Use an overlapping lookahead: "stops playing to listen to a drum" has
    # an unperformed "playing" step but an affirmative "listen to a drum".
    # Without overlap the earlier verb consumes the whole phrase, concealing
    # the later positive sound action and causing a false text cover.
    focus = re.compile(
        r"(?=(" + QUESTION_WEEK_SOUND_OBJECT_VERBS
        + r"(?:(?!" + QUESTION_WEEK_SOUND_OBJECT_BARRIER + r")[^,.;]){0,60}?"
        + r"\b" + pattern + r"\b))",
        re.IGNORECASE,
    )
    for match in focus.finditer(action):
        # A negator affects only its own focus. In "does not tap a drum,
        # but taps a drum", the latter is still a supported positive action.
        clause = re.split(r"[,.;:]|\b(?:and|but|while|then)\b", action[:match.start()])[-1]
        if not (QUESTION_WEEK_NEGATED_OBJECT_FOCUS_RE.search(clause)
                or QUESTION_WEEK_UNPERFORMED_FOCUS_RE.search(clause)):
            return scene, False
    return "", True


def _build_object_visual_fallback(
    *,
    safe_title: str,
    day_key: str,
    fallback_title: str,
    base_meta: Dict[str, str],
    title: str,
    rubric_id: str,
    pollinations_token: str,
    trigger: str,
    audience: str = "",
    visual_qa_fn: Callable[..., Dict[str, object]] | None = None,
    visual_qa_api_key: str = "",
    context_hint: str = "",
    first_qa: Dict[str, object] | None = None,
    retry_qa: Dict[str, object] | None = None,
    _build_circuit: "_VisualQABuildCircuit | None" = None,
    _provider_circuit: _PollinationsBuildCircuit | None = None,
) -> Tuple[BytesIO, Dict[str, str]]:
    provider_circuit = _provider_circuit or _PollinationsBuildCircuit()
    rubric = (rubric_id or "").strip().lower()
    retry_exhausted = retry_qa is not None or str(trigger or "").startswith("visual_retry_failed:")
    singing_requires_text = _human_singing_action_requires_text_cover(rubric, context_hint)
    sound_category, sound_requires_text = _question_week_sound_object_scene(title, rubric, context_hint)
    if provider_circuit.terminal_error is None and (
        (rubric == "method_piggybank" and retry_exhausted) or singing_requires_text or sound_requires_text
    ):
        qa_result = retry_qa or first_qa or {}
        policy_reason = (
            "human_singing_action_requires_text_cover" if singing_requires_text
            else ("question_week_sound_object_ungrounded" if sound_requires_text
                  else "method_piggybank_human_qa_exhausted")
        )
        print(
            f"[VISUAL][TEXT_FALLBACK] trigger={policy_reason} "
            f"last_reason={_short_log_message(trigger)}",
            flush=True,
        )
        fallback = build_fallback_cover_buffer(
            title=safe_title,
            day_key=day_key,
            fallback_title=fallback_title,
            rubric_id=rubric_id,
        )
        return fallback, {
            **base_meta,
            "mode": "text_fallback",
            "text_fallback_used": "True",
            "visual_source": "text_card",
            "fallback_stage": "text",
            "fallback_trigger": str(trigger or "visual_quality_rejected"),
            "reason": str(trigger or "visual_quality_rejected"),
            "final_reason": ("singing_action_object_fallback_not_allowed" if singing_requires_text
                             else ("question_week_sound_object_ungrounded" if sound_requires_text
                                   else "method_piggybank_object_fallback_not_allowed")),
            "fallback_reason": str(trigger or "visual_quality_rejected"),
            "visual_retry_used": str(retry_exhausted) if (singing_requires_text or sound_requires_text) else "True",
            "visual_qa": str(qa_result.get("status", "fail")),
            "visual_qa_status": str(qa_result.get("status", "fail")),
            "visual_qa_reason": str(qa_result.get("reason", trigger or "visual_quality_rejected")),
            "visual_qa_people_count": str(qa_result.get("people_count", "unknown")),
            "visual_qa_adult_count": str(qa_result.get("adult_count", "unknown")),
            "visual_qa_child_count": str(qa_result.get("child_count", "unknown")),
            "visual_qa_ppe_detected": str(qa_result.get("ppe_detected", "unknown")),
            "visual_qa_text_detected": str(qa_result.get("text_detected", "unknown")),
            "visual_qa_attempts": (str(sum(1 for qa in (first_qa, retry_qa) if qa))
                                   if (singing_requires_text or sound_requires_text) else "2"),
            "human_qa_first_status": str((first_qa or {}).get("status", "fail")),
            "human_qa_first_reason": str((first_qa or {}).get("reason", "")),
            "human_qa_retry_status": str((retry_qa or {}).get("status", "fail")),
            "human_qa_retry_reason": str((retry_qa or {}).get("reason", trigger or "visual_retry_failed")),
            "human_qa_key_source": str(qa_result.get("human_qa_key_source", "")),
            "human_qa_key_attempts": str(qa_result.get("human_qa_key_attempts", "0")),
            "human_qa_key_fallback_used": str(qa_result.get("human_qa_key_fallback_used", "False")),
            "human_qa_key_fallback_trigger": str(qa_result.get("human_qa_key_fallback_trigger", "")),
            "object_prompt_used": "False",
            "object_scene_category": "",
            "object_generation_status": "not_run",
            "object_generation_attempts": "0",
            "object_visual_variation": "",
            "object_qa_attempts": "0",
            "object_qa_status": "not_run",
            "object_qa_reason": "object_fallback_not_allowed",
            "object_qa_people_count": "unknown",
            "object_qa_adult_count": "unknown",
            "object_qa_child_count": "unknown",
            "object_qa_ppe_detected": "unknown",
            "object_qa_text_detected": "unknown",
            "object_qa_style_match": "unknown",
        }

    category = sound_category or _object_scene_category(title, rubric_id, context_hint=context_hint)
    key_result = retry_qa or first_qa or {}
    qa_fn = visual_qa_fn or evaluate_visual_quality
    last_object_qa: Dict[str, object] = {}
    last_reason = trigger
    last_exception_type = ""
    last_variation_id = ""
    generation_attempts = 0
    object_qa_attempts = 0
    last_attempt_category = category

    object_attempts = range(1, 3) if provider_circuit.terminal_error is None else ()
    for object_attempt in object_attempts:
        generation_attempts = object_attempt
        attempt_category = category
        if object_attempt > 1:
            retry_category = _text_safe_object_retry_category(
                category, last_object_qa.get("reason", "")
            )
            if retry_category:
                attempt_category = retry_category
        last_attempt_category = attempt_category
        variation_key = f"{day_key}|{rubric_id}|{title}|{trigger}|object_attempt={object_attempt}"
        variation_id = _object_visual_variation_id(title, rubric_id, variation_key)
        last_variation_id = variation_id
        object_prompt = build_object_only_visual_prompt(
            title,
            rubric_id,
            variation_key=variation_key,
            context_hint=context_hint,
            category_override=attempt_category,
        )
        if object_attempt == 2 and last_object_qa.get("reason") == "object_style_mismatch":
            object_prompt = f"{object_prompt} {VISUAL_STYLE_RETRY_MARKER}"
        provider_prompt_len = len(_prepare_pollinations_prompt(object_prompt))
        print(
            f"[VISUAL][OBJECT_FALLBACK] attempt={object_attempt} trigger={_short_log_message(trigger)} "
            f"category={attempt_category} variation={variation_id} provider_prompt_len={provider_prompt_len}",
            flush=True,
        )
        try:
            buffer, object_meta = provider_circuit.download(
                prompt=object_prompt,
                token=pollinations_token,
            )
        except Exception as exc:
            _capture_rejected_image_diagnostic(
                base_meta,
                exc,
                stage="object",
                attempt=object_attempt,
            )
            last_exception_type = exc.__class__.__name__
            last_reason = _short_log_message(getattr(exc, "reason", exc), max_len=220) or "object_generation_failed"
            print(
                f"[VISUAL][OBJECT_FALLBACK] attempt={object_attempt} generation=failed "
                f"reason={_short_log_message(last_reason)}",
                flush=True,
            )
            if provider_circuit.terminal_error is not None:
                break
            continue

        object_qa_attempts += 1
        object_qa = _safe_object_visual_qa(
            qa_fn,
            buffer,
            audience=audience,
            category=attempt_category,
            visual_qa_api_key=visual_qa_api_key,
            _build_circuit=_build_circuit,
        )
        last_object_qa = object_qa
        last_reason = str(object_qa.get("reason", "object_qa_rejected"))
        print(
            f"[VISUAL][OBJECT_QA] attempt={object_attempt} status={object_qa.get('status', 'fail')} "
            f"reason={_short_log_message(last_reason)} "
            f"people_count={object_qa.get('people_count', 'unknown')} "
            f"adult_count={object_qa.get('adult_count', 'unknown')} "
            f"child_count={object_qa.get('child_count', 'unknown')} "
            f"ppe_detected={object_qa.get('ppe_detected', 'unknown')} "
            f"text_detected={object_qa.get('text_detected', 'unknown')} "
            f"illustration_style_match={object_qa.get('illustration_style_match', 'unknown')}",
            flush=True,
        )
        if _visual_qa_passed(object_qa):
            return buffer, {
                **base_meta,
                **object_meta,
                "mode": "ai_object_fallback",
                "text_fallback_used": "False",
                "visual_source": "object_ai",
                "fallback_stage": "object",
                "fallback_trigger": trigger,
                "reason": "object_fallback_success",
                "final_reason": "object_fallback_success",
                "fallback_reason": trigger,
                "object_prompt_used": "True",
                "object_scene_category": attempt_category,
                "object_generation_status": "generated",
                "object_generation_attempts": str(object_attempt),
                "object_visual_variation": variation_id,
                "object_qa_attempts": str(object_attempt),
                "object_qa_status": str(object_qa.get("status", "pass")),
                "object_qa_reason": str(object_qa.get("reason", "ok")),
                "object_qa_people_count": str(object_qa.get("people_count", "unknown")),
                "object_qa_adult_count": str(object_qa.get("adult_count", "unknown")),
                "object_qa_child_count": str(object_qa.get("child_count", "unknown")),
                "object_qa_ppe_detected": str(object_qa.get("ppe_detected", "unknown")),
                "object_qa_text_detected": str(object_qa.get("text_detected", "unknown")),
                "object_qa_style_match": str(object_qa.get("illustration_style_match", "unknown")),
                "object_qa_key_source": str(object_qa.get("qa_key_source", object_qa.get("human_qa_key_source", ""))),
                "object_qa_key_attempts": str(object_qa.get("qa_key_attempts", object_qa.get("human_qa_key_attempts", "0"))),
                "object_qa_key_fallback_used": str(object_qa.get("qa_key_fallback_used", object_qa.get("human_qa_key_fallback_used", "False"))),
                "object_qa_key_fallback_trigger": str(object_qa.get("qa_key_fallback_trigger", object_qa.get("human_qa_key_fallback_trigger", ""))),
                "visual_qa": str(object_qa.get("status", "pass")),
                "visual_qa_status": str(object_qa.get("status", "pass")),
                "visual_qa_reason": str(object_qa.get("reason", "ok")),
                "visual_qa_people_count": str(object_qa.get("people_count", "0")),
                "visual_qa_adult_count": str(object_qa.get("adult_count", "0")),
                "visual_qa_child_count": str(object_qa.get("child_count", "0")),
                "visual_qa_ppe_detected": str(object_qa.get("ppe_detected", "False")),
                "visual_qa_text_detected": str(object_qa.get("text_detected", "unknown")),
                "visual_qa_attempts": str(object_attempt),
                "human_qa_first_status": str((first_qa or {}).get("status", "not_run")),
                "human_qa_first_reason": str((first_qa or {}).get("reason", "")),
                "human_qa_retry_status": str((retry_qa or {}).get("status", "not_run")),
                "human_qa_retry_reason": str((retry_qa or {}).get("reason", "")),
                "human_qa_key_source": str(key_result.get("human_qa_key_source", "")),
                "human_qa_key_attempts": str(key_result.get("human_qa_key_attempts", "0")),
                "human_qa_key_fallback_used": str(key_result.get("human_qa_key_fallback_used", "False")),
                "human_qa_key_fallback_trigger": str(key_result.get("human_qa_key_fallback_trigger", "")),
            }

    terminal_error = provider_circuit.terminal_error
    text_trigger = "object_qa_exhausted"
    if terminal_error is not None:
        last_reason = _short_log_message(terminal_error.reason, max_len=220)
        last_exception_type = terminal_error.exception_type
        text_trigger = "pollinations_insufficient_balance"
    print(
        f"[VISUAL][TEXT_FALLBACK] trigger={text_trigger} category={last_attempt_category if generation_attempts else ''} "
        f"last_reason={_short_log_message(last_reason)}",
        flush=True,
    )
    fallback = build_fallback_cover_buffer(
        title=safe_title, day_key=day_key, fallback_title=fallback_title, rubric_id=rubric_id,
    )
    return fallback, {
        **base_meta,
        "mode": "text_fallback",
        "text_fallback_used": "True",
        "visual_source": "text_card",
        "fallback_stage": "text",
        "fallback_trigger": trigger,
        "reason": _short_log_message(last_reason, max_len=220) or trigger,
        "final_reason": "pollinations_insufficient_balance" if terminal_error else "object_fallback_rejected",
        **({"pollinations_status": "402", "retryable_error": "False"} if terminal_error else {}),
        "fallback_reason": trigger,
        "object_prompt_used": str(bool(generation_attempts)),
        "object_scene_category": last_attempt_category if generation_attempts else "",
        "object_generation_status": (
            "not_run" if not generation_attempts else
            "failed" if terminal_error or not last_object_qa else "rejected"
        ),
        "object_generation_attempts": str(generation_attempts),
        "object_visual_variation": last_variation_id,
        "object_qa_attempts": str(object_qa_attempts if terminal_error else generation_attempts if last_object_qa else 0),
        "object_qa_status": str(last_object_qa.get("status", "not_run")),
        "object_qa_reason": str(last_object_qa.get("reason", last_reason)),
        "object_qa_people_count": str(last_object_qa.get("people_count", "unknown")),
        "object_qa_adult_count": str(last_object_qa.get("adult_count", "unknown")),
        "object_qa_child_count": str(last_object_qa.get("child_count", "unknown")),
        "object_qa_ppe_detected": str(last_object_qa.get("ppe_detected", "unknown")),
        "object_qa_text_detected": str(last_object_qa.get("text_detected", "unknown")),
        "object_qa_style_match": str(last_object_qa.get("illustration_style_match", "unknown")),
        "visual_qa": str(last_object_qa.get("status", "not_run")),
        "visual_qa_status": str(last_object_qa.get("status", "not_run")),
        "visual_qa_reason": str(last_object_qa.get("reason", last_reason)),
        "visual_qa_people_count": str(last_object_qa.get("people_count", "unknown")),
        "visual_qa_adult_count": str(last_object_qa.get("adult_count", "unknown")),
        "visual_qa_child_count": str(last_object_qa.get("child_count", "unknown")),
        "visual_qa_ppe_detected": str(last_object_qa.get("ppe_detected", "unknown")),
        "visual_qa_text_detected": str(last_object_qa.get("text_detected", "unknown")),
        "visual_qa_attempts": str(object_qa_attempts if terminal_error else generation_attempts if last_object_qa else 0),
        "exception_type": last_exception_type,
        "human_qa_first_status": str((first_qa or {}).get("status", "not_run")),
        "human_qa_first_reason": str((first_qa or {}).get("reason", "")),
        "human_qa_retry_status": str((retry_qa or {}).get("status", "not_run")),
        "human_qa_retry_reason": str((retry_qa or {}).get("reason", "")),
        "human_qa_key_source": str(key_result.get("human_qa_key_source", "")),
        "human_qa_key_attempts": str(key_result.get("human_qa_key_attempts", "0")),
        "human_qa_key_fallback_used": str(key_result.get("human_qa_key_fallback_used", "False")),
        "human_qa_key_fallback_trigger": str(key_result.get("human_qa_key_fallback_trigger", "")),
    }


def _fallback_for_required_visual_qa(
    *,
    safe_title: str,
    day_key: str,
    fallback_title: str,
    base_meta: Dict[str, str],
    prompt: str,
    qa_result: Dict[str, object],
    qa_attempts: str,
    download_meta: Dict[str, str] | None = None,
    rubric_id: str = "",
    pollinations_token: str = "",
    audience: str = "",
    visual_qa_fn: Callable[..., Dict[str, object]] | None = None,
    visual_qa_api_key: str = "",
    first_qa: Dict[str, object] | None = None,
    _build_circuit: "_VisualQABuildCircuit | None" = None,
    _provider_circuit: _PollinationsBuildCircuit | None = None,
) -> Tuple[BytesIO, Dict[str, str]]:
    qa_reason = _short_log_message(qa_result.get("reason"), max_len=220)
    print(
        f"[VISUAL_FALLBACK] reason=qa_unavailable_for_required_rubric "
        f"rubric={(rubric_id or '').strip().lower()} qa_reason={qa_reason}",
        flush=True,
    )
    retry_qa = (
        qa_result
        if (rubric_id or "").strip().lower() == "method_piggybank" and str(qa_attempts).strip() == "2"
        else None
    )
    return _build_object_visual_fallback(
        safe_title=safe_title,
        day_key=day_key,
        fallback_title=fallback_title,
        base_meta=base_meta,
        title=safe_title,
        rubric_id=rubric_id,
        pollinations_token=pollinations_token,
        trigger="qa_unavailable_for_required_rubric",
        audience=audience,
        visual_qa_fn=visual_qa_fn,
        visual_qa_api_key=visual_qa_api_key,
        context_hint=prompt,
        first_qa=first_qa or qa_result,
        retry_qa=retry_qa,
        _build_circuit=_build_circuit,
        _provider_circuit=_provider_circuit,
    )


def build_post_visual(
    title: str,
    day_key: str,
    image_prompt: str,
    pollinations_token: str = "",
    fallback_title: str = "Логопедия и дефектология",
    rubric_id: str = "",
    audience: str = "",
    visual_qa_fn: Callable[..., Dict[str, object]] | None = None,
    visual_qa_api_key: str = "",
    capture_rejected_images: bool = False,
) -> Tuple[BytesIO, Dict[str, str]]:
    original_prompt = (image_prompt or "").strip()
    qa_fn = visual_qa_fn or evaluate_visual_quality
    # Transient, build-local. Dies when this call returns, so the next build
    # tries the primary visual QA model again.
    build_circuit = _VisualQABuildCircuit()
    provider_circuit = _PollinationsBuildCircuit()
    prompt = ""
    visual_brief: VisualBrief | None = None
    if original_prompt:
        visual_brief = _parse_compiled_visual_prompt(original_prompt, rubric_id=rubric_id)
        if visual_brief is None:
            visual_brief = VisualBrief(
                rubric_id=(rubric_id or "").strip().lower(),
                role_rule=build_visual_role_rule(rubric_id),
                age_descriptor="",
                setting=(
                    "simple uncluttered speech therapy room"
                    if (rubric_id or "").strip().lower() == "method_piggybank"
                    else "simple uncluttered home play area"
                ),
                action=_clean_visual_brief_fragment(original_prompt, 280),
                props=(),
            )
        prompt = _compile_visual_prompt(visual_brief)
        valid_prompt, _ = _validate_compiled_visual_prompt(prompt, rubric_id)
        if not valid_prompt:
            fallback_action = (
                "the speech specialist guides the child through one clear speech exercise"
                if (rubric_id or "").strip().lower() == "method_piggybank"
                else (
                    "the child performs one clear developmental action"
                    if (rubric_id or "").strip().lower() == "age_norms"
                    else "the adult guides the child through one clear speech activity"
                )
            )
            visual_brief = VisualBrief(
                rubric_id=(rubric_id or "").strip().lower(),
                role_rule=build_visual_role_rule(rubric_id),
                age_descriptor="",
                setting=visual_brief.setting,
                action=fallback_action,
                props=(),
            )
            prompt = _compile_visual_prompt(visual_brief)
    safe_title = sanitize_cover_title(
        _clean_cover_title(title, fallback=fallback_title),
        fallback=fallback_title,
    )
    visual_qa_required = _visual_qa_is_required(rubric_id)

    base_meta = {
        "prompt_len": str(len(prompt)),
        "original_prompt_len": str(len(original_prompt)),
        "has_image_prompt": str(bool(prompt)),
        "has_token": str(bool(pollinations_token)),
        "model": POLLINATIONS_MODEL,
        "gen_size": f"{POLLINATIONS_GEN_WIDTH}x{POLLINATIONS_GEN_HEIGHT}",
        "output_size": f"{POLLINATIONS_WIDTH}x{POLLINATIONS_HEIGHT}",
        "timeout_seconds": str(POLLINATIONS_TIMEOUT_SECONDS),
        "max_retries": str(POLLINATIONS_MAX_RETRIES),
        "title": safe_title,
        "visual_title": safe_title,
        "visual_qa": "not_run",
        "visual_qa_status": "not_run",
        "visual_qa_attempts": "0",
        "visual_qa_ppe_detected": "unknown",
        "visual_qa_text_detected": "unknown",
        "visual_qa_required": str(visual_qa_required),
        "visual_retry_used": "False",
        "text_fallback_used": "False",
        "visual_source": "",
        "fallback_stage": "none",
        "fallback_trigger": "",
        "human_qa_first_status": "not_run",
        "human_qa_first_reason": "",
        "human_qa_retry_status": "not_run",
        "human_qa_retry_reason": "",
        "human_qa_key_source": "",
        "human_qa_key_attempts": "0",
        "human_qa_key_fallback_used": "False",
        "human_qa_key_fallback_trigger": "",
        "object_prompt_used": "False",
        "object_scene_category": "",
        "object_generation_status": "not_run",
        "object_generation_attempts": "0",
        "object_visual_variation": "",
        "object_qa_attempts": "0",
        "object_qa_status": "not_run",
        "object_qa_reason": "",
        "object_qa_people_count": "unknown",
        "object_qa_adult_count": "unknown",
        "object_qa_child_count": "unknown",
        "object_qa_ppe_detected": "unknown",
        "object_qa_text_detected": "unknown",
        "object_qa_style_match": "unknown",
        "visual_brief_roles": visual_brief.role_rule if visual_brief else "",
        "visual_brief_age": visual_brief.age_descriptor if visual_brief else "",
        "visual_brief_action": visual_brief.action if visual_brief else "",
        "visual_brief_props": ", ".join(visual_brief.props) if visual_brief else "",
        "compiled_prompt_len": str(len(prompt)),
        "provider_prompt_len": str(len(_prepare_pollinations_prompt(prompt))) if prompt else "0",
        "visual_retry_target_reason": "",
    }
    if capture_rejected_images:
        base_meta["_rejected_image_diagnostics"] = []

    if prompt:
        print(
            f"[VISUAL_BRIEF] roles={_short_log_message(base_meta['visual_brief_roles'])} "
            f"age={_short_log_message(base_meta['visual_brief_age'])} "
            f"action={_short_log_message(base_meta['visual_brief_action'])} "
            f"props={_short_log_message(base_meta['visual_brief_props'])} "
            f"compiled_prompt_len={len(prompt)} provider_prompt_len={base_meta['provider_prompt_len']}",
            flush=True,
        )
        try:
            buffer, download_meta = provider_circuit.download(
                prompt=prompt,
                token=pollinations_token,
            )
            print(
                f"[VISUAL][HUMAN] status=generated provider_prompt_len={download_meta.get('provider_prompt_len', 'unknown')}",
                flush=True,
            )
            expected_brief = _build_visual_qa_expected_brief(prompt, rubric_id)
            first_qa = _safe_visual_qa(
                qa_fn,
                buffer,
                rubric_id=rubric_id,
                audience=audience,
                expected_prompt=expected_brief,
                visual_qa_api_key=visual_qa_api_key,
                _build_circuit=build_circuit,
            )
            print(
                f"[VISUAL_QA] status={first_qa.get('status')} reason={_short_log_message(first_qa.get('reason'))} "
                f"people_count={first_qa.get('people_count', 'unknown')} "
                f"adult_count={first_qa.get('adult_count', 'unknown')} "
                f"child_count={first_qa.get('child_count', 'unknown')} "
                f"ppe_detected={first_qa.get('ppe_detected', 'unknown')} "
                f"attempt=1 limit={_visual_people_limit(rubric_id)}",
                flush=True,
            )
            print(
                f"[VISUAL][QA] attempt=1 status={first_qa.get('status')} "
                f"reason={_short_log_message(first_qa.get('reason'))}",
                flush=True,
            )
            first_meta = {
                **base_meta,
                **download_meta,
                "mode": "ai_human",
                "text_fallback_used": "False",
                "visual_source": "human_ai",
                "fallback_stage": "none",
                "fallback_trigger": "",
                "reason": f"ok:attempts={download_meta.get('attempts_used', '1')}",
                "visual_qa": str(first_qa.get("status", "skipped")),
                "visual_qa_status": str(first_qa.get("status", "skipped")),
                "visual_qa_reason": str(first_qa.get("reason", "ok")),
                "visual_qa_people_count": str(first_qa.get("people_count", "unknown")),
                "visual_qa_adult_count": str(first_qa.get("adult_count", "unknown")),
                "visual_qa_child_count": str(first_qa.get("child_count", "unknown")),
                "visual_qa_ppe_detected": str(first_qa.get("ppe_detected", "unknown")),
                "visual_qa_text_detected": str(first_qa.get("text_detected", "unknown")),
                "visual_qa_attempts": "1",
                "human_qa_first_status": str(first_qa.get("status", "skipped")),
                "human_qa_first_reason": str(first_qa.get("reason", "ok")),
                "human_qa_retry_status": "not_run",
                "human_qa_retry_reason": "",
                "human_qa_key_source": str(first_qa.get("human_qa_key_source", "")),
                "human_qa_key_attempts": str(first_qa.get("human_qa_key_attempts", "0")),
                "human_qa_key_fallback_used": str(first_qa.get("human_qa_key_fallback_used", "False")),
                "human_qa_key_fallback_trigger": str(first_qa.get("human_qa_key_fallback_trigger", "")),
                "object_prompt_used": "False",
                "object_scene_category": "",
                "object_generation_status": "not_run",
            }
            if _visual_qa_skipped(first_qa):
                return _fallback_for_required_visual_qa(
                    safe_title=safe_title,
                    day_key=day_key,
                    fallback_title=fallback_title,
                    base_meta=base_meta,
                    prompt=prompt,
                    qa_result=first_qa,
                    qa_attempts="1",
                    download_meta=download_meta,
                    rubric_id=rubric_id,
                    pollinations_token=pollinations_token,
                    audience=audience,
                    visual_qa_fn=qa_fn,
                    visual_qa_api_key=visual_qa_api_key,
                    _build_circuit=build_circuit,
                    _provider_circuit=provider_circuit,
                )
            if _visual_qa_passed(first_qa):
                return buffer, first_meta

            retry_reason = str(first_qa.get("reason", "visual_quality_rejected"))
            first_qa_result = first_qa
            retry_prompt = build_visual_retry_prompt(
                prompt,
                rubric_id=rubric_id,
                audience=audience,
                qa_reason=retry_reason,
                adult_count=first_qa.get("adult_count", "unknown"),
                child_count=first_qa.get("child_count", "unknown"),
                expected_action=visual_brief.action if visual_brief else "",
            )
            retry_visual_brief = _parse_compiled_visual_prompt(retry_prompt, rubric_id=rubric_id)
            print(
                f"[VISUAL_RETRY] reason={_short_log_message(first_qa.get('reason'))} attempt=2",
                flush=True,
            )
            print(f"[VISUAL][HUMAN_RETRY] trigger={_short_log_message(retry_reason)}", flush=True)
            try:
                retry_buffer, retry_download_meta = provider_circuit.download(
                    prompt=retry_prompt,
                    token=pollinations_token,
                )
                retry_qa = _safe_visual_qa(
                    qa_fn,
                    retry_buffer,
                    rubric_id=rubric_id,
                    audience=audience,
                    expected_prompt=_build_visual_qa_expected_brief(retry_prompt, rubric_id),
                    visual_qa_api_key=visual_qa_api_key,
                    _build_circuit=build_circuit,
                )
                print(
                    f"[VISUAL_QA] status={retry_qa.get('status')} reason={_short_log_message(retry_qa.get('reason'))} "
                    f"people_count={retry_qa.get('people_count', 'unknown')} "
                    f"adult_count={retry_qa.get('adult_count', 'unknown')} "
                    f"child_count={retry_qa.get('child_count', 'unknown')} "
                    f"ppe_detected={retry_qa.get('ppe_detected', 'unknown')} "
                    f"attempt=2 limit={_visual_people_limit(rubric_id)}",
                    flush=True,
                )
                print(
                    f"[VISUAL][QA] attempt=2 status={retry_qa.get('status')} "
                    f"reason={_short_log_message(retry_qa.get('reason'))}",
                    flush=True,
                )
                retry_meta = {
                    **base_meta,
                    **retry_download_meta,
                    "mode": "ai_human_retry",
                    "text_fallback_used": "False",
                    "visual_source": "human_ai_retry",
                    "fallback_stage": "human_retry",
                    "fallback_trigger": retry_reason,
                    "reason": f"ok:visual_retry:attempts={retry_download_meta.get('attempts_used', '1')}",
                    "visual_retry_used": "True",
                    "visual_qa": str(retry_qa.get("status", "skipped")),
                    "visual_qa_status": str(retry_qa.get("status", "skipped")),
                    "visual_qa_reason": str(retry_qa.get("reason", "ok")),
                    "visual_qa_people_count": str(retry_qa.get("people_count", "unknown")),
                    "visual_qa_adult_count": str(retry_qa.get("adult_count", "unknown")),
                    "visual_qa_child_count": str(retry_qa.get("child_count", "unknown")),
                    "visual_qa_ppe_detected": str(retry_qa.get("ppe_detected", "unknown")),
                    "visual_qa_text_detected": str(retry_qa.get("text_detected", "unknown")),
                    "visual_qa_attempts": "2",
                    "human_qa_first_status": str(first_qa_result.get("status", "fail")),
                    "human_qa_first_reason": str(first_qa_result.get("reason", retry_reason)),
                    "human_qa_retry_status": str(retry_qa.get("status", "skipped")),
                    "human_qa_retry_reason": str(retry_qa.get("reason", "ok")),
                    "human_qa_key_source": str(retry_qa.get("human_qa_key_source", "")),
                    "human_qa_key_attempts": str(retry_qa.get("human_qa_key_attempts", "0")),
                    "human_qa_key_fallback_used": str(retry_qa.get("human_qa_key_fallback_used", "False")),
                    "human_qa_key_fallback_trigger": str(retry_qa.get("human_qa_key_fallback_trigger", "")),
                    "object_prompt_used": "False",
                    "object_scene_category": "",
                    "object_generation_status": "not_run",
                    "visual_retry_target_reason": retry_reason,
                    "visual_brief_roles": retry_visual_brief.role_rule if retry_visual_brief else base_meta["visual_brief_roles"],
                    "visual_brief_age": retry_visual_brief.age_descriptor if retry_visual_brief else base_meta["visual_brief_age"],
                    "visual_brief_action": retry_visual_brief.action if retry_visual_brief else base_meta["visual_brief_action"],
                    "visual_brief_props": (
                        ", ".join(retry_visual_brief.props)
                        if retry_visual_brief
                        else base_meta["visual_brief_props"]
                    ),
                    "compiled_prompt_len": str(len(retry_prompt)),
                    "provider_prompt_len": str(len(_prepare_pollinations_prompt(retry_prompt))),
                }
                if _visual_qa_skipped(retry_qa):
                    return _fallback_for_required_visual_qa(
                        safe_title=safe_title,
                        day_key=day_key,
                        fallback_title=fallback_title,
                        base_meta=base_meta,
                        prompt=retry_prompt,
                        qa_result=retry_qa,
                        qa_attempts="2",
                        download_meta=retry_download_meta,
                        rubric_id=rubric_id,
                        pollinations_token=pollinations_token,
                        audience=audience,
                        visual_qa_fn=qa_fn,
                        visual_qa_api_key=visual_qa_api_key,
                        first_qa=first_qa_result,
                        _build_circuit=build_circuit,
                        _provider_circuit=provider_circuit,
                    )
                if _visual_qa_passed(retry_qa):
                    return retry_buffer, retry_meta
                first_qa = retry_qa
            except Exception as retry_error:
                _capture_rejected_image_diagnostic(
                    base_meta,
                    retry_error,
                    stage="human_retry",
                    attempt=2,
                )
                first_qa = {
                    "status": "fail",
                    "pass": False,
                    "reason": f"visual_retry_failed:{retry_error.__class__.__name__}",
                    "people_count": "unknown",
                }

            return _build_object_visual_fallback(
                safe_title=safe_title,
                day_key=day_key,
                fallback_title=fallback_title,
                base_meta=base_meta,
                title=title,
                rubric_id=rubric_id,
                pollinations_token=pollinations_token,
                trigger=str(first_qa.get("reason", retry_reason)),
                audience=audience,
                visual_qa_fn=qa_fn,
                visual_qa_api_key=visual_qa_api_key,
                context_hint=retry_prompt,
                first_qa=first_qa_result,
                retry_qa=locals().get("retry_qa"),
                _build_circuit=build_circuit,
                _provider_circuit=provider_circuit,
            )
        except Exception as e:
            exception_type = e.__class__.__name__
            retryable = str(_is_retryable_exception(e))
            reason = _short_log_message(e, max_len=220)
            if isinstance(e, PollinationsImageError):
                _capture_rejected_image_diagnostic(
                    base_meta,
                    e,
                    stage="human",
                    attempt=1,
                )
                exception_type = e.exception_type
                retryable = str(bool(e.retryable))
                reason = _short_log_message(e.reason, max_len=220)
            return _build_object_visual_fallback(
                safe_title=safe_title,
                day_key=day_key,
                fallback_title=fallback_title,
                base_meta=base_meta,
                title=title,
                rubric_id=rubric_id,
                pollinations_token=pollinations_token,
                trigger=reason,
                audience=audience,
                visual_qa_fn=qa_fn,
                visual_qa_api_key=visual_qa_api_key,
                context_hint=prompt,
                _build_circuit=build_circuit,
                _provider_circuit=provider_circuit,
            )

    return _build_object_visual_fallback(
        safe_title=safe_title,
        day_key=day_key,
        fallback_title=fallback_title,
        base_meta=base_meta,
        title=title,
        rubric_id=rubric_id,
        pollinations_token=pollinations_token,
        trigger="empty_prompt",
        audience=audience,
        visual_qa_fn=qa_fn,
        visual_qa_api_key=visual_qa_api_key,
        context_hint=original_prompt,
        _build_circuit=build_circuit,
        _provider_circuit=provider_circuit,
    )
