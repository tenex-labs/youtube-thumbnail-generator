from __future__ import annotations

import base64
from datetime import datetime
from pathlib import Path

from openai import OpenAI


def _load_image_b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("utf-8")


def _extract_generated_images(result) -> list[bytes]:
    images: list[bytes] = []
    for item in getattr(result, "data", []) or []:
        b64 = getattr(item, "b64_json", None)
        if b64:
            images.append(base64.b64decode(b64))
    return images


def _mime_type_for(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in (".jpg", ".jpeg"):
        return "image/jpeg"
    if suffix == ".webp":
        return "image/webp"
    return "image/png"


def generate_variants_openai(
    client: OpenAI,
    model: str,
    style_markdown: str,
    user_direction: str,
    reference_images: list[Path],
    n: int = 3,
    feedback: str | None = None,
) -> list[bytes]:
    feedback_text = f"\nFeedback to apply: {feedback}" if feedback else ""
    base_prompt = (
        "Create a high CTR YouTube thumbnail. Use the style guide below as the governing visual system. "
        "Preserve readability at small sizes and design for 16:9 (1280x720).\n\n"
        f"STYLE GUIDE:\n{style_markdown}\n\n"
        f"USER DIRECTION:\n{user_direction}{feedback_text}\n\n"
        "Return only the image."
    )

    payload = {
        "model": model,
        "prompt": base_prompt,
        "size": "1536x1024",
        "n": n,
    }

    if reference_images:
        payload["image"] = [f"data:image/png;base64,{_load_image_b64(img)}" for img in reference_images]

    result = client.images.generate(**payload)
    return _extract_generated_images(result)


def _extract_gemini_images(response) -> list[bytes]:
    images: list[bytes] = []
    candidates = getattr(response, "candidates", None) or []
    if not candidates:
        parts = getattr(response, "parts", None) or []
        candidates = [type("CandidateProxy", (), {"content": type("ContentProxy", (), {"parts": parts})})]

    for candidate in candidates:
        content = getattr(candidate, "content", None)
        parts = getattr(content, "parts", None) or []
        for part in parts:
            inline_data = getattr(part, "inline_data", None)
            if not inline_data:
                continue
            data = getattr(inline_data, "data", None)
            if not data:
                continue
            if isinstance(data, str):
                images.append(base64.b64decode(data))
            else:
                images.append(data)
    return images


def generate_variants_gemini(
    api_key: str,
    model: str,
    style_markdown: str,
    user_direction: str,
    reference_images: list[Path],
    n: int = 3,
    feedback: str | None = None,
) -> list[bytes]:
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is required for Gemini image generation.")
    try:
        from google import genai
        from google.genai import types as genai_types
    except ImportError as exc:
        raise RuntimeError("google-genai is not installed. Run: pip install google-genai") from exc

    feedback_text = f"\nFeedback to apply: {feedback}" if feedback else ""
    prompt = (
        "Create a high CTR YouTube thumbnail using the style guide below as the governing visual system. "
        "Preserve readability at small sizes and design for 16:9 composition.\n\n"
        f"STYLE GUIDE:\n{style_markdown}\n\n"
        f"USER DIRECTION:\n{user_direction}{feedback_text}\n\n"
        "Generate an image only."
    )

    content_parts = [prompt]
    for image_path in reference_images:
        content_parts.append(
            genai_types.Part.from_bytes(
                data=image_path.read_bytes(),
                mime_type=_mime_type_for(image_path),
            )
        )

    client = genai.Client(api_key=api_key)
    base_config = genai_types.GenerateContentConfig(
        response_modalities=["IMAGE"],
        image_config=genai_types.ImageConfig(aspect_ratio="16:9"),
    )

    try:
        response = client.models.generate_content(
            model=model,
            contents=content_parts,
            config=genai_types.GenerateContentConfig(
                candidate_count=max(1, n),
                response_modalities=["IMAGE"],
                image_config=genai_types.ImageConfig(aspect_ratio="16:9"),
            ),
        )
        images = _extract_gemini_images(response)
        if len(images) >= n:
            return images[:n]
    except Exception as exc:
        if "Multiple candidates is not enabled for this model" not in str(exc):
            raise

    # Fallback for models that do not allow multiple candidates in one request.
    images: list[bytes] = []
    for _ in range(n):
        response = client.models.generate_content(
            model=model,
            contents=content_parts,
            config=base_config,
        )
        images.extend(_extract_gemini_images(response))
        if len(images) >= n:
            break
    return images[:n]


def save_generated_images(images: list[bytes], generated_dir: str | Path, prefix: str) -> list[Path]:
    out_dir = Path(generated_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_paths: list[Path] = []
    for idx, img_bytes in enumerate(images, start=1):
        out_path = out_dir / f"{prefix}_{timestamp}_v{idx}.png"
        out_path.write_bytes(img_bytes)
        output_paths.append(out_path)

    return output_paths
