from __future__ import annotations

import base64
import json
from pathlib import Path

from openai import OpenAI

from .models import VideoThumbnail


def _image_b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("utf-8")


def build_style_markdown(
    client: OpenAI,
    channel_name: str,
    channel_url: str,
    top_videos: list[VideoThumbnail],
    model: str,
) -> str:
    image_parts = []
    for video in top_videos:
        if not video.local_path:
            continue
        image_parts.append(
            {
                "type": "input_image",
                "image_url": f"data:image/jpeg;base64,{_image_b64(video.local_path)}",
            }
        )

    if not image_parts:
        raise RuntimeError("No cached thumbnails available for analysis.")

    video_context = [
        {
            "title": v.title,
            "view_count": v.view_count,
            "video_id": v.video_id,
        }
        for v in top_videos
    ]

    prompt = (
        "You are a thumbnail style analyst. Study the attached thumbnails from a YouTube channel's top-performing videos. "
        "Create a rigorous markdown style guide that helps recreate the same performance-oriented style without plagiarizing exact compositions. "
        "Include sections: Visual DNA, Color System, Typography, Subject Treatment, Layout Archetypes, Emotional Hooks, Do/Don't Rules, "
        "and a reusable Prompt Template for image generation models."
    )
    user_text = (
        f"Channel: {channel_name}\nURL: {channel_url}\n"
        f"Top video metadata: {json.dumps(video_context)}\n\n{prompt}"
    )

    if hasattr(client, "responses"):
        resp = client.responses.create(
            model=model,
            input=[
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": user_text},
                        *image_parts,
                    ],
                }
            ],
        )
        return resp.output_text

    # Backward-compatible path for older OpenAI SDK builds without `responses`.
    legacy_content = [{"type": "text", "text": user_text}] + [
        {"type": "image_url", "image_url": {"url": part["image_url"]}} for part in image_parts
    ]
    completion = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": legacy_content}],
    )
    message_content = completion.choices[0].message.content
    if isinstance(message_content, str):
        return message_content
    if isinstance(message_content, list):
        text_parts = [item.get("text", "") for item in message_content if isinstance(item, dict)]
        return "\n".join(part for part in text_parts if part).strip()
    return str(message_content)
