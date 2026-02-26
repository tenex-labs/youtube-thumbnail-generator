from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class VideoThumbnail:
    video_id: str
    title: str
    view_count: int
    thumbnail_url: str
    local_path: Path | None = None


@dataclass
class ChannelStyleProfile:
    channel_url: str
    channel_name: str
    slug: str
    style_markdown_path: Path
    top_videos: list[VideoThumbnail]
