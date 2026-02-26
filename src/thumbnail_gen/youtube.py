from __future__ import annotations

from pathlib import Path
import re

import requests
import yt_dlp
from slugify import slugify

from .models import VideoThumbnail


def _channel_slug(channel_url: str, fallback_name: str) -> str:
    # Keep stable folder names for cache/style artifacts.
    if "/@" in channel_url:
        handle = channel_url.split("/@", 1)[1].split("/", 1)[0]
        return slugify(handle)
    return slugify(fallback_name or "channel")


def fetch_channel_videos(channel_url: str, max_videos: int = 80) -> tuple[str, str, list[VideoThumbnail]]:
    ydl_opts = {
        "quiet": True,
        "ignoreerrors": True,
        "extract_flat": False,
        "playlistend": max_videos,
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(channel_url, download=False)

    if not info:
        raise RuntimeError("Could not extract channel info from URL.")

    channel_name = info.get("channel") or info.get("uploader") or "Unknown Channel"
    slug = _channel_slug(channel_url, channel_name)

    entries = info.get("entries") or []
    videos: list[VideoThumbnail] = []
    for entry in entries:
        if not entry:
            continue
        video_id = entry.get("id")
        if not video_id:
            continue
        view_count = entry.get("view_count") or 0
        thumb = entry.get("thumbnail") or ""
        if not thumb:
            thumbs = entry.get("thumbnails") or []
            if thumbs:
                thumb = thumbs[-1].get("url") or ""
        if not thumb:
            continue
        videos.append(
            VideoThumbnail(
                video_id=video_id,
                title=entry.get("title") or "Untitled",
                view_count=int(view_count),
                thumbnail_url=thumb,
            )
        )

    if not videos:
        raise RuntimeError(
            "No videos with thumbnails were found. Try a direct channel URL like https://www.youtube.com/@handle/videos"
        )

    return channel_name, slug, videos


def select_top_performers(videos: list[VideoThumbnail], top_n: int = 12) -> list[VideoThumbnail]:
    ranked = sorted(videos, key=lambda v: v.view_count, reverse=True)
    return ranked[:top_n]


def download_thumbnails(videos: list[VideoThumbnail], cache_root: str | Path, channel_slug: str) -> list[VideoThumbnail]:
    out_dir = Path(cache_root) / channel_slug
    out_dir.mkdir(parents=True, exist_ok=True)

    for video in videos:
        safe_id = re.sub(r"[^a-zA-Z0-9_-]", "", video.video_id)
        out_path = out_dir / f"{safe_id}.jpg"

        if not out_path.exists():
            resp = requests.get(video.thumbnail_url, timeout=30)
            resp.raise_for_status()
            out_path.write_bytes(resp.content)

        video.local_path = out_path

    return videos
