from __future__ import annotations

import json
from pathlib import Path

from .models import ChannelStyleProfile, VideoThumbnail


def _meta_path(style_dir: str | Path, slug: str) -> Path:
    return Path(style_dir) / f"{slug}.json"


def _md_path(style_dir: str | Path, slug: str) -> Path:
    return Path(style_dir) / f"{slug}.md"


def save_style_profile(
    style_dir: str | Path,
    channel_url: str,
    channel_name: str,
    slug: str,
    markdown: str,
    top_videos: list[VideoThumbnail],
) -> ChannelStyleProfile:
    style_dir = Path(style_dir)
    style_dir.mkdir(parents=True, exist_ok=True)

    md_path = _md_path(style_dir, slug)
    md_path.write_text(markdown, encoding="utf-8")

    meta = {
        "channel_url": channel_url,
        "channel_name": channel_name,
        "slug": slug,
        "style_markdown_path": str(md_path),
        "top_videos": [
            {
                "video_id": v.video_id,
                "title": v.title,
                "view_count": v.view_count,
                "thumbnail_url": v.thumbnail_url,
                "local_path": str(v.local_path) if v.local_path else None,
            }
            for v in top_videos
        ],
    }

    _meta_path(style_dir, slug).write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return ChannelStyleProfile(
        channel_url=channel_url,
        channel_name=channel_name,
        slug=slug,
        style_markdown_path=md_path,
        top_videos=top_videos,
    )


def list_profiles(style_dir: str | Path) -> list[ChannelStyleProfile]:
    style_path = Path(style_dir)
    if not style_path.exists():
        return []

    profiles: list[ChannelStyleProfile] = []
    for meta_file in style_path.glob("*.json"):
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        videos = [
            VideoThumbnail(
                video_id=v["video_id"],
                title=v["title"],
                view_count=int(v["view_count"]),
                thumbnail_url=v["thumbnail_url"],
                local_path=Path(v["local_path"]) if v.get("local_path") else None,
            )
            for v in meta.get("top_videos", [])
        ]
        profiles.append(
            ChannelStyleProfile(
                channel_url=meta["channel_url"],
                channel_name=meta["channel_name"],
                slug=meta["slug"],
                style_markdown_path=Path(meta["style_markdown_path"]),
                top_videos=videos,
            )
        )

    profiles.sort(key=lambda p: p.channel_name.lower())
    return profiles
