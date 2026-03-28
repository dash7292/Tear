#!/usr/bin/env python3
"""
TikTok Video Scraper

Downloads videos from a TikTok user's profile using yt-dlp.

Usage:
    python scraper.py <username> [options]

Examples:
    python scraper.py someuser
    python scraper.py someuser --limit 10 --output ./videos
    python scraper.py someuser --metadata-only
"""

import argparse
import json
import sys
from pathlib import Path

import yt_dlp


def build_profile_url(username: str) -> str:
    username = username.lstrip("@")
    return f"https://www.tiktok.com/@{username}"


def scrape_videos(
    username: str,
    output_dir: str = ".",
    limit: int | None = None,
    metadata_only: bool = False,
    quiet: bool = False,
) -> list[dict]:
    """
    Scrape videos from a TikTok user profile.

    Args:
        username: TikTok username (with or without leading @)
        output_dir: Directory to save downloaded videos
        limit: Maximum number of videos to download (None = all)
        metadata_only: If True, collect metadata without downloading
        quiet: Suppress yt-dlp output

    Returns:
        List of video metadata dicts
    """
    url = build_profile_url(username)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    ydl_opts: dict = {
        "quiet": quiet,
        "no_warnings": quiet,
        "extract_flat": metadata_only,
        "ignoreerrors": True,
        "retries": 3,
    }

    if limit is not None:
        ydl_opts["playlistend"] = limit

    if not metadata_only:
        ydl_opts.update(
            {
                "outtmpl": str(output_path / "%(uploader)s_%(id)s.%(ext)s"),
                "format": "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
                "merge_output_format": "mp4",
                "writeinfojson": True,
            }
        )

    collected: list[dict] = []

    def progress_hook(d: dict) -> None:
        if d["status"] == "finished" and not quiet:
            print(f"  Downloaded: {d['filename']}")

    if not metadata_only:
        ydl_opts["progress_hooks"] = [progress_hook]

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=not metadata_only)

    if info is None:
        return []

    entries = info.get("entries", [info])
    for entry in entries:
        if entry is None:
            continue
        collected.append(
            {
                "id": entry.get("id"),
                "title": entry.get("title"),
                "description": entry.get("description"),
                "uploader": entry.get("uploader"),
                "uploader_id": entry.get("uploader_id"),
                "upload_date": entry.get("upload_date"),
                "duration": entry.get("duration"),
                "view_count": entry.get("view_count"),
                "like_count": entry.get("like_count"),
                "comment_count": entry.get("comment_count"),
                "repost_count": entry.get("repost_count"),
                "url": entry.get("webpage_url") or entry.get("url"),
                "thumbnail": entry.get("thumbnail"),
            }
        )

    return collected


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Scrape videos from a TikTok account",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("username", help="TikTok username (e.g. someuser or @someuser)")
    parser.add_argument(
        "-o",
        "--output",
        default="./downloads",
        help="Output directory for downloaded videos (default: ./downloads)",
    )
    parser.add_argument(
        "-l",
        "--limit",
        type=int,
        default=None,
        metavar="N",
        help="Maximum number of videos to download",
    )
    parser.add_argument(
        "--metadata-only",
        action="store_true",
        help="Collect metadata without downloading video files",
    )
    parser.add_argument(
        "--save-metadata",
        metavar="FILE",
        help="Save collected metadata to a JSON file",
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Suppress progress output",
    )

    args = parser.parse_args()

    if not args.quiet:
        action = "Fetching metadata" if args.metadata_only else "Downloading videos"
        limit_str = f" (limit: {args.limit})" if args.limit else ""
        print(f"{action} for @{args.username.lstrip('@')}{limit_str}")
        print(f"Output: {args.output}")
        print()

    try:
        videos = scrape_videos(
            username=args.username,
            output_dir=args.output,
            limit=args.limit,
            metadata_only=args.metadata_only,
            quiet=args.quiet,
        )
    except yt_dlp.utils.DownloadError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    if not args.quiet:
        print(f"\nDone. Processed {len(videos)} video(s).")

    if args.save_metadata:
        with open(args.save_metadata, "w", encoding="utf-8") as f:
            json.dump(videos, f, indent=2, ensure_ascii=False)
        if not args.quiet:
            print(f"Metadata saved to {args.save_metadata}")
    elif args.metadata_only:
        print(json.dumps(videos, indent=2, ensure_ascii=False))

    return 0


if __name__ == "__main__":
    sys.exit(main())
