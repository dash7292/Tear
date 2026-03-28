#!/usr/bin/env python3
"""
TikTok Video Content Summarizer

For each video on a TikTok profile, extracts a transcript (via auto-captions
or Whisper audio transcription) and generates a paragraph summary using Claude.

Usage:
    python scraper.py <username> [options]

Examples:
    python scraper.py someuser
    python scraper.py someuser --limit 5
    python scraper.py someuser --limit 10 --output ./summaries.json
    python scraper.py someuser --whisper-model medium
"""

import argparse
import json
import os
import re
import sys
import tempfile
from pathlib import Path

import anthropic
import yt_dlp


# ---------------------------------------------------------------------------
# Transcript extraction
# ---------------------------------------------------------------------------

def _parse_vtt(vtt_text: str) -> str:
    """Extract plain text from a WebVTT subtitle string."""
    lines = []
    for line in vtt_text.splitlines():
        # Skip header, timestamps, and blank lines
        if not line.strip() or line.startswith("WEBVTT") or re.match(r"^\d+$", line):
            continue
        if "-->" in line:
            continue
        # Strip inline tags like <c>, </c>, <00:00:00.000>
        clean = re.sub(r"<[^>]+>", "", line).strip()
        if clean:
            lines.append(clean)
    # Deduplicate adjacent identical lines (common in auto-captions)
    deduped = [lines[i] for i in range(len(lines)) if i == 0 or lines[i] != lines[i - 1]]
    return " ".join(deduped)


def get_transcript_from_captions(video_url: str, workdir: Path) -> str | None:
    """
    Try to download auto-generated captions from TikTok for a single video.
    Returns the transcript text, or None if unavailable.
    """
    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "writeautomaticsub": True,
        "subtitleslangs": ["en", "en-US"],
        "subtitlesformat": "vtt",
        "outtmpl": str(workdir / "%(id)s.%(ext)s"),
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([video_url])

    vtt_files = list(workdir.glob("*.vtt"))
    if not vtt_files:
        return None

    return _parse_vtt(vtt_files[0].read_text(encoding="utf-8"))


def get_transcript_from_audio(video_url: str, workdir: Path, whisper_model: str) -> str | None:
    """
    Download audio and transcribe with OpenAI Whisper.
    Returns transcript text, or None on failure.
    """
    try:
        import whisper  # type: ignore
    except ImportError:
        print(
            "  [warn] openai-whisper not installed; skipping audio transcription.\n"
            "         Install it with: pip install openai-whisper",
            file=sys.stderr,
        )
        return None

    audio_path = workdir / "audio.%(ext)s"
    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "format": "bestaudio/best",
        "outtmpl": str(audio_path),
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "mp3",
                "preferredquality": "96",
            }
        ],
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([video_url])

    mp3_files = list(workdir.glob("audio.*"))
    if not mp3_files:
        return None

    model = whisper.load_model(whisper_model)
    result = model.transcribe(str(mp3_files[0]))
    return result.get("text", "").strip() or None


def extract_transcript(video_url: str, whisper_model: str) -> str | None:
    """
    Try captions first, then Whisper. Returns transcript or None.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        workdir = Path(tmpdir)
        transcript = get_transcript_from_captions(video_url, workdir)
        if transcript:
            return transcript

    with tempfile.TemporaryDirectory() as tmpdir:
        workdir = Path(tmpdir)
        return get_transcript_from_audio(video_url, workdir, whisper_model)


# ---------------------------------------------------------------------------
# Claude summarization
# ---------------------------------------------------------------------------

def summarize_with_claude(
    client: anthropic.Anthropic,
    video_meta: dict,
    transcript: str | None,
) -> str:
    """Send transcript + metadata to Claude and get a paragraph summary."""
    parts = []

    if video_meta.get("title"):
        parts.append(f"Title: {video_meta['title']}")
    if video_meta.get("description"):
        parts.append(f"Description: {video_meta['description']}")
    if video_meta.get("duration"):
        parts.append(f"Duration: {video_meta['duration']}s")
    if transcript:
        parts.append(f"Transcript:\n{transcript}")
    else:
        parts.append("(No transcript available — summarize based on title/description only.)")

    prompt = (
        "You are summarizing a TikTok video. "
        "Write a single, concise paragraph (3–5 sentences) describing what the video is about, "
        "what happens in it, and any key points or takeaways. "
        "Do not mention that you are writing a summary.\n\n"
        + "\n".join(parts)
    )

    message = client.messages.create(
        model="claude-opus-4-6",
        max_tokens=300,
        messages=[{"role": "user", "content": prompt}],
    )
    return message.content[0].text.strip()


# ---------------------------------------------------------------------------
# Profile scraping
# ---------------------------------------------------------------------------

def fetch_profile_entries(username: str, limit: int | None, quiet: bool) -> list[dict]:
    """Return a list of video metadata dicts from a TikTok profile."""
    url = f"https://www.tiktok.com/@{username.lstrip('@')}"
    ydl_opts = {
        "quiet": quiet,
        "no_warnings": quiet,
        "extract_flat": True,
        "ignoreerrors": True,
    }
    if limit is not None:
        ydl_opts["playlistend"] = limit

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=False)

    if info is None:
        return []

    return [e for e in info.get("entries", [info]) if e]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def process_account(
    username: str,
    limit: int | None,
    whisper_model: str,
    quiet: bool,
) -> list[dict]:
    """
    For each video in the account, extract a transcript and generate a summary.
    Returns a list of result dicts.
    """
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("Error: ANTHROPIC_API_KEY environment variable is not set.", file=sys.stderr)
        sys.exit(1)

    client = anthropic.Anthropic(api_key=api_key)

    if not quiet:
        print(f"Fetching video list for @{username.lstrip('@')}…")
    entries = fetch_profile_entries(username, limit, quiet)

    if not entries:
        print("No videos found.", file=sys.stderr)
        return []

    if not quiet:
        print(f"Found {len(entries)} video(s). Processing…\n")

    results = []
    for i, entry in enumerate(entries, 1):
        video_url = entry.get("webpage_url") or entry.get("url") or ""
        video_id = entry.get("id", "unknown")
        title = entry.get("title") or video_id

        if not quiet:
            print(f"[{i}/{len(entries)}] {title}")

        # Build metadata dict
        meta = {
            "id": video_id,
            "title": entry.get("title"),
            "description": entry.get("description"),
            "duration": entry.get("duration"),
            "upload_date": entry.get("upload_date"),
            "view_count": entry.get("view_count"),
            "like_count": entry.get("like_count"),
            "url": video_url,
        }

        # Transcript
        transcript = None
        if video_url:
            if not quiet:
                print("  Extracting transcript…")
            transcript = extract_transcript(video_url, whisper_model)
            if not quiet:
                source = "captions" if transcript else "none"
                # We can't easily detect which path was used without refactoring,
                # so just report whether we got one.
                print(f"  Transcript: {'found' if transcript else 'not found'}")

        # Summary
        if not quiet:
            print("  Generating summary…")
        summary = summarize_with_claude(client, meta, transcript)

        if not quiet:
            print(f"  Summary: {summary}\n")

        results.append({**meta, "transcript": transcript, "summary": summary})

    return results


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Summarize TikTok videos using transcript extraction and Claude",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("username", help="TikTok username (e.g. someuser or @someuser)")
    parser.add_argument(
        "-l",
        "--limit",
        type=int,
        default=None,
        metavar="N",
        help="Maximum number of videos to process",
    )
    parser.add_argument(
        "-o",
        "--output",
        metavar="FILE",
        help="Save results (summaries + metadata) to a JSON file",
    )
    parser.add_argument(
        "--whisper-model",
        default="base",
        choices=["tiny", "base", "small", "medium", "large"],
        help="Whisper model size for audio transcription fallback (default: base)",
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Suppress progress output",
    )

    args = parser.parse_args()

    results = process_account(
        username=args.username,
        limit=args.limit,
        whisper_model=args.whisper_model,
        quiet=args.quiet,
    )

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        if not args.quiet:
            print(f"Results saved to {args.output}")
    else:
        # Print summaries to stdout
        for r in results:
            print(f"--- @{r.get('uploader_id', 'unknown')} / {r['id']} ---")
            print(r["summary"])
            print()

    return 0


if __name__ == "__main__":
    sys.exit(main())
