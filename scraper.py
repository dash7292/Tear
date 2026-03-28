#!/usr/bin/env python3
"""
TikTok Video Content Summarizer

For each video on a TikTok profile:
  1. Extracts a transcript (auto-captions or Whisper fallback)
  2. Downloads the video and extracts frames for visual analysis
  3. Generates two paragraphs via Claude:
       - Content summary  (from transcript + metadata)
       - Visual analysis  (from video frames — on-screen text and visual content)

Usage:
    python scraper.py <username> [options]

Examples:
    python scraper.py someuser
    python scraper.py someuser --limit 5
    python scraper.py someuser --limit 10 --output summaries.json
    python scraper.py someuser --frames 8 --whisper-model medium
    python scraper.py someuser --no-visual   # skip frame analysis
"""

import argparse
import base64
import json
import os
import re
import subprocess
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
        if not line.strip() or line.startswith("WEBVTT") or re.match(r"^\d+$", line):
            continue
        if "-->" in line:
            continue
        clean = re.sub(r"<[^>]+>", "", line).strip()
        if clean:
            lines.append(clean)
    deduped = [lines[i] for i in range(len(lines)) if i == 0 or lines[i] != lines[i - 1]]
    return " ".join(deduped)


def get_transcript_from_captions(video_url: str, workdir: Path) -> str | None:
    """Try to download TikTok auto-captions. Returns text or None."""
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
    """Download audio and transcribe with Whisper. Returns text or None."""
    try:
        import whisper  # type: ignore
    except ImportError:
        print(
            "  [warn] openai-whisper not installed; skipping audio transcription.\n"
            "         Install it with: pip install openai-whisper",
            file=sys.stderr,
        )
        return None

    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "format": "bestaudio/best",
        "outtmpl": str(workdir / "audio.%(ext)s"),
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
    """Try captions first, then Whisper. Returns transcript or None."""
    with tempfile.TemporaryDirectory() as tmpdir:
        transcript = get_transcript_from_captions(video_url, Path(tmpdir))
        if transcript:
            return transcript

    with tempfile.TemporaryDirectory() as tmpdir:
        return get_transcript_from_audio(video_url, Path(tmpdir), whisper_model)


# ---------------------------------------------------------------------------
# Visual frame extraction
# ---------------------------------------------------------------------------

def download_video(video_url: str, workdir: Path) -> Path | None:
    """
    Download the video file to workdir. Returns the path, or None on failure.
    """
    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "format": "best[ext=mp4]/best",
        "outtmpl": str(workdir / "video.%(ext)s"),
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([video_url])

    video_files = [f for f in workdir.iterdir() if f.suffix in {".mp4", ".webm", ".mkv", ".mov"}]
    return video_files[0] if video_files else None


def extract_frames(video_path: Path, num_frames: int = 6) -> list[bytes]:
    """
    Extract `num_frames` evenly-spaced frames from the video using ffmpeg.
    Returns a list of JPEG bytes. Requires ffmpeg on PATH.
    """
    # Get duration via ffprobe
    probe = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(video_path),
        ],
        capture_output=True,
        text=True,
    )
    try:
        duration = float(probe.stdout.strip())
    except ValueError:
        duration = 30.0  # fallback

    frames: list[bytes] = []
    # Distribute timestamps evenly, avoiding the very first/last second
    step = max(duration / (num_frames + 1), 0.5)
    timestamps = [step * (i + 1) for i in range(num_frames) if step * (i + 1) < duration]

    for ts in timestamps:
        result = subprocess.run(
            [
                "ffmpeg", "-y", "-ss", str(ts),
                "-i", str(video_path),
                "-frames:v", "1",
                "-f", "image2",
                "-vcodec", "mjpeg",
                "pipe:1",
            ],
            capture_output=True,
        )
        if result.returncode == 0 and result.stdout:
            frames.append(result.stdout)

    return frames


def get_video_frames(video_url: str, num_frames: int) -> list[bytes]:
    """Download video and return extracted JPEG frame bytes."""
    with tempfile.TemporaryDirectory() as tmpdir:
        workdir = Path(tmpdir)
        video_path = download_video(video_url, workdir)
        if video_path is None:
            return []
        return extract_frames(video_path, num_frames)


# ---------------------------------------------------------------------------
# Claude analysis
# ---------------------------------------------------------------------------

def summarize_with_claude(
    client: anthropic.Anthropic,
    video_meta: dict,
    transcript: str | None,
) -> str:
    """Generate a paragraph summary from transcript + metadata."""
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


def analyze_visuals_with_claude(
    client: anthropic.Anthropic,
    video_meta: dict,
    frames: list[bytes],
) -> str:
    """
    Send evenly-spaced video frames to Claude's vision API.
    Returns a paragraph describing on-screen text and visual content.
    """
    if not frames:
        return "(Visual analysis unavailable — no frames could be extracted.)"

    # Build the message content: images followed by the instruction
    content: list[dict] = []

    for i, frame_bytes in enumerate(frames):
        b64 = base64.standard_b64encode(frame_bytes).decode("ascii")
        content.append({
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/jpeg",
                "data": b64,
            },
        })

    context_parts = []
    if video_meta.get("title"):
        context_parts.append(f"Title: {video_meta['title']}")
    if video_meta.get("description"):
        context_parts.append(f"Description: {video_meta['description']}")
    context = "\n".join(context_parts)

    content.append({
        "type": "text",
        "text": (
            f"These are {len(frames)} evenly-spaced frames from a TikTok video.\n"
            + (f"{context}\n\n" if context else "")
            + "Write a single, concise paragraph (3–5 sentences) that covers:\n"
            "1. All on-screen text you can read — captions, titles, overlays, graphics, or any text elements\n"
            "2. The visual content — what is shown, who appears, the setting, actions, and overall visual style\n"
            "Be specific and descriptive. Do not mention that you are analyzing frames or writing a description."
        ),
    })

    message = client.messages.create(
        model="claude-opus-4-6",
        max_tokens=350,
        messages=[{"role": "user", "content": content}],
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
# Main processing
# ---------------------------------------------------------------------------

def process_account(
    username: str,
    limit: int | None,
    whisper_model: str,
    num_frames: int,
    skip_visual: bool,
    quiet: bool,
) -> list[dict]:
    """
    For each video: extract transcript, extract frames, generate both paragraphs.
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

        # --- Transcript ---
        transcript = None
        if video_url:
            if not quiet:
                print("  Extracting transcript…")
            transcript = extract_transcript(video_url, whisper_model)
            if not quiet:
                print(f"  Transcript: {'found' if transcript else 'not found'}")

        # --- Content summary (text-based) ---
        if not quiet:
            print("  Generating content summary…")
        summary = summarize_with_claude(client, meta, transcript)
        if not quiet:
            print(f"  Summary: {summary}")

        # --- Visual analysis (frame-based) ---
        visual_analysis = None
        if not skip_visual and video_url:
            if not quiet:
                print(f"  Extracting {num_frames} frames for visual analysis…")
            frames = get_video_frames(video_url, num_frames)
            if not quiet:
                print(f"  Frames extracted: {len(frames)}")
            if not quiet:
                print("  Generating visual analysis…")
            visual_analysis = analyze_visuals_with_claude(client, meta, frames)
            if not quiet:
                print(f"  Visual: {visual_analysis}")

        if not quiet:
            print()

        results.append(
            {
                **meta,
                "transcript": transcript,
                "summary": summary,
                "visual_analysis": visual_analysis,
            }
        )

    return results


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Summarize TikTok videos using transcripts and visual frame analysis",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("username", help="TikTok username (e.g. someuser or @someuser)")
    parser.add_argument(
        "-l", "--limit",
        type=int, default=None, metavar="N",
        help="Maximum number of videos to process",
    )
    parser.add_argument(
        "-o", "--output",
        metavar="FILE",
        help="Save results to a JSON file",
    )
    parser.add_argument(
        "--whisper-model",
        default="base",
        choices=["tiny", "base", "small", "medium", "large"],
        help="Whisper model for audio transcription fallback (default: base)",
    )
    parser.add_argument(
        "--frames",
        type=int, default=6, metavar="N",
        help="Number of frames to extract per video for visual analysis (default: 6)",
    )
    parser.add_argument(
        "--no-visual",
        action="store_true",
        help="Skip visual frame analysis (faster, no ffmpeg required)",
    )
    parser.add_argument(
        "-q", "--quiet",
        action="store_true",
        help="Suppress progress output",
    )

    args = parser.parse_args()

    results = process_account(
        username=args.username,
        limit=args.limit,
        whisper_model=args.whisper_model,
        num_frames=args.frames,
        skip_visual=args.no_visual,
        quiet=args.quiet,
    )

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        if not args.quiet:
            print(f"Results saved to {args.output}")
    else:
        for r in results:
            print(f"=== {r['id']} ===")
            print(f"URL: {r['url']}\n")
            print("Content Summary:")
            print(r["summary"])
            if r.get("visual_analysis"):
                print("\nVisual Analysis:")
                print(r["visual_analysis"])
            print()

    return 0


if __name__ == "__main__":
    sys.exit(main())
