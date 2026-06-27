from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Callable, Optional

import numpy as np

from .encoding import (
    EncodingSettings,
    audio_encode_args,
    encoder_by_key,
    available_video_encoders,
    ensure_audio_choice_available,
    validate_container,
    video_encode_args,
)
from .filters import NtscSettings, PalSettings, render_pipeline


@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    fps: Fraction
    frames: Optional[int]
    has_audio: bool


def _creationflags() -> int:
    return getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _run_capture(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        creationflags=_creationflags(),
    )


def find_ffmpeg(configured: str | None = None) -> str | None:
    candidates: list[Path | str] = []
    if configured:
        candidates.append(configured)
    env_path = os.environ.get("FFMPEG_PATH")
    if env_path:
        candidates.append(env_path)

    app_root = Path(__file__).resolve().parents[1]
    candidates.extend((
        app_root / "ffmpeg.exe",
        app_root / "tools" / "ffmpeg" / "bin" / "ffmpeg.exe",
        "ffmpeg",
    ))

    for candidate in candidates:
        candidate_str = str(candidate)
        resolved = candidate_str if Path(candidate_str).is_file() else shutil.which(candidate_str)
        if not resolved:
            continue
        result = _run_capture([resolved, "-version"])
        if result.returncode == 0:
            return resolved
    return None


def ffprobe_path(ffmpeg: str) -> str:
    exe = Path(ffmpeg)
    sibling = exe.with_name("ffprobe.exe" if exe.suffix.lower() == ".exe" else "ffprobe")
    if sibling.is_file():
        return str(sibling)
    found = shutil.which("ffprobe")
    if found:
        return found
    raise FileNotFoundError("ffprobe was not found next to FFmpeg or in PATH.")


def probe_video(ffmpeg: str, source: str) -> VideoInfo:
    probe = ffprobe_path(ffmpeg)
    result = _run_capture([
        probe, "-v", "error", "-show_streams", "-show_format", "-of", "json", source,
    ])
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or "ffprobe could not read this file.")
    data = json.loads(result.stdout)
    video = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), None)
    if video is None:
        raise RuntimeError("No video stream was found.")
    fps_text = video.get("avg_frame_rate") or video.get("r_frame_rate") or "60/1"
    try:
        fps = Fraction(fps_text)
    except (ValueError, ZeroDivisionError):
        fps = Fraction(60, 1)
    if fps <= 0:
        fps = Fraction(60, 1)
    frames: Optional[int] = None
    try:
        value = video.get("nb_frames")
        if value and value != "N/A":
            frames = int(value)
    except ValueError:
        pass
    has_audio = any(s.get("codec_type") == "audio" for s in data.get("streams", []))
    return VideoInfo(int(video["width"]), int(video["height"]), fps, frames, has_audio)


def _read_exact(stream, size: int) -> bytes:
    blocks: list[bytes] = []
    remaining = size
    while remaining:
        chunk = stream.read(remaining)
        if not chunk:
            break
        blocks.append(chunk)
        remaining -= len(chunk)
    return b"".join(blocks)


def _process_error(process: subprocess.Popen[bytes], label: str) -> str:
    stderr = b""
    if process.stderr is not None:
        stderr = process.stderr.read()
    return f"{label} failed (exit code {process.returncode}).\n{stderr.decode(errors='replace').strip()}"


def read_frame(ffmpeg: str, source: str, info: VideoInfo, frame_index: int) -> np.ndarray:
    """Decode one constant-frame-rate video frame for preview."""
    if frame_index < 0:
        raise ValueError("Preview frame must be zero or greater.")
    select_expr = f"select=eq(n\\,{frame_index})"
    command = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-i", source,
        "-vf", select_expr, "-vsync", "0", "-frames:v", "1",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
    ]
    process = subprocess.run(
        command,
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        creationflags=_creationflags(),
    )
    expected = info.width * info.height * 3
    if process.returncode != 0:
        raise RuntimeError(process.stderr.decode(errors="replace").strip() or "FFmpeg could not decode preview frame.")
    if len(process.stdout) != expected:
        raise RuntimeError("The requested frame does not exist or FFmpeg returned an incomplete RGB frame.")
    return np.frombuffer(process.stdout, dtype=np.uint8).reshape(info.height, info.width, 3).copy()


def _final_mux_command(
    *,
    ffmpeg: str,
    intermediate_video: str,
    source: str,
    output: str,
    settings: EncodingSettings,
    has_audio: bool,
) -> list[str]:
    available = available_video_encoders(ffmpeg)
    spec = encoder_by_key(settings.encoder_key, available)
    validate_container(output, settings.audio_choice)

    command = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
        "-i", intermediate_video,
        "-i", source,
        "-map", "0:v:0",
    ]
    if has_audio:
        command += ["-map", "1:a?"]
    else:
        command += ["-an"]
    command += video_encode_args(spec, settings)
    if has_audio:
        command += audio_encode_args(settings.audio_choice, settings.audio_bitrate_kbps)
        command += ["-shortest"]
    if Path(output).suffix.lower() in {".mp4", ".m4v"}:
        command += ["-movflags", "+faststart"]
    command += ["-map_metadata", "1", output]
    return command


def process_video(
    *,
    ffmpeg: str,
    source: str,
    output: str,
    filter_mode: str,
    layout: str,
    custom_width: int,
    custom_height: int,
    pal_settings: PalSettings,
    ntsc_settings: NtscSettings,
    encoding_settings: EncodingSettings,
    progress: Callable[[int, Optional[int]], None],
    log: Callable[[str], None],
) -> None:
    info = probe_video(ffmpeg, source)
    if info.width < 2 or info.height < 1:
        raise RuntimeError("Unsupported source size.")

    # Validate encoder availability before the long frame-processing pass starts.
    available = available_video_encoders(ffmpeg)
    spec = encoder_by_key(encoding_settings.encoder_key, available)
    validate_container(output, encoding_settings.audio_choice)
    if info.has_audio:
        ensure_audio_choice_available(ffmpeg, encoding_settings.audio_choice)

    dummy = np.zeros((info.height, info.width, 3), dtype=np.uint8)
    filtered_dummy, final_dummy = render_pipeline(
        dummy,
        filter_mode=filter_mode,
        pal_settings=pal_settings,
        ntsc_settings=ntsc_settings,
        layout=layout,
        custom_width=custom_width,
        custom_height=custom_height,
    )
    output_width = final_dummy.shape[1]
    output_height = final_dummy.shape[0]
    fps_text = f"{info.fps.numerator}/{info.fps.denominator}"

    log(f"Input: {info.width}x{info.height}, {fps_text} fps")
    log(f"Filter native stage: {filtered_dummy.shape[1]}x{filtered_dummy.shape[0]}")
    log(f"Final output: {output_width}x{output_height} ({layout})")
    log(f"Video encoder: {spec.label}; rate control: {encoding_settings.rate_control}")
    log(f"Audio encoder: {encoding_settings.audio_choice if info.has_audio else 'no input audio stream'}")

    out_path = Path(output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="nes_video_post_") as tmpdir:
        # Keep the Python filter output lossless until the user-selected final encode.
        temp_video = str(Path(tmpdir) / "filtered_video.ffv1.mkv")
        decode_cmd = [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-i", source,
            "-map", "0:v:0", "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
        ]
        intermediate_encode_cmd = [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-video_size", f"{output_width}x{output_height}",
            "-framerate", fps_text, "-i", "pipe:0", "-an",
            "-c:v", "ffv1", "-level", "3", temp_video,
        ]
        log("Decoding source frames with FFmpeg...")
        decoder = subprocess.Popen(decode_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=_creationflags())
        encoder = subprocess.Popen(intermediate_encode_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=_creationflags())
        assert decoder.stdout is not None
        assert encoder.stdin is not None

        frame_bytes = info.width * info.height * 3
        count = 0
        try:
            while True:
                raw = _read_exact(decoder.stdout, frame_bytes)
                if not raw:
                    break
                if len(raw) != frame_bytes:
                    raise RuntimeError("FFmpeg returned a partial video frame.")
                frame = np.frombuffer(raw, dtype=np.uint8).reshape(info.height, info.width, 3)
                _, final = render_pipeline(
                    frame,
                    filter_mode=filter_mode,
                    pal_settings=pal_settings,
                    ntsc_settings=ntsc_settings,
                    layout=layout,
                    custom_width=custom_width,
                    custom_height=custom_height,
                )
                encoder.stdin.write(final.tobytes())
                count += 1
                if count == 1 or count % 10 == 0:
                    progress(count, info.frames)
        finally:
            try:
                encoder.stdin.close()
            except OSError:
                pass

        decoder.wait()
        encoder.wait()
        if decoder.returncode != 0:
            raise RuntimeError(_process_error(decoder, "FFmpeg decoder"))
        if encoder.returncode != 0:
            raise RuntimeError(_process_error(encoder, "FFmpeg intermediate encoder"))

        final_cmd = _final_mux_command(
            ffmpeg=ffmpeg,
            intermediate_video=temp_video,
            source=source,
            output=str(out_path),
            settings=encoding_settings,
            has_audio=info.has_audio,
        )
        log("Final FFmpeg encode: " + " ".join(final_cmd))
        mux = _run_capture(final_cmd)
        if mux.returncode != 0:
            raise RuntimeError(
                "Final FFmpeg encode failed. This can mean the selected hardware encoder is "
                "compiled into FFmpeg but unsupported by the installed GPU/driver.\n\n" + mux.stderr.strip()
            )

    progress(count, info.frames)
    log(f"Completed: {count} video frames written to {out_path}")
