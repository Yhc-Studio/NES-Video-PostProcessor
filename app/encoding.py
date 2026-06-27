from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import subprocess
from typing import Iterable


RATE_CONTROLS = ("CBR", "VBR", "CRF", "CQP")
PRESETS = ("Fast", "Balanced", "Quality")
AUDIO_CHOICES = (
    "Copy source audio",
    "AAC",
    "FLAC (lossless, 32-bit PCM)",
    "ALAC (lossless, 32-bit PCM)",
    "WavPack (lossless, 32-bit PCM)",
)


@dataclass(frozen=True)
class VideoEncoderSpec:
    key: str
    label: str
    codec_family: str
    backend: str
    ffmpeg_encoder: str
    pix_fmt: str = "yuv420p"


@dataclass(frozen=True)
class EncodingSettings:
    encoder_key: str
    rate_control: str
    bitrate_mbps: float
    max_bitrate_mbps: float
    buffer_mbps: float
    quality: int
    preset: str
    audio_choice: str
    audio_bitrate_kbps: int


# The order is intentional: CPU encoders first, then each Windows hardware backend.
# Availability is filtered against the selected FFmpeg executable at run time.
ENCODER_CANDIDATES: tuple[VideoEncoderSpec, ...] = (
    VideoEncoderSpec("cpu_h264", "H.264 / AVC — CPU (libx264)", "H.264 / AVC", "CPU", "libx264"),
    VideoEncoderSpec("cpu_hevc", "HEVC / H.265 — CPU (libx265)", "HEVC / H.265", "CPU", "libx265"),
    VideoEncoderSpec("cpu_av1_svt", "AV1 — CPU (SVT-AV1)", "AV1", "CPU", "libsvtav1"),
    VideoEncoderSpec("cpu_av1_aom", "AV1 — CPU (libaom-av1)", "AV1", "CPU", "libaom-av1"),
    VideoEncoderSpec("cpu_av1_rav1e", "AV1 — CPU (rav1e)", "AV1", "CPU", "librav1e"),

    VideoEncoderSpec("intel_h264", "H.264 / AVC — Intel Quick Sync (QSV)", "H.264 / AVC", "Intel QSV", "h264_qsv", "nv12"),
    VideoEncoderSpec("intel_hevc", "HEVC / H.265 — Intel Quick Sync (QSV)", "HEVC / H.265", "Intel QSV", "hevc_qsv", "nv12"),
    VideoEncoderSpec("intel_av1", "AV1 — Intel Quick Sync (QSV)", "AV1", "Intel QSV", "av1_qsv", "nv12"),

    VideoEncoderSpec("amd_h264", "H.264 / AVC — AMD AMF", "H.264 / AVC", "AMD AMF", "h264_amf", "nv12"),
    VideoEncoderSpec("amd_hevc", "HEVC / H.265 — AMD AMF", "HEVC / H.265", "AMD AMF", "hevc_amf", "nv12"),
    VideoEncoderSpec("amd_av1", "AV1 — AMD AMF", "AV1", "AMD AMF", "av1_amf", "nv12"),

    VideoEncoderSpec("nvidia_h264", "H.264 / AVC — NVIDIA NVENC", "H.264 / AVC", "NVIDIA NVENC", "h264_nvenc"),
    VideoEncoderSpec("nvidia_hevc", "HEVC / H.265 — NVIDIA NVENC", "HEVC / H.265", "NVIDIA NVENC", "hevc_nvenc"),
    VideoEncoderSpec("nvidia_av1", "AV1 — NVIDIA NVENC", "AV1", "NVIDIA NVENC", "av1_nvenc"),
)


class EncoderConfigurationError(ValueError):
    pass


def _creationflags() -> int:
    return getattr(subprocess, "CREATE_NO_WINDOW", 0)


def ffmpeg_encoders(ffmpeg: str) -> set[str]:
    """Return encoder names reported by the selected FFmpeg build."""
    result = subprocess.run(
        [ffmpeg, "-hide_banner", "-encoders"],
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        creationflags=_creationflags(),
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or "FFmpeg could not list encoders.")

    names: set[str] = set()
    # Typical line: " V....D libx264             libx264 H.264 / AVC ..."
    for line in result.stdout.splitlines():
        match = re.match(r"^\s*\S{6}\s+(\S+)", line)
        if match:
            names.add(match.group(1))
    return names


def available_audio_choices(ffmpeg: str) -> list[str]:
    """Return audio choices that the selected FFmpeg build can actually encode."""
    installed = ffmpeg_encoders(ffmpeg)
    choices = ["Copy source audio"]
    if "aac" in installed:
        choices.append("AAC")
    if "flac" in installed:
        choices.append("FLAC (lossless, 32-bit PCM)")
    if "alac" in installed:
        choices.append("ALAC (lossless, 32-bit PCM)")
    if "wavpack" in installed:
        choices.append("WavPack (lossless, 32-bit PCM)")
    return choices


def audio_encoder_name(choice: str) -> str | None:
    return {
        "Copy source audio": None,
        "AAC": "aac",
        "FLAC (lossless, 32-bit PCM)": "flac",
        "ALAC (lossless, 32-bit PCM)": "alac",
        "WavPack (lossless, 32-bit PCM)": "wavpack",
    }.get(choice)


def ensure_audio_choice_available(ffmpeg: str, choice: str) -> None:
    name = audio_encoder_name(choice)
    if name is None:
        return
    if name not in ffmpeg_encoders(ffmpeg):
        raise EncoderConfigurationError(f"Selected FFmpeg build does not provide the {name} audio encoder.")


def available_video_encoders(ffmpeg: str) -> list[VideoEncoderSpec]:
    installed = ffmpeg_encoders(ffmpeg)
    available: list[VideoEncoderSpec] = []
    seen_cpu_av1 = False
    for spec in ENCODER_CANDIDATES:
        if spec.ffmpeg_encoder not in installed:
            continue
        # Expose one preferred CPU AV1 encoder, rather than confusing the basic UI
        # with three software AV1 wrappers. SVT-AV1 is preferred, then libaom, then rav1e.
        if spec.backend == "CPU" and spec.codec_family == "AV1":
            if seen_cpu_av1:
                continue
            seen_cpu_av1 = True
        available.append(spec)
    return available


def encoder_by_key(key: str, available: Iterable[VideoEncoderSpec] | None = None) -> VideoEncoderSpec:
    source = tuple(available) if available is not None else ENCODER_CANDIDATES
    for spec in source:
        if spec.key == key:
            return spec
    raise EncoderConfigurationError(f"Selected video encoder is not available: {key}")


def encoder_help_text(spec: VideoEncoderSpec, rate_control: str) -> str:
    """User-facing note describing how a generic control is mapped to a backend."""
    if spec.backend == "NVIDIA NVENC":
        if rate_control == "CRF":
            return "NVENC has no literal CRF mode; this uses VBR + CQ as its CRF-like constant-quality equivalent."
        return "NVENC maps CBR/VBR/CQP to its native rate-control modes."
    if spec.backend == "Intel QSV":
        if rate_control == "CRF":
            return "QSV has no literal CRF mode; this uses Intel ICQ/global-quality constant-quality behavior."
        if rate_control == "CQP":
            return "QSV CQP uses global quality plus qscale. Hardware/driver support is checked during export."
        return "QSV chooses CBR when max bitrate equals target bitrate; otherwise VBR."
    if spec.backend == "AMD AMF":
        if rate_control == "CRF":
            return "AMF has no literal CRF mode; this uses AMF CQP as a constant-quality equivalent."
        return "AMF maps CBR/VBR/CQP to AMF rate-control modes."
    if spec.codec_family == "AV1" and spec.ffmpeg_encoder == "libsvtav1":
        return "SVT-AV1 supports CRF and QP directly; higher preset values are faster but lower quality."
    return "CPU encoders use FFmpeg/libcodec CRF or QP where supported; bitrate modes use target/max/buffer values."


def _mbps(value: float, field: str) -> str:
    if value <= 0:
        raise EncoderConfigurationError(f"{field} must be greater than zero.")
    # Keep decimal bitrates if the user enters e.g. 7.5.
    return f"{value:g}M"


def _validate(settings: EncodingSettings) -> None:
    if settings.rate_control not in RATE_CONTROLS:
        raise EncoderConfigurationError(f"Unsupported rate control: {settings.rate_control}")
    if settings.preset not in PRESETS:
        raise EncoderConfigurationError(f"Unsupported preset: {settings.preset}")
    if settings.audio_choice not in AUDIO_CHOICES:
        raise EncoderConfigurationError(f"Unsupported audio choice: {settings.audio_choice}")
    if not 0 <= settings.quality <= 255:
        raise EncoderConfigurationError("Quality / QP must be between 0 and 255.")
    if settings.audio_bitrate_kbps <= 0:
        raise EncoderConfigurationError("Audio bitrate must be greater than zero.")
    if settings.rate_control in {"CBR", "VBR"}:
        _mbps(settings.bitrate_mbps, "Target bitrate")
        _mbps(settings.max_bitrate_mbps, "Maximum bitrate")
        _mbps(settings.buffer_mbps, "Buffer size")


def _cpu_preset_args(spec: VideoEncoderSpec, preset: str) -> list[str]:
    if spec.ffmpeg_encoder in {"libx264", "libx265"}:
        return ["-preset", {"Fast": "fast", "Balanced": "medium", "Quality": "slow"}[preset]]
    if spec.ffmpeg_encoder == "libsvtav1":
        return ["-preset", {"Fast": "10", "Balanced": "8", "Quality": "6"}[preset]]
    if spec.ffmpeg_encoder == "libaom-av1":
        return ["-cpu-used", {"Fast": "8", "Balanced": "6", "Quality": "4"}[preset]]
    if spec.ffmpeg_encoder == "librav1e":
        return ["-speed", {"Fast": "8", "Balanced": "6", "Quality": "4"}[preset]]
    return []


def _common_bitrate_args(settings: EncodingSettings, strict_cbr: bool) -> list[str]:
    target = _mbps(settings.bitrate_mbps, "Target bitrate")
    maximum = target if strict_cbr else _mbps(settings.max_bitrate_mbps, "Maximum bitrate")
    buf = _mbps(settings.buffer_mbps, "Buffer size")
    result = ["-b:v", target, "-maxrate", maximum, "-bufsize", buf]
    if strict_cbr:
        result.extend(["-minrate", target])
    return result


def video_encode_args(spec: VideoEncoderSpec, settings: EncodingSettings) -> list[str]:
    """Build only the final FFmpeg video-encoding arguments.

    Hardware control names differ across FFmpeg backends. The mappings here favor
    valid native modes instead of pretending all vendors implement literal CRF.
    """
    _validate(settings)
    rc = settings.rate_control
    q = str(settings.quality)
    args = ["-c:v", spec.ffmpeg_encoder, "-pix_fmt", spec.pix_fmt]

    if spec.backend == "CPU":
        args += _cpu_preset_args(spec, settings.preset)
        if rc == "CBR":
            args += _common_bitrate_args(settings, strict_cbr=True)
        elif rc == "VBR":
            args += _common_bitrate_args(settings, strict_cbr=False)
        elif rc == "CRF":
            args += ["-crf", q]
        else:  # CQP
            args += ["-qp", q]
        return args

    if spec.backend == "NVIDIA NVENC":
        args += ["-preset", {"Fast": "p1", "Balanced": "p4", "Quality": "p7"}[settings.preset]]
        if rc == "CBR":
            args += ["-rc", "cbr"] + _common_bitrate_args(settings, strict_cbr=True)
        elif rc == "VBR":
            args += ["-rc", "vbr"] + _common_bitrate_args(settings, strict_cbr=False)
        elif rc == "CRF":
            args += ["-rc", "vbr", "-cq", q] + _common_bitrate_args(settings, strict_cbr=False)
        else:
            args += ["-rc", "constqp", "-qp", q]
        return args

    if spec.backend == "Intel QSV":
        args += ["-preset", {"Fast": "fast", "Balanced": "medium", "Quality": "slow"}[settings.preset]]
        if rc == "CBR":
            args += _common_bitrate_args(settings, strict_cbr=True)
        elif rc == "VBR":
            args += _common_bitrate_args(settings, strict_cbr=False)
        elif rc == "CRF":
            # QSV implements ICQ/global-quality rather than literal CRF.
            args += ["-global_quality", q]
        else:
            # QSV docs: global_quality + qscale requests CQP.
            args += ["-global_quality", q, "-qscale:v", q]
        return args

    if spec.backend == "AMD AMF":
        # AMF option spelling is shared by H.264/HEVC/AV1 in current FFmpeg Windows builds.
        args += ["-quality", {"Fast": "speed", "Balanced": "balanced", "Quality": "quality"}[settings.preset]]
        if rc == "CBR":
            args += ["-rc", "cbr"] + _common_bitrate_args(settings, strict_cbr=True)
        elif rc == "VBR":
            args += ["-rc", "vbr_peak"] + _common_bitrate_args(settings, strict_cbr=False)
        else:
            # AMF exposes CQP rather than literal CRF. CRF is mapped to its closest constant-quality mode.
            args += ["-rc", "cqp", "-qp_i", q, "-qp_p", q, "-qp_b", q]
        return args

    raise EncoderConfigurationError(f"Unknown encoder backend: {spec.backend}")


def audio_encode_args(choice: str, bitrate_kbps: int) -> list[str]:
    if choice == "Copy source audio":
        return ["-c:a", "copy"]
    if choice == "AAC":
        if bitrate_kbps <= 0:
            raise EncoderConfigurationError("AAC bitrate must be greater than zero.")
        return ["-c:a", "aac", "-b:a", f"{bitrate_kbps}k"]
    if choice == "FLAC (lossless, 32-bit PCM)":
        return ["-c:a", "flac", "-sample_fmt", "s32"]
    if choice == "ALAC (lossless, 32-bit PCM)":
        return ["-c:a", "alac", "-sample_fmt", "s32p"]
    if choice == "WavPack (lossless, 32-bit PCM)":
        return ["-c:a", "wavpack", "-sample_fmt", "s32p"]
    raise EncoderConfigurationError(f"Unsupported audio choice: {choice}")


def validate_container(output: str, audio_choice: str) -> None:
    suffix = Path(output).suffix.lower()
    if not suffix:
        raise EncoderConfigurationError("Output filename needs a container extension such as .mkv, .mp4, or .mov.")
    if audio_choice in {"FLAC (lossless, 32-bit PCM)", "WavPack (lossless, 32-bit PCM)"} and suffix != ".mkv":
        raise EncoderConfigurationError("FLAC and WavPack output require .mkv in this version for reliable video muxing.")
    if audio_choice == "ALAC (lossless, 32-bit PCM)" and suffix not in {".mp4", ".m4v", ".mov", ".mkv"}:
        raise EncoderConfigurationError("ALAC output should use .mp4, .m4v, .mov, or .mkv.")
    if audio_choice == "AAC" and suffix not in {".mp4", ".m4v", ".mov", ".mkv"}:
        raise EncoderConfigurationError("AAC output should use .mp4, .m4v, .mov, or .mkv.")


def recommended_extension(audio_choice: str) -> str:
    if audio_choice in {"FLAC (lossless, 32-bit PCM)", "WavPack (lossless, 32-bit PCM)"}:
        return ".mkv"
    return ".mp4"
