from __future__ import annotations

"""Portable JSON preset files for NES Video Post Processor.

Preset files deliberately contain processing and encoding settings only. They do
not store source/output paths, FFmpeg paths, or preview frame numbers, so a
preset can be safely shared between systems.
"""

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Mapping

PRESET_SCHEMA_VERSION = 1
PRESET_APPLICATION = "NES Video Post Processor"
PRESET_EXTENSION = ".nesvpp.json"


class PresetFormatError(ValueError):
    """Raised when a preset file is not a supported NES VPP preset."""


def _require_mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise PresetFormatError(f"{name} 必须是对象。")
    return value


def build_preset(*, kind: str, processing: Mapping[str, Any], video: Mapping[str, Any] | None = None,
                 audio: Mapping[str, Any] | None = None) -> dict[str, Any]:
    if kind not in {"image", "full"}:
        raise ValueError(f"Unsupported preset kind: {kind}")
    payload: dict[str, Any] = {
        "application": PRESET_APPLICATION,
        "schema_version": PRESET_SCHEMA_VERSION,
        "kind": kind,
        "created_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "processing": dict(processing),
    }
    if kind == "full":
        payload["video_encoding"] = dict(video or {})
        payload["audio_encoding"] = dict(audio or {})
    return payload


def save_preset(path: str | Path, payload: Mapping[str, Any]) -> Path:
    output = Path(path)
    if output.suffix.lower() != ".json":
        output = output.with_suffix(PRESET_EXTENSION)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(dict(payload), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return output


def load_preset(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    try:
        raw = json.loads(source.read_text(encoding="utf-8-sig"))
    except OSError as exc:
        raise PresetFormatError(f"无法读取预设文件：{exc}") from exc
    except json.JSONDecodeError as exc:
        raise PresetFormatError(f"预设文件不是有效 JSON：第 {exc.lineno} 行，第 {exc.colno} 列。") from exc

    data = _require_mapping(raw, "根对象")
    if data.get("application") != PRESET_APPLICATION:
        raise PresetFormatError("这不是 NES 视频后期处理器的预设文件。")
    if data.get("schema_version") != PRESET_SCHEMA_VERSION:
        raise PresetFormatError(
            f"不支持的预设版本：{data.get('schema_version')!r}（当前支持 {PRESET_SCHEMA_VERSION}）。"
        )
    kind = data.get("kind")
    if kind not in {"image", "full"}:
        raise PresetFormatError("预设 kind 必须是 image 或 full。")
    _require_mapping(data.get("processing"), "processing")
    if kind == "full":
        _require_mapping(data.get("video_encoding"), "video_encoding")
        _require_mapping(data.get("audio_encoding"), "audio_encoding")
    return data


def mapping_section(data: Mapping[str, Any], name: str) -> dict[str, Any]:
    """Return a validated object section from an already loaded preset."""
    return _require_mapping(data.get(name), name)
