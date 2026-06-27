from __future__ import annotations

import tempfile
from pathlib import Path

from app.presets import build_preset, load_preset, save_preset


def main() -> None:
    payload = build_preset(
        kind="full",
        processing={"filter_mode": "PAL 3x (FCEUX-inspired)", "pal": {"saturation": 100}},
        video={"encoder_key": "cpu_h264", "rate_control": "CRF", "quality": 18},
        audio={"audio_choice": "AAC", "audio_bitrate_kbps": 320},
    )
    with tempfile.TemporaryDirectory() as temp_dir:
        path = save_preset(Path(temp_dir) / "sample", payload)
        loaded = load_preset(path)
        assert loaded["kind"] == "full"
        assert loaded["processing"]["pal"]["saturation"] == 100
        assert loaded["video_encoding"]["encoder_key"] == "cpu_h264"
        assert loaded["audio_encoding"]["audio_bitrate_kbps"] == 320
    print("Preset IO smoke test passed.")


if __name__ == "__main__":
    main()
