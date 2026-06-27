"""Print FFmpeg encoders and representative rate-control command fragments.
Run after setting FFMPEG_PATH or placing ffmpeg.exe in PATH.
"""
from app.encoding import EncodingSettings, available_audio_choices, available_video_encoders, video_encode_args
from app.ffmpeg_io import find_ffmpeg

ffmpeg = find_ffmpeg()
if not ffmpeg:
    raise SystemExit("FFmpeg not found.")

print("FFmpeg:", ffmpeg)
print("\nVideo encoders:")
for spec in available_video_encoders(ffmpeg):
    print("-", spec.label)
    for rc in ("CBR", "VBR", "CRF", "CQP"):
        settings = EncodingSettings(
            encoder_key=spec.key,
            rate_control=rc,
            bitrate_mbps=20,
            max_bitrate_mbps=35,
            buffer_mbps=40,
            quality=18,
            preset="Quality",
            audio_choice="AAC",
            audio_bitrate_kbps=320,
        )
        print("  ", rc, "→", " ".join(video_encode_args(spec, settings)))

print("\nAudio choices:")
for choice in available_audio_choices(ffmpeg):
    print("-", choice)
