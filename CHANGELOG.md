# Changelog

## v0.3

- Removed the separate Filtered preview pane; preview now shows Original and Final output only.
- Added FFmpeg encoder discovery and video encoder selection for CPU, Intel QSV, AMD AMF, and NVIDIA NVENC.
- Added H.264 / HEVC / AV1 choices where the selected FFmpeg build exposes an encoder.
- Added CBR, VBR, CRF, and CQP controls with bitrate, max bitrate, buffer, quality/QP, and preset parameters.
- Added AAC, FLAC 32-bit PCM, ALAC 32-bit PCM, and WavPack 32-bit PCM audio export choices.
- Added explicit container checks for FLAC/WavPack MKV output.

## v0.2

- Added high-DPI-aware window, preview, PAL/NTSC output layouts, and 1152x1080 NES canvas preset.
