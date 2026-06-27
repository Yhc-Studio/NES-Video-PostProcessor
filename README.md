# NES Video Post Processor v0.3

FCEUX 无损 AVI 的离线后处理工具。FCEUX 负责录制低分辨率、无损原始视频；本工具负责 PAL / NTSC 风格处理、单帧预览、点采样输出和 FFmpeg 编码。

## v0.3 新增

- 预览区由 **Original / Filtered / Final** 三栏改为两栏：**Original / Final output**。
- 新增动态 FFmpeg 编码器扫描。工具从所选 FFmpeg 的 `-encoders` 输出中寻找可用编码器，不把某个显卡厂商编码器硬编码为必然可用。
- 视频编码器支持：
  - CPU：H.264 / AVC、HEVC / H.265、AV1（优先 SVT-AV1）。
  - Intel：H.264 / HEVC / AV1 Quick Sync Video（QSV）。
  - AMD：H.264 / HEVC / AV1 AMF。
  - NVIDIA：H.264 / HEVC / AV1 NVENC。
- 码率控制：**CBR、VBR、CRF、CQP**，并提供 Target Mbps、Max Mbps、Buffer Mbits、Quality/CRF/QP 与质量预设。
- 音频编码器：Copy source audio、AAC、FLAC 32-bit PCM、ALAC 32-bit PCM、WavPack 32-bit PCM。
- 保留 Windows Per-Monitor DPI Awareness v2、高 DPI Tk 缩放、可伸缩布局与双栏可拖动预览。

## 重要的编码器兼容性说明

FFmpeg 能列出某个硬件编码器，只说明该 FFmpeg 构建包含对应 wrapper；是否能真正开始编码仍由本机 GPU 和驱动决定。比如 `av1_nvenc` 需要支持 AV1 NVENC 的 NVIDIA GPU，Intel/AMD 同理。工具会在最终编码阶段给出 FFmpeg 的原始错误，方便判断是设备、驱动、容器还是参数不兼容。

硬件编码器并不都支持“字面意义上的 CRF”：

- NVIDIA：CRF 选项映射到 `VBR + CQ` 的常量质量模式。
- Intel QSV：CRF 映射到 `ICQ / global_quality`；CQP 映射到 `global_quality + qscale`。
- AMD AMF：CRF 映射到最接近的 `CQP` 常量质量模式。
- CPU libx264/libx265/SVT-AV1 使用实际的 CRF / QP 选项。

因此 UI 统一提供 CBR、VBR、CRF、CQP，但日志会显示所选后端的真实 FFmpeg 命令。

## 音频与容器

| 音频选择 | 编码方式 | 推荐 / 限制容器 |
|---|---|---|
| Copy source audio | 不转码 | 取决于源音频与目标容器 |
| AAC | 有损 | `.mp4`、`.m4v`、`.mov`、`.mkv` |
| FLAC 32-bit PCM | 无损 | 仅 `.mkv`（本版本强制） |
| ALAC 32-bit PCM | 无损 | `.mp4`、`.m4v`、`.mov`、`.mkv` |
| WavPack 32-bit PCM | 无损 | 仅 `.mkv`（本版本强制） |

“32-bit PCM”是编码器输入采样格式。若 FCEUX 原录音本来是 16-bit，重编码成 32-bit 不会凭空增加音频细节；它只是以 32-bit 容器/采样格式保存转换后的 PCM 数据。

## 输出尺寸

PAL 3x 常用链路：

```text
256×240 → PAL 3x → 768×240 → vertical 3x → 768×720
```

NES 1080p 预设：

```text
256×240 → 1152×1080
```

它是 4.5× point/nearest 映射，因此像素块不会全部等大；这是固定 1080 高度下的预期结果。

## 启动

1. 安装 Python 3.10 或更高版本，并勾选 **Add Python to PATH**。
2. 下载 Windows 版 FFmpeg；`ffmpeg.exe` 与 `ffprobe.exe` 应在同一目录。
3. 双击 `run_windows.bat`。
4. 选输入视频、输出路径、FFmpeg；点击 **Refresh encoders**。
5. 选 PAL 3x 或 NTSC 2x、输出布局、视频编码器、码率模式和音频编码器。
6. 用 **Load preview frame** 检查 Original / Final output。
7. 点击 **Process video**。

可选：运行 `python test_encoding.py` 可列出当前 FFmpeg 检测到的编码器与四种码率控制实际映射。

## 推荐初始设置

### 高质量兼容发布

```text
Filter: PAL 3x (FCEUX-inspired)
Layout: Filter width + vertical 3x
Video encoder: H.264 / AVC — CPU (libx264)
Rate control: CRF
Quality / CRF: 16–18
Preset: Quality
Audio encoder: AAC, 320 kbps
Container: .mp4
```

### 无损音频母版

```text
Filter: PAL 3x (FCEUX-inspired)
Layout: Filter width + vertical 3x
Video encoder: HEVC / H.265 — CPU (libx265) or hardware HEVC
Rate control: CRF / CQP
Audio encoder: FLAC (lossless, 32-bit PCM)
Container: .mkv
```

## 精确度边界

PAL / NTSC 算法从已经解码的 RGB AVI 读取帧，因此没有 FCEUX 内部 palette index 与 deemphasis 数据。PAL 是视觉接近实现；NTSC 是固定 Digital Prime 的视觉原型，不是 FCEUX `nes_ntsc` bit-exact 移植。

若未来要让 NTSC 与 FCEUX 完全一致，应把 FCEUX 的 `nes_ntsc.c/.h` 封装为 DLL 或命令行 helper，并接入本程序。

## 许可证

此项目按 GPL-2.0-or-later 提供。后续如果直接合并 FCEUX / `nes_ntsc` 源码或发布二进制，请保留相应版权、源码与许可证义务。
