from __future__ import annotations

import os
from pathlib import Path
import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Callable, Optional

import numpy as np
from PIL import Image, ImageTk

from .encoding import (
    AUDIO_CHOICES,
    PRESETS,
    RATE_CONTROLS,
    EncodingSettings,
    available_audio_choices,
    available_video_encoders,
    encoder_by_key,
    encoder_help_text,
    recommended_extension,
)
from .ffmpeg_io import VideoInfo, find_ffmpeg, probe_video, process_video, read_frame
from .filters import FILTERS, LAYOUTS, NtscSettings, PalSettings, render_pipeline
from .highdpi import configure_tk_scaling
from .presets import (
    PRESET_EXTENSION,
    PresetFormatError,
    build_preset,
    load_preset,
    mapping_section,
    save_preset,
)


FILTER_LABELS = {
    FILTERS[0]: "无源域滤镜（保留原始 RGB 画面）",
    FILTERS[1]: "PAL 3x（FCEUX 风格模拟）",
    FILTERS[2]: "NTSC 2x（Digital Prime 原型）",
}
LAYOUT_LABELS = {
    LAYOUTS[0]: "NES 3 倍画布（768×720）",
    LAYOUTS[1]: "NES 1080p（1152×1080）",
    LAYOUTS[2]: "8:7 画布（1234×1080）",
    LAYOUTS[3]: "7:6 画布（1344×1080）",
    LAYOUTS[4]: "4:3 画布（1440×1080）",
    LAYOUTS[5]: "16:9 画布（1920×1080）",
    LAYOUTS[6]: "自定义 point / nearest 输出尺寸",
}
PRESET_LABELS = {
    "Fast": "快速",
    "Balanced": "均衡",
    "Quality": "质量优先",
}
AUDIO_LABELS = {
    "Copy source audio": "复制源音频（不重新编码）",
    "AAC": "AAC",
    "FLAC (lossless, 32-bit PCM)": "FLAC（无损，32-bit PCM）",
    "ALAC (lossless, 32-bit PCM)": "ALAC（无损，32-bit PCM）",
    "WavPack (lossless, 32-bit PCM)": "WavPack（无损，32-bit PCM）",
}

# These defaults are the canonical v0.5 baseline values. They are used by the
# dedicated PAL/NTSC reset buttons and are intentionally independent from any
# imported preset.
PAL_DEFAULTS = PalSettings()
NTSC_DEFAULTS = NtscSettings()


def _reverse_map(mapping: dict[str, str]) -> dict[str, str]:
    return {label: key for key, label in mapping.items()}


class ScrollableFrame(ttk.Frame):
    """DPI-friendly vertical sidebar with a mouse-wheel scroll area."""

    def __init__(self, master: tk.Misc, **kwargs) -> None:
        super().__init__(master, **kwargs)
        self.canvas = tk.Canvas(self, highlightthickness=0, borderwidth=0)
        self.scrollbar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.content = ttk.Frame(self, padding=(0, 0, 8, 0))
        self._window = self.canvas.create_window((0, 0), window=self.content, anchor="nw")
        self.canvas.configure(yscrollcommand=self.scrollbar.set)

        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.scrollbar.grid(row=0, column=1, sticky="ns")
        self.rowconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)

        self.content.bind("<Configure>", self._on_content_configure)
        self.canvas.bind("<Configure>", self._on_canvas_configure)
        self.canvas.bind("<Enter>", self._bind_mousewheel)
        self.canvas.bind("<Leave>", self._unbind_mousewheel)

    def _on_content_configure(self, _event=None) -> None:
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def _on_canvas_configure(self, event) -> None:
        self.canvas.itemconfigure(self._window, width=event.width)

    def _bind_mousewheel(self, _event=None) -> None:
        self.canvas.bind_all("<MouseWheel>", self._mousewheel, add="+")
        self.canvas.bind_all("<Button-4>", self._mousewheel, add="+")
        self.canvas.bind_all("<Button-5>", self._mousewheel, add="+")

    def _unbind_mousewheel(self, _event=None) -> None:
        self.canvas.unbind_all("<MouseWheel>")
        self.canvas.unbind_all("<Button-4>")
        self.canvas.unbind_all("<Button-5>")

    def _mousewheel(self, event) -> None:
        if getattr(event, "delta", 0):
            self.canvas.yview_scroll(int(-event.delta / 120), "units")
        elif getattr(event, "num", 0) == 4:
            self.canvas.yview_scroll(-1, "units")
        elif getattr(event, "num", 0) == 5:
            self.canvas.yview_scroll(1, "units")


class ImagePreview(ttk.Frame):
    def __init__(self, master: tk.Misc, title: str) -> None:
        super().__init__(master, style="Panel.TFrame", padding=6)
        self._image: Optional[Image.Image] = None
        self._photo: Optional[ImageTk.PhotoImage] = None
        self._caption = tk.StringVar(value=title)
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)
        self.canvas = tk.Canvas(self, highlightthickness=0, background="#1f2329", borderwidth=0)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        ttk.Label(self, textvariable=self._caption, style="PreviewCaption.TLabel", anchor="center").grid(
            row=1, column=0, sticky="ew", pady=(6, 0)
        )
        self.canvas.bind("<Configure>", self._redraw)

    def set_frame(self, frame: np.ndarray, caption: str) -> None:
        self._image = Image.fromarray(frame, mode="RGB")
        self._caption.set(caption)
        self._redraw()

    def clear(self, caption: str) -> None:
        self._image = None
        self._photo = None
        self._caption.set(caption)
        self.canvas.delete("all")

    def _redraw(self, _event=None) -> None:
        self.canvas.delete("all")
        if self._image is None:
            self.canvas.create_text(
                self.canvas.winfo_width() // 2,
                self.canvas.winfo_height() // 2,
                text="尚未加载预览帧",
                fill="#b8c0cc",
            )
            return
        canvas_w = max(1, self.canvas.winfo_width())
        canvas_h = max(1, self.canvas.winfo_height())
        src_w, src_h = self._image.size
        scale = min(canvas_w / src_w, canvas_h / src_h)
        out_w = max(1, int(src_w * scale))
        out_h = max(1, int(src_h * scale))
        display = self._image.resize((out_w, out_h), Image.Resampling.NEAREST)
        self._photo = ImageTk.PhotoImage(display)
        self.canvas.create_image(canvas_w // 2, canvas_h // 2, image=self._photo, anchor="center")


class App(ttk.Frame):
    LIVE_PREVIEW_DELAY_MS = 180

    def __init__(self, master: tk.Tk) -> None:
        super().__init__(master, padding=(14, 10, 14, 12))
        self.master = master
        self.queue: queue.Queue[tuple[str, object]] = queue.Queue()
        self.running = False
        self.preview_running = False
        self.preview_pending = False
        self.preview_after_id: Optional[str] = None
        self.preview_request_id = 0
        self._scheduled_force_decode = False
        self._suppress_frame_events = False
        self._cached_original: Optional[np.ndarray] = None
        self._cached_frame_index: Optional[int] = None
        self._probed_source = ""

        self.video_info: Optional[VideoInfo] = None
        self.encoder_specs = []
        self.encoder_label_to_key: dict[str, str] = {}
        self.available_audio_values: list[str] = []

        self.input_var = tk.StringVar()
        self.output_var = tk.StringVar()
        self.ffmpeg_var = tk.StringVar(value=find_ffmpeg() or "")
        self.filter_display_var = tk.StringVar(value=FILTER_LABELS[FILTERS[1]])
        self.layout_display_var = tk.StringVar(value=LAYOUT_LABELS[LAYOUTS[0]])
        self.custom_width_var = tk.IntVar(value=1440)
        self.custom_height_var = tk.IntVar(value=1080)
        self.frame_var = tk.IntVar(value=0)
        self.frame_count_var = tk.StringVar(value="总帧数：未探测")

        self.saturation_var = tk.IntVar(value=100)
        self.notch_var = tk.IntVar(value=100)
        self.sharpness_var = tk.IntVar(value=0)
        self.contrast_var = tk.IntVar(value=100)
        self.brightness_var = tk.IntVar(value=50)

        self.ntsc_saturation_var = tk.IntVar(value=100)
        self.ntsc_contrast_var = tk.IntVar(value=100)
        self.ntsc_brightness_var = tk.IntVar(value=50)
        self.ntsc_sharpness_var = tk.IntVar(value=0)
        self.ntsc_bleed_var = tk.IntVar(value=100)
        self.ntsc_fringing_var = tk.IntVar(value=100)
        self.ntsc_artifacts_var = tk.IntVar(value=100)
        self.ntsc_hue_var = tk.IntVar(value=0)

        self.video_encoder_var = tk.StringVar()
        self.rate_control_var = tk.StringVar(value="CRF")
        self.bitrate_var = tk.DoubleVar(value=20.0)
        self.max_bitrate_var = tk.DoubleVar(value=35.0)
        self.buffer_var = tk.DoubleVar(value=40.0)
        self.quality_var = tk.IntVar(value=18)
        self.preset_display_var = tk.StringVar(value=PRESET_LABELS["Quality"])
        self.audio_display_var = tk.StringVar(value=AUDIO_LABELS["AAC"])
        self.audio_bitrate_var = tk.IntVar(value=320)
        self.audio_bitrate_text = tk.StringVar(value="320 kbps")

        self.status_var = tk.StringVar(value="就绪：请选择源视频文件，或先确认 FFmpeg 路径。")
        self.dimension_var = tk.StringVar(value="输出尺寸：请先探测视频；NES 预设以 256×240 输入为基准。")
        self.preview_note_var = tk.StringVar(value="实时预览已开启：拖动帧号或修改 PAL / NTSC / 布局参数后会自动刷新。")
        self.encoder_note_var = tk.StringVar(value="请先选择 FFmpeg，然后刷新可用编码器。")

        self._build()
        self.pack(fill="both", expand=True)
        self._refresh_encoders(silent=True)
        self.after(100, self._drain_queue)

    # ------------------------------ Internal value helpers ------------------------------
    def _filter_key(self) -> str:
        return _reverse_map(FILTER_LABELS)[self.filter_display_var.get()]

    def _layout_key(self) -> str:
        return _reverse_map(LAYOUT_LABELS)[self.layout_display_var.get()]

    def _preset_key(self) -> str:
        return _reverse_map(PRESET_LABELS)[self.preset_display_var.get()]

    def _audio_key(self) -> str:
        return _reverse_map(AUDIO_LABELS)[self.audio_display_var.get()]

    # ------------------------------ UI ------------------------------
    def _build(self) -> None:
        self.master.title("NES 视频后期处理器 v0.5.1")
        self.master.minsize(1120, 720)
        self.master.geometry("1460x900")
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        self._build_header()
        self._build_workspace()
        self._build_statusbar()
        self._refresh_dimensions()

    def _build_header(self) -> None:
        header = ttk.Frame(self, style="Header.TFrame", padding=(16, 12))
        header.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        header.columnconfigure(0, weight=1)
        ttk.Label(header, text="NES 视频后期处理器", style="Title.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Label(
            header,
            text="PAL 3x / NTSC 2x / 实时预览 / 预设导入导出 / FFmpeg 编码导出",
            style="Subtitle.TLabel",
        ).grid(row=1, column=0, sticky="w", pady=(3, 0))
        ttk.Button(header, text="刷新编码器", style="Secondary.TButton", command=self._refresh_encoders).grid(
            row=0, column=1, rowspan=2, sticky="e"
        )

    def _build_workspace(self) -> None:
        # tk.PanedWindow keeps the Canvas sidebar from collapsing on Windows/Tk.
        self.workspace = tk.PanedWindow(
            self,
            orient=tk.HORIZONTAL,
            sashwidth=8,
            sashrelief="raised",
            bd=0,
            relief="flat",
            background="#d9dee7",
            opaqueresize=True,
            showhandle=False,
        )
        self.workspace.grid(row=1, column=0, sticky="nsew")

        self.sidebar = ScrollableFrame(self.workspace, style="Sidebar.TFrame")
        self.sidebar.configure(width=460)
        self.sidebar.canvas.configure(width=440)
        self.sidebar.content.columnconfigure(0, weight=1)
        self._build_sidebar(self.sidebar.content)

        right = ttk.Frame(self.workspace, style="Main.TFrame", padding=(12, 0, 0, 0))
        right.columnconfigure(0, weight=1)
        right.rowconfigure(1, weight=1)
        self._build_main_panel(right)

        self.workspace.add(self.sidebar, minsize=420, width=460, stretch="never")
        self.workspace.add(right, minsize=620, stretch="always")
        self._workspace_positioned = False
        self.after(250, self._set_initial_workspace_sash)

    def _set_initial_workspace_sash(self) -> None:
        if self._workspace_positioned or not self.workspace.winfo_exists():
            return
        total_width = self.workspace.winfo_width()
        if total_width < 980:
            self.after(100, self._set_initial_workspace_sash)
            return
        sash_x = max(420, min(480, total_width - 620))
        self.workspace.sash_place(0, sash_x, 0)
        self._workspace_positioned = True

    def _build_sidebar(self, parent: ttk.Frame) -> None:
        self._build_file_card(parent)
        self._build_processing_card(parent)
        self._build_pal_card(parent)
        self._build_ntsc_card(parent)
        self._build_video_encoding_card(parent)
        self._build_audio_card(parent)
        self._build_preset_card(parent)
        self._build_action_card(parent)

    def _card(self, parent: ttk.Frame, title: str, row: int) -> ttk.LabelFrame:
        card = ttk.LabelFrame(parent, text=title, style="Card.TLabelframe", padding=10)
        card.grid(row=row, column=0, sticky="ew", pady=(0, 10))
        card.columnconfigure(1, weight=1)
        return card

    def _build_file_card(self, parent: ttk.Frame) -> None:
        card = self._card(parent, "文件与运行环境", 0)
        self._file_row(card, 0, "源视频", self.input_var, self._pick_input, "浏览…")
        self._file_row(card, 1, "输出文件", self.output_var, self._pick_output, "另存为…")
        self._file_row(card, 2, "FFmpeg", self.ffmpeg_var, self._pick_ffmpeg, "选择…")
        ttk.Button(card, text="探测输入视频并开始实时预览", style="Secondary.TButton", command=self._probe).grid(
            row=3, column=0, columnspan=3, sticky="ew", pady=(8, 0)
        )

    def _build_processing_card(self, parent: ttk.Frame) -> None:
        card = self._card(parent, "画面处理", 1)
        ttk.Label(card, text="源域滤镜").grid(row=0, column=0, sticky="w", pady=3)
        filter_box = ttk.Combobox(card, textvariable=self.filter_display_var, values=list(FILTER_LABELS.values()), state="readonly")
        filter_box.grid(row=0, column=1, columnspan=2, sticky="ew", pady=3)
        filter_box.bind("<<ComboboxSelected>>", self._on_visual_settings_changed)

        ttk.Label(card, text="输出布局").grid(row=1, column=0, sticky="w", pady=3)
        layout_box = ttk.Combobox(card, textvariable=self.layout_display_var, values=list(LAYOUT_LABELS.values()), state="readonly")
        layout_box.grid(row=1, column=1, columnspan=2, sticky="ew", pady=3)
        layout_box.bind("<<ComboboxSelected>>", self._on_layout_changed)

        ttk.Label(card, text="自定义宽度").grid(row=2, column=0, sticky="w", pady=(7, 3))
        self.custom_width_spin = ttk.Spinbox(card, from_=1, to=7680, textvariable=self.custom_width_var, width=11)
        self.custom_width_spin.grid(row=2, column=1, sticky="w", pady=(7, 3))
        self.custom_width_spin.bind("<KeyRelease>", self._on_visual_settings_changed)
        self.custom_width_spin.bind("<FocusOut>", self._on_visual_settings_changed)
        ttk.Label(card, text="自定义高度").grid(row=3, column=0, sticky="w", pady=3)
        self.custom_height_spin = ttk.Spinbox(card, from_=1, to=4320, textvariable=self.custom_height_var, width=11)
        self.custom_height_spin.grid(row=3, column=1, sticky="w", pady=3)
        self.custom_height_spin.bind("<KeyRelease>", self._on_visual_settings_changed)
        self.custom_height_spin.bind("<FocusOut>", self._on_visual_settings_changed)
        ttk.Label(card, textvariable=self.dimension_var, style="Hint.TLabel", wraplength=405, justify="left").grid(
            row=4, column=0, columnspan=3, sticky="ew", pady=(8, 0)
        )
        self._sync_custom_size_state()

    def _build_pal_card(self, parent: ttk.Frame) -> None:
        card = self._card(parent, "PAL 3x 参数（实时预览）", 2)
        card.columnconfigure(0, weight=1)
        self._slider_row(card, 0, "饱和度", self.saturation_var, 0, 200, self._on_visual_settings_changed)
        self._slider_row(card, 1, "陷波强度", self.notch_var, 0, 100, self._on_visual_settings_changed)
        self._slider_row(card, 2, "锐度", self.sharpness_var, -50, 50, self._on_visual_settings_changed)
        self._slider_row(card, 3, "对比度", self.contrast_var, 0, 200, self._on_visual_settings_changed)
        self._slider_row(card, 4, "亮度", self.brightness_var, 0, 100, self._on_visual_settings_changed)
        buttons = ttk.Frame(card)
        buttons.grid(row=5, column=0, sticky="ew", pady=(7, 0))
        buttons.columnconfigure(0, weight=1)
        ttk.Button(
            buttons, text="恢复 PAL 默认参数", style="Secondary.TButton", command=self._restore_pal_defaults
        ).grid(row=0, column=0, sticky="ew")
        ttk.Label(card, text="仅在 PAL 3x 滤镜下参与输出；拖动后会自动刷新当前帧。", style="Hint.TLabel", wraplength=405).grid(
            row=6, column=0, sticky="ew", pady=(7, 0)
        )

    def _build_ntsc_card(self, parent: ttk.Frame) -> None:
        card = self._card(parent, "NTSC 2x 参数（实时预览）", 3)
        card.columnconfigure(0, weight=1)
        self._slider_row(card, 0, "饱和度", self.ntsc_saturation_var, 0, 200, self._on_visual_settings_changed)
        self._slider_row(card, 1, "对比度", self.ntsc_contrast_var, 0, 200, self._on_visual_settings_changed)
        self._slider_row(card, 2, "亮度", self.ntsc_brightness_var, 0, 100, self._on_visual_settings_changed)
        self._slider_row(card, 3, "锐度", self.ntsc_sharpness_var, -100, 100, self._on_visual_settings_changed)
        self._slider_row(card, 4, "色彩串扰（Bleed）", self.ntsc_bleed_var, 0, 200, self._on_visual_settings_changed)
        self._slider_row(card, 5, "色边（Fringing）", self.ntsc_fringing_var, 0, 200, self._on_visual_settings_changed)
        self._slider_row(card, 6, "相位伪影（Artifacts）", self.ntsc_artifacts_var, 0, 200, self._on_visual_settings_changed)
        self._slider_row(card, 7, "色相（Hue）", self.ntsc_hue_var, -180, 180, self._on_visual_settings_changed)
        buttons = ttk.Frame(card)
        buttons.grid(row=8, column=0, sticky="ew", pady=(7, 0))
        buttons.columnconfigure(0, weight=1)
        ttk.Button(
            buttons, text="恢复 NTSC 默认参数", style="Secondary.TButton", command=self._restore_ntsc_defaults
        ).grid(row=0, column=0, sticky="ew")
        ttk.Label(card, text="仅在 NTSC 2x 滤镜下参与输出。该版本仍为 RGB 域视觉原型，不是 FCEUX nes_ntsc 的逐像素复刻。", style="Hint.TLabel", wraplength=405).grid(
            row=9, column=0, sticky="ew", pady=(7, 0)
        )

    def _build_video_encoding_card(self, parent: ttk.Frame) -> None:
        card = self._card(parent, "视频编码", 4)
        ttk.Label(card, text="视频编码器").grid(row=0, column=0, sticky="w", pady=3)
        self.encoder_box = ttk.Combobox(card, textvariable=self.video_encoder_var, state="readonly")
        self.encoder_box.grid(row=0, column=1, columnspan=2, sticky="ew", pady=3)
        self.encoder_box.bind("<<ComboboxSelected>>", lambda _e: self._refresh_encoder_note())

        ttk.Label(card, text="码率控制").grid(row=1, column=0, sticky="w", pady=(7, 3))
        rc_box = ttk.Combobox(card, textvariable=self.rate_control_var, values=RATE_CONTROLS, state="readonly", width=10)
        rc_box.grid(row=1, column=1, sticky="w", pady=(7, 3))
        rc_box.bind("<<ComboboxSelected>>", lambda _e: self._refresh_encoder_note())
        ttk.Label(card, text="速度预设").grid(row=1, column=2, sticky="w", pady=(7, 3), padx=(10, 0))
        ttk.Combobox(card, textvariable=self.preset_display_var, values=list(PRESET_LABELS.values()), state="readonly", width=12).grid(
            row=2, column=2, sticky="ew", pady=3, padx=(10, 0)
        )

        self._labeled_spin(card, 2, 0, "目标码率（Mbps）", self.bitrate_var, 0.1, 1000.0, 0.5)
        self._labeled_spin(card, 2, 1, "最大码率（Mbps）", self.max_bitrate_var, 0.1, 1000.0, 0.5)
        self._labeled_spin(card, 3, 0, "缓冲区（Mbits）", self.buffer_var, 0.1, 4000.0, 0.5)
        self._labeled_spin(card, 3, 1, "质量 / CRF / QP", self.quality_var, 0, 255)
        ttk.Label(card, textvariable=self.encoder_note_var, style="Hint.TLabel", wraplength=405, justify="left").grid(
            row=4, column=0, columnspan=3, sticky="ew", pady=(8, 0)
        )

    def _build_audio_card(self, parent: ttk.Frame) -> None:
        card = self._card(parent, "音频编码", 5)
        card.columnconfigure(1, weight=1)
        ttk.Label(card, text="音频格式").grid(row=0, column=0, sticky="w", pady=3)
        self.audio_box = ttk.Combobox(card, textvariable=self.audio_display_var, state="readonly")
        self.audio_box.grid(row=0, column=1, sticky="ew", pady=3)
        self.audio_box.bind("<<ComboboxSelected>>", lambda _e: self._on_audio_choice_changed())
        self._slider_row(card, 1, "AAC 码率", self.audio_bitrate_var, 32, 1024, self._on_aac_bitrate_changed, step=16, value_text=self.audio_bitrate_text)
        ttk.Label(card, text="AAC 码率不会改变画面预览。FLAC / WavPack 默认建议使用 MKV 封装。", style="Hint.TLabel", wraplength=405).grid(
            row=2, column=0, columnspan=2, sticky="ew", pady=(7, 0)
        )
        self._sync_audio_bitrate_state()

    def _build_preset_card(self, parent: ttk.Frame) -> None:
        card = self._card(parent, "预设管理", 6)
        card.columnconfigure(0, weight=1)
        card.columnconfigure(1, weight=1)
        ttk.Button(card, text="导出画面预设…", style="Secondary.TButton", command=lambda: self._export_preset("image")).grid(
            row=0, column=0, sticky="ew", pady=(0, 6), padx=(0, 4)
        )
        ttk.Button(card, text="导出完整预设…", style="Secondary.TButton", command=lambda: self._export_preset("full")).grid(
            row=0, column=1, sticky="ew", pady=(0, 6), padx=(4, 0)
        )
        ttk.Button(card, text="导入预设…", style="Secondary.TButton", command=self._import_preset).grid(
            row=1, column=0, columnspan=2, sticky="ew"
        )
        ttk.Label(
            card,
            text="画面预设保存滤镜、布局及 PAL/NTSC 参数；完整预设还会保存视频编码和音频编码。预设不会保存源视频、输出路径、FFmpeg 路径或预览帧号。",
            style="Hint.TLabel", wraplength=405, justify="left",
        ).grid(row=2, column=0, columnspan=2, sticky="ew", pady=(7, 0))

    def _build_action_card(self, parent: ttk.Frame) -> None:
        card = self._card(parent, "任务操作", 7)
        card.columnconfigure(0, weight=1)
        self.start_button = ttk.Button(card, text="开始处理并导出", style="Accent.TButton", command=self._start)
        self.start_button.grid(row=0, column=0, sticky="ew")
        ttk.Label(card, text="预览会自动更新；开始导出前可拖动右侧帧号滑条检查多个场景。", style="Hint.TLabel", wraplength=405).grid(
            row=1, column=0, sticky="ew", pady=(7, 0)
        )

    def _build_main_panel(self, parent: ttk.Frame) -> None:
        toolbar = ttk.Frame(parent, style="Panel.TFrame", padding=(10, 8))
        toolbar.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        toolbar.columnconfigure(3, weight=1)
        ttk.Label(toolbar, text="预览帧号").grid(row=0, column=0, sticky="w")
        frame_spin = ttk.Spinbox(toolbar, from_=0, to=10_000_000, textvariable=self.frame_var, width=11)
        frame_spin.grid(row=0, column=1, sticky="w", padx=(7, 10))
        frame_spin.bind("<Return>", self._on_frame_spin_commit)
        frame_spin.bind("<FocusOut>", self._on_frame_spin_commit)
        ttk.Label(toolbar, textvariable=self.frame_count_var, style="Hint.TLabel").grid(row=0, column=2, sticky="w")
        ttk.Label(toolbar, text="实时预览已开启：停止拖动约 0.18 秒后自动刷新。", style="Hint.TLabel").grid(
            row=0, column=3, sticky="e", padx=(14, 0)
        )

        self.frame_scale = ttk.Scale(toolbar, from_=0, to=1, orient="horizontal", command=self._on_frame_scale)
        self.frame_scale.grid(row=1, column=0, columnspan=4, sticky="ew", pady=(8, 0))

        notebook = ttk.Notebook(parent)
        notebook.grid(row=1, column=0, sticky="nsew")

        preview_tab = ttk.Frame(notebook, padding=8)
        preview_tab.columnconfigure(0, weight=1)
        preview_tab.rowconfigure(0, weight=1)
        paned = ttk.Panedwindow(preview_tab, orient="horizontal")
        paned.grid(row=0, column=0, sticky="nsew")
        self.preview_original = ImagePreview(paned, "原始画面")
        self.preview_final = ImagePreview(paned, "最终输出")
        paned.add(self.preview_original, weight=1)
        paned.add(self.preview_final, weight=1)
        ttk.Label(preview_tab, textvariable=self.preview_note_var, style="Hint.TLabel", wraplength=900, justify="left").grid(
            row=1, column=0, sticky="ew", pady=(8, 0)
        )
        notebook.add(preview_tab, text="画面预览")

        log_tab = ttk.Frame(notebook, padding=8)
        log_tab.columnconfigure(0, weight=1)
        log_tab.rowconfigure(0, weight=1)
        self.log_text = tk.Text(log_tab, wrap="word", state="disabled", background="#1f2329", foreground="#e7eaf0", insertbackground="#ffffff")
        log_scroll = ttk.Scrollbar(log_tab, orient="vertical", command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=log_scroll.set)
        self.log_text.grid(row=0, column=0, sticky="nsew")
        log_scroll.grid(row=0, column=1, sticky="ns")
        notebook.add(log_tab, text="处理日志")

    def _build_statusbar(self) -> None:
        footer = ttk.Frame(self, style="Status.TFrame", padding=(10, 7))
        footer.grid(row=2, column=0, sticky="ew", pady=(10, 0))
        footer.columnconfigure(0, weight=1)
        self.progress = ttk.Progressbar(footer, orient="horizontal", mode="determinate")
        self.progress.grid(row=0, column=0, sticky="ew")
        ttk.Label(footer, textvariable=self.status_var, style="Status.TLabel").grid(row=1, column=0, sticky="w", pady=(5, 0))

    @staticmethod
    def _file_row(parent: ttk.Frame, row: int, label: str, variable: tk.StringVar, command: Callable[[], None], button: str) -> None:
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=3)
        ttk.Entry(parent, textvariable=variable).grid(row=row, column=1, sticky="ew", pady=3, padx=(9, 7))
        ttk.Button(parent, text=button, style="Secondary.TButton", command=command).grid(row=row, column=2, sticky="ew", pady=3)

    @staticmethod
    def _labeled_spin(parent: ttk.Frame, row: int, col: int, label: str, variable: tk.Variable, low: float, high: float, increment: float = 1.0) -> None:
        cell = ttk.Frame(parent)
        cell.grid(row=row, column=col, sticky="ew", padx=(0, 8) if col == 0 else (8, 0), pady=3)
        ttk.Label(cell, text=label).pack(anchor="w")
        ttk.Spinbox(cell, from_=low, to=high, increment=increment, textvariable=variable, width=12).pack(anchor="w", pady=(2, 0))

    def _slider_row(
        self,
        parent: ttk.Frame,
        row: int,
        label: str,
        variable: tk.IntVar,
        low: int,
        high: int,
        callback: Callable[..., None],
        *,
        step: int = 1,
        value_text: Optional[tk.StringVar] = None,
    ) -> ttk.Scale:
        cell = ttk.Frame(parent)
        cell.grid(row=row, column=0, sticky="ew", pady=(3, 5))
        cell.columnconfigure(0, weight=1)
        text_var = value_text or tk.StringVar(value=str(variable.get()))
        if value_text is None:
            def update_text(*_args) -> None:
                text_var.set(str(int(variable.get())))
            variable.trace_add("write", update_text)
        ttk.Label(cell, text=label).grid(row=0, column=0, sticky="w")
        ttk.Label(cell, textvariable=text_var, style="Hint.TLabel").grid(row=0, column=1, sticky="e")
        scale = ttk.Scale(
            cell,
            from_=low,
            to=high,
            orient="horizontal",
            variable=variable,
            command=lambda value, v=variable, st=step, cb=callback: self._on_int_scale(v, value, st, cb),
        )
        scale.set(variable.get())
        scale.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(2, 0))
        return scale

    def _on_int_scale(self, variable: tk.IntVar, value: str, step: int, callback: Callable[..., None]) -> None:
        try:
            raw = float(value)
        except ValueError:
            return
        snapped = int(round(raw / step) * step)
        if variable.get() != snapped:
            variable.set(snapped)
        callback()

    # ------------------------------ General UI behavior ------------------------------
    def _on_layout_changed(self, _event=None) -> None:
        self._sync_custom_size_state()
        self._on_visual_settings_changed()

    def _on_visual_settings_changed(self, _event=None) -> None:
        self._refresh_dimensions()
        self._schedule_preview(force_decode=False)

    def _sync_custom_size_state(self) -> None:
        custom = self._layout_key() == LAYOUTS[6]
        state = "normal" if custom else "disabled"
        self.custom_width_spin.configure(state=state)
        self.custom_height_spin.configure(state=state)

    def _sync_audio_bitrate_state(self) -> None:
        # ttk.Scale does not offer a portable disabled state lookup after being
        # wrapped, so retain a reference via the first child scale of the card.
        # The GUI remains clear even when AAC is not selected: the value is
        # visible but does not affect FLAC/ALAC/WavPack/copy audio.
        self.audio_bitrate_text.set(f"{int(self.audio_bitrate_var.get())} kbps")

    def _on_aac_bitrate_changed(self, _event=None) -> None:
        self.audio_bitrate_text.set(f"{int(self.audio_bitrate_var.get())} kbps")
        # Audio bitrate never changes the pixel result, so no unnecessary
        # preview decode/render is launched here.

    def _on_audio_choice_changed(self) -> None:
        self._sync_audio_bitrate_state()
        if not self.output_var.get().strip() and self.input_var.get().strip():
            p = Path(self.input_var.get())
            self.output_var.set(str(p.with_name(p.stem + "_processed" + recommended_extension(self._audio_key()))))

    def _log(self, text: str) -> None:
        self.log_text.configure(state="normal")
        self.log_text.insert("end", text.rstrip() + "\n")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _ffmpeg(self) -> str:
        result = find_ffmpeg(self.ffmpeg_var.get().strip() or None)
        if not result:
            raise RuntimeError("未找到 FFmpeg。请手动选择 ffmpeg.exe，或将它加入系统 PATH。")
        return result

    def _pal_settings(self) -> PalSettings:
        return PalSettings(
            saturation=int(self.saturation_var.get()),
            notch=int(self.notch_var.get()),
            sharpness=int(self.sharpness_var.get()),
            contrast=int(self.contrast_var.get()),
            brightness=int(self.brightness_var.get()),
        )

    def _ntsc_settings(self) -> NtscSettings:
        return NtscSettings(
            saturation=int(self.ntsc_saturation_var.get()),
            contrast=int(self.ntsc_contrast_var.get()),
            brightness=int(self.ntsc_brightness_var.get()),
            sharpness=int(self.ntsc_sharpness_var.get()),
            bleed=int(self.ntsc_bleed_var.get()),
            fringing=int(self.ntsc_fringing_var.get()),
            artifacts=int(self.ntsc_artifacts_var.get()),
            hue=int(self.ntsc_hue_var.get()),
        )

    def _encoding_settings(self) -> EncodingSettings:
        label = self.video_encoder_var.get()
        key = self.encoder_label_to_key.get(label)
        if not key:
            raise RuntimeError("请刷新编码器列表，并选择一个可用的视频编码器。")
        return EncodingSettings(
            encoder_key=key,
            rate_control=self.rate_control_var.get(),
            bitrate_mbps=float(self.bitrate_var.get()),
            max_bitrate_mbps=float(self.max_bitrate_var.get()),
            buffer_mbps=float(self.buffer_var.get()),
            quality=int(self.quality_var.get()),
            preset=self._preset_key(),
            audio_choice=self._audio_key(),
            audio_bitrate_kbps=int(self.audio_bitrate_var.get()),
        )

    # ------------------------------ Defaults / presets ------------------------------
    @staticmethod
    def _clamp_int(value: object, low: int, high: int, fallback: int) -> int:
        try:
            return max(low, min(high, int(value)))
        except (TypeError, ValueError):
            return fallback

    @staticmethod
    def _clamp_float(value: object, low: float, high: float, fallback: float) -> float:
        try:
            return max(low, min(high, float(value)))
        except (TypeError, ValueError):
            return fallback

    def _restore_pal_defaults(self) -> None:
        self.saturation_var.set(PAL_DEFAULTS.saturation)
        self.notch_var.set(PAL_DEFAULTS.notch)
        self.sharpness_var.set(PAL_DEFAULTS.sharpness)
        self.contrast_var.set(PAL_DEFAULTS.contrast)
        self.brightness_var.set(PAL_DEFAULTS.brightness)
        self.status_var.set("PAL 3x 参数已恢复为默认值。")
        self._on_visual_settings_changed()

    def _restore_ntsc_defaults(self) -> None:
        self.ntsc_saturation_var.set(NTSC_DEFAULTS.saturation)
        self.ntsc_contrast_var.set(NTSC_DEFAULTS.contrast)
        self.ntsc_brightness_var.set(NTSC_DEFAULTS.brightness)
        self.ntsc_sharpness_var.set(NTSC_DEFAULTS.sharpness)
        self.ntsc_bleed_var.set(NTSC_DEFAULTS.bleed)
        self.ntsc_fringing_var.set(NTSC_DEFAULTS.fringing)
        self.ntsc_artifacts_var.set(NTSC_DEFAULTS.artifacts)
        self.ntsc_hue_var.set(NTSC_DEFAULTS.hue)
        self.status_var.set("NTSC 2x 参数已恢复为默认值。")
        self._on_visual_settings_changed()

    def _processing_preset_section(self) -> dict[str, object]:
        return {
            "filter_mode": self._filter_key(),
            "layout": self._layout_key(),
            "custom_width": int(self.custom_width_var.get()),
            "custom_height": int(self.custom_height_var.get()),
            "pal": {
                "saturation": int(self.saturation_var.get()),
                "notch": int(self.notch_var.get()),
                "sharpness": int(self.sharpness_var.get()),
                "contrast": int(self.contrast_var.get()),
                "brightness": int(self.brightness_var.get()),
            },
            "ntsc": {
                "saturation": int(self.ntsc_saturation_var.get()),
                "contrast": int(self.ntsc_contrast_var.get()),
                "brightness": int(self.ntsc_brightness_var.get()),
                "sharpness": int(self.ntsc_sharpness_var.get()),
                "bleed": int(self.ntsc_bleed_var.get()),
                "fringing": int(self.ntsc_fringing_var.get()),
                "artifacts": int(self.ntsc_artifacts_var.get()),
                "hue": int(self.ntsc_hue_var.get()),
            },
        }

    def _video_preset_section(self) -> dict[str, object]:
        return {
            "encoder_key": self.encoder_label_to_key.get(self.video_encoder_var.get(), ""),
            "rate_control": self.rate_control_var.get(),
            "bitrate_mbps": float(self.bitrate_var.get()),
            "max_bitrate_mbps": float(self.max_bitrate_var.get()),
            "buffer_mbps": float(self.buffer_var.get()),
            "quality": int(self.quality_var.get()),
            "preset": self._preset_key(),
        }

    def _audio_preset_section(self) -> dict[str, object]:
        return {
            "audio_choice": self._audio_key(),
            "audio_bitrate_kbps": int(self.audio_bitrate_var.get()),
        }

    def _export_preset(self, kind: str) -> None:
        default_name = "nes_video_picture_preset" if kind == "image" else "nes_video_full_preset"
        path = filedialog.asksaveasfilename(
            title="导出画面预设" if kind == "image" else "导出完整预设",
            defaultextension=PRESET_EXTENSION,
            initialfile=default_name + PRESET_EXTENSION,
            filetypes=[("NES 视频后期处理器预设", "*.nesvpp.json"), ("JSON 文件", "*.json"), ("所有文件", "*.*")],
        )
        if not path:
            return
        try:
            payload = build_preset(
                kind=kind,
                processing=self._processing_preset_section(),
                video=self._video_preset_section() if kind == "full" else None,
                audio=self._audio_preset_section() if kind == "full" else None,
            )
            saved = save_preset(path, payload)
            description = "画面预设" if kind == "image" else "完整预设"
            self.status_var.set(f"已导出{description}：{saved.name}")
            self._log(f"已导出{description}：{saved}")
        except Exception as exc:
            messagebox.showerror("导出预设失败", str(exc))

    def _import_preset(self) -> None:
        path = filedialog.askopenfilename(
            title="导入预设",
            filetypes=[("NES 视频后期处理器预设", "*.nesvpp.json *.json"), ("所有文件", "*.*")],
        )
        if not path:
            return
        try:
            preset = load_preset(path)
            notes = self._apply_preset(preset)
            kind = "画面预设" if preset["kind"] == "image" else "完整预设"
            suffix = "；".join(notes)
            self.status_var.set(f"已导入{kind}：{Path(path).name}" + (f"（{suffix}）" if suffix else ""))
            self._log(f"已导入{kind}：{path}" + (f"；{suffix}" if suffix else ""))
            self._refresh_dimensions()
            self._refresh_encoder_note()
            self._schedule_preview(force_decode=False, delay=0)
        except PresetFormatError as exc:
            messagebox.showerror("导入预设失败", str(exc))
        except Exception as exc:
            messagebox.showerror("导入预设失败", f"无法应用预设：{exc}")

    def _apply_preset(self, preset: dict[str, object]) -> list[str]:
        notes: list[str] = []
        processing = mapping_section(preset, "processing")
        self._apply_processing_preset(processing, notes)
        if preset.get("kind") == "full":
            self._apply_video_preset(mapping_section(preset, "video_encoding"), notes)
            self._apply_audio_preset(mapping_section(preset, "audio_encoding"), notes)
        self._sync_custom_size_state()
        self._sync_audio_bitrate_state()
        return notes

    def _apply_processing_preset(self, data: dict[str, object], notes: list[str]) -> None:
        filter_mode = data.get("filter_mode")
        if filter_mode in FILTERS:
            self.filter_display_var.set(FILTER_LABELS[str(filter_mode)])
        else:
            notes.append("滤镜模式不受支持，已保留当前值")

        layout = data.get("layout")
        if layout in LAYOUTS:
            self.layout_display_var.set(LAYOUT_LABELS[str(layout)])
        else:
            notes.append("输出布局不受支持，已保留当前值")

        self.custom_width_var.set(self._clamp_int(data.get("custom_width"), 1, 7680, self.custom_width_var.get()))
        self.custom_height_var.set(self._clamp_int(data.get("custom_height"), 1, 4320, self.custom_height_var.get()))

        pal = data.get("pal")
        if isinstance(pal, dict):
            self.saturation_var.set(self._clamp_int(pal.get("saturation"), 0, 200, PAL_DEFAULTS.saturation))
            self.notch_var.set(self._clamp_int(pal.get("notch"), 0, 100, PAL_DEFAULTS.notch))
            self.sharpness_var.set(self._clamp_int(pal.get("sharpness"), -50, 50, PAL_DEFAULTS.sharpness))
            self.contrast_var.set(self._clamp_int(pal.get("contrast"), 0, 200, PAL_DEFAULTS.contrast))
            self.brightness_var.set(self._clamp_int(pal.get("brightness"), 0, 100, PAL_DEFAULTS.brightness))
        else:
            notes.append("PAL 参数缺失，已保留当前值")

        ntsc = data.get("ntsc")
        if isinstance(ntsc, dict):
            self.ntsc_saturation_var.set(self._clamp_int(ntsc.get("saturation"), 0, 200, NTSC_DEFAULTS.saturation))
            self.ntsc_contrast_var.set(self._clamp_int(ntsc.get("contrast"), 0, 200, NTSC_DEFAULTS.contrast))
            self.ntsc_brightness_var.set(self._clamp_int(ntsc.get("brightness"), 0, 100, NTSC_DEFAULTS.brightness))
            self.ntsc_sharpness_var.set(self._clamp_int(ntsc.get("sharpness"), -100, 100, NTSC_DEFAULTS.sharpness))
            self.ntsc_bleed_var.set(self._clamp_int(ntsc.get("bleed"), 0, 200, NTSC_DEFAULTS.bleed))
            self.ntsc_fringing_var.set(self._clamp_int(ntsc.get("fringing"), 0, 200, NTSC_DEFAULTS.fringing))
            self.ntsc_artifacts_var.set(self._clamp_int(ntsc.get("artifacts"), 0, 200, NTSC_DEFAULTS.artifacts))
            self.ntsc_hue_var.set(self._clamp_int(ntsc.get("hue"), -180, 180, NTSC_DEFAULTS.hue))
        else:
            notes.append("NTSC 参数缺失，已保留当前值")

    def _apply_video_preset(self, data: dict[str, object], notes: list[str]) -> None:
        encoder_key = data.get("encoder_key")
        if isinstance(encoder_key, str) and encoder_key:
            label = next((spec.label for spec in self.encoder_specs if spec.key == encoder_key), None)
            if label is None:
                notes.append(f"视频编码器 {encoder_key} 当前不可用，已保留当前选择")
            else:
                self.video_encoder_var.set(label)
        self.rate_control_var.set(data.get("rate_control") if data.get("rate_control") in RATE_CONTROLS else self.rate_control_var.get())
        self.bitrate_var.set(self._clamp_float(data.get("bitrate_mbps"), 0.1, 1000.0, self.bitrate_var.get()))
        self.max_bitrate_var.set(self._clamp_float(data.get("max_bitrate_mbps"), 0.1, 1000.0, self.max_bitrate_var.get()))
        self.buffer_var.set(self._clamp_float(data.get("buffer_mbps"), 0.1, 4000.0, self.buffer_var.get()))
        self.quality_var.set(self._clamp_int(data.get("quality"), 0, 255, self.quality_var.get()))
        preset_key = data.get("preset")
        if preset_key in PRESETS:
            self.preset_display_var.set(PRESET_LABELS[str(preset_key)])

    def _apply_audio_preset(self, data: dict[str, object], notes: list[str]) -> None:
        audio_choice = data.get("audio_choice")
        if audio_choice in AUDIO_CHOICES:
            if self.available_audio_values and audio_choice not in self.available_audio_values:
                notes.append(f"音频编码 {audio_choice} 当前不可用，已保留当前选择")
            else:
                self.audio_display_var.set(AUDIO_LABELS[str(audio_choice)])
        self.audio_bitrate_var.set(self._clamp_int(data.get("audio_bitrate_kbps"), 32, 1024, self.audio_bitrate_var.get()))

    def _get_info(self) -> VideoInfo:
        source = self.input_var.get().strip()
        if not Path(source).is_file():
            raise RuntimeError("请先选择存在的源视频文件。")
        if self.video_info is None or self._probed_source != source:
            self.video_info = probe_video(self._ffmpeg(), source)
            self._probed_source = source
            self._cached_original = None
            self._cached_frame_index = None
        return self.video_info

    def _refresh_dimensions(self) -> None:
        try:
            if self.video_info is None:
                self.dimension_var.set("输出尺寸：请先选择并探测视频；NES 预设以 256×240 输入为基准。")
                return
            info = self.video_info
            dummy = np.zeros((info.height, info.width, 3), dtype=np.uint8)
            filtered, final = render_pipeline(
                dummy,
                filter_mode=self._filter_key(),
                pal_settings=self._pal_settings(),
                ntsc_settings=self._ntsc_settings(),
                layout=self._layout_key(),
                custom_width=self.custom_width_var.get(),
                custom_height=self.custom_height_var.get(),
            )
            self.dimension_var.set(
                f"输入 {info.width}×{info.height} → 滤镜阶段 {filtered.shape[1]}×{filtered.shape[0]} → 最终输出 {final.shape[1]}×{final.shape[0]}"
            )
        except Exception as exc:
            self.dimension_var.set(f"输出尺寸计算失败：{exc}")

    def _refresh_encoders(self, silent: bool = False) -> None:
        try:
            specs = available_video_encoders(self._ffmpeg())
            if not specs:
                raise RuntimeError("当前 FFmpeg 未报告可用的 H.264 / HEVC / AV1 编码器。")
            self.encoder_specs = specs
            self.encoder_label_to_key = {spec.label: spec.key for spec in specs}
            labels = list(self.encoder_label_to_key)
            self.encoder_box.configure(values=labels)
            if self.video_encoder_var.get() not in self.encoder_label_to_key:
                preferred = next((s.label for s in specs if s.key == "cpu_h264"), labels[0])
                self.video_encoder_var.set(preferred)

            self.available_audio_values = available_audio_choices(self._ffmpeg())
            audio_labels = [AUDIO_LABELS[value] for value in self.available_audio_values]
            self.audio_box.configure(values=audio_labels)
            if self._audio_key() not in self.available_audio_values:
                default = "AAC" if "AAC" in self.available_audio_values else self.available_audio_values[0]
                self.audio_display_var.set(AUDIO_LABELS[default])
            self._refresh_encoder_note()
            if not silent:
                self._log("可用视频编码器：" + "；".join(spec.label for spec in specs))
                self._log("可用音频编码器：" + "；".join(audio_labels))
                self.status_var.set("编码器扫描完成。")
        except Exception as exc:
            self.encoder_specs = []
            self.encoder_label_to_key = {}
            self.encoder_box.configure(values=[])
            self.encoder_note_var.set("编码器扫描失败：" + str(exc))
            if not silent:
                messagebox.showerror("编码器扫描失败", str(exc))

    def _refresh_encoder_note(self) -> None:
        try:
            key = self.encoder_label_to_key.get(self.video_encoder_var.get())
            if not key:
                return
            spec = encoder_by_key(key, self.encoder_specs)
            note = encoder_help_text(spec, self.rate_control_var.get())
            note += " 即使 FFmpeg 能列出硬件编码器，显卡或驱动也可能不支持实际编码；导出失败时将显示 FFmpeg 原始错误。"
            self.encoder_note_var.set(note)
        except Exception as exc:
            self.encoder_note_var.set(str(exc))

    # ------------------------------ File dialogs ------------------------------
    def _pick_input(self) -> None:
        path = filedialog.askopenfilename(
            title="选择源视频",
            filetypes=[("视频文件", "*.avi *.mp4 *.mkv *.mov *.m4v"), ("所有文件", "*.*")],
        )
        if not path:
            return
        self.input_var.set(path)
        self.video_info = None
        self._probed_source = ""
        self._cached_original = None
        self._cached_frame_index = None
        p = Path(path)
        self.output_var.set(str(p.with_name(p.stem + "_processed" + recommended_extension(self._audio_key()))))
        self._probe(auto_preview=True)

    def _pick_output(self) -> None:
        ext = recommended_extension(self._audio_key())
        path = filedialog.asksaveasfilename(
            title="选择输出视频位置",
            defaultextension=ext,
            filetypes=[("Matroska", "*.mkv"), ("MP4", "*.mp4 *.m4v"), ("QuickTime MOV", "*.mov")],
        )
        if path:
            self.output_var.set(path)

    def _pick_ffmpeg(self) -> None:
        path = filedialog.askopenfilename(
            title="选择 FFmpeg 可执行文件",
            filetypes=[("FFmpeg", "ffmpeg.exe ffmpeg"), ("所有文件", "*.*")],
        )
        if path:
            self.ffmpeg_var.set(path)
            self.video_info = None
            self._probed_source = ""
            self._refresh_encoders(silent=True)
            self._schedule_preview(force_decode=True)

    # ------------------------------ Video probe / live preview / export ------------------------------
    def _probe(self, auto_preview: bool = True) -> None:
        try:
            info = self._get_info()
            self._update_frame_range(info)
            frames = str(info.frames) if info.frames is not None else "未知"
            self._log(f"输入探测：{info.width}×{info.height}，{info.fps} fps，帧数={frames}，音频={'有' if info.has_audio else '无'}")
            self.status_var.set("输入视频探测成功；实时预览已启用。")
            self._refresh_dimensions()
            self._refresh_encoders(silent=True)
            if auto_preview:
                self._schedule_preview(force_decode=True, delay=0)
        except Exception as exc:
            self.preview_note_var.set("等待有效的视频文件与 FFmpeg 路径。")
            messagebox.showerror("输入探测失败", str(exc))

    def _update_frame_range(self, info: VideoInfo) -> None:
        if info.frames is not None and info.frames > 0:
            maximum = info.frames - 1
            self.frame_count_var.set(f"总帧数：{info.frames}（可选 0–{maximum}）")
        else:
            maximum = 10_000_000
            self.frame_count_var.set("总帧数：未知（可直接输入或拖动预览帧号）")
        self._suppress_frame_events = True
        try:
            current = max(0, min(int(self.frame_var.get()), maximum))
            self.frame_var.set(current)
            self.frame_scale.configure(to=maximum)
            self.frame_scale.set(current)
        finally:
            self._suppress_frame_events = False

    def _on_frame_scale(self, value: str) -> None:
        if self._suppress_frame_events:
            return
        try:
            frame = max(0, int(round(float(value))))
        except ValueError:
            return
        self._suppress_frame_events = True
        try:
            self.frame_var.set(frame)
        finally:
            self._suppress_frame_events = False
        self._schedule_preview(force_decode=True)

    def _on_frame_spin_commit(self, _event=None) -> None:
        if self._suppress_frame_events:
            return
        try:
            frame = max(0, int(self.frame_var.get()))
        except tk.TclError:
            return
        if self.video_info and self.video_info.frames:
            frame = min(frame, self.video_info.frames - 1)
        self._suppress_frame_events = True
        try:
            self.frame_var.set(frame)
            self.frame_scale.set(frame)
        finally:
            self._suppress_frame_events = False
        self._schedule_preview(force_decode=True, delay=0)

    def _schedule_preview(self, *, force_decode: bool, delay: Optional[int] = None) -> None:
        """Debounced automatic preview refresh.

        Parameter sliders can emit dozens of values per second. The debounce
        collapses them into one render after dragging stops, while frame changes
        request a fresh FFmpeg decode and visual-only changes reuse the cached
        original RGB frame whenever possible.
        """
        source = self.input_var.get().strip()
        if not source or not Path(source).is_file() or self.running:
            return
        self.preview_request_id += 1
        request_id = self.preview_request_id
        self._scheduled_force_decode = self._scheduled_force_decode or force_decode
        if self.preview_after_id is not None:
            try:
                self.after_cancel(self.preview_after_id)
            except tk.TclError:
                pass
        wait = self.LIVE_PREVIEW_DELAY_MS if delay is None else max(0, delay)
        self.preview_after_id = self.after(wait, lambda: self._begin_preview(request_id, self._scheduled_force_decode))

    def _begin_preview(self, request_id: int, force_decode: bool) -> None:
        self.preview_after_id = None
        self._scheduled_force_decode = False
        if request_id != self.preview_request_id:
            return
        if self.preview_running:
            self.preview_pending = True
            return
        try:
            info = self._get_info()
            ffmpeg_path = self._ffmpeg()
            self._update_frame_range(info)
            frame_index = int(self.frame_var.get())
            if info.frames is not None:
                frame_index = min(frame_index, info.frames - 1)
        except Exception as exc:
            self.preview_note_var.set(f"实时预览无法启动：{exc}")
            return

        use_decode = force_decode or self._cached_original is None or self._cached_frame_index != frame_index
        cached = None if use_decode else self._cached_original.copy()
        self.preview_running = True
        self.preview_note_var.set("正在更新实时预览…")
        args = dict(
            request_id=request_id,
            ffmpeg=ffmpeg_path,
            source=self.input_var.get().strip(),
            info=info,
            frame_index=frame_index,
            decode=use_decode,
            cached_original=cached,
            filter_mode=self._filter_key(),
            layout=self._layout_key(),
            custom_width=self.custom_width_var.get(),
            custom_height=self.custom_height_var.get(),
            pal_settings=self._pal_settings(),
            ntsc_settings=self._ntsc_settings(),
        )
        threading.Thread(target=self._preview_worker, kwargs=args, daemon=True).start()

    def _preview_worker(self, **kwargs) -> None:
        try:
            if kwargs["decode"]:
                original = read_frame(kwargs["ffmpeg"], kwargs["source"], kwargs["info"], kwargs["frame_index"])
            else:
                original = kwargs["cached_original"]
                if original is None:
                    raise RuntimeError("预览缓存不存在。")
            _, final = render_pipeline(
                original,
                filter_mode=kwargs["filter_mode"],
                pal_settings=kwargs["pal_settings"],
                ntsc_settings=kwargs["ntsc_settings"],
                layout=kwargs["layout"],
                custom_width=kwargs["custom_width"],
                custom_height=kwargs["custom_height"],
            )
            self.queue.put(("preview", (kwargs["request_id"], original, final, kwargs["frame_index"])))
        except Exception as exc:
            self.queue.put(("preview_error", (kwargs["request_id"], str(exc))))

    def _start(self) -> None:
        if self.running:
            return
        try:
            source = self.input_var.get().strip()
            output = self.output_var.get().strip()
            if not Path(source).is_file():
                raise RuntimeError("请先选择存在的源视频。")
            if not output:
                raise RuntimeError("请先选择输出文件名。")
            if os.path.abspath(source) == os.path.abspath(output):
                raise RuntimeError("输出文件不能与输入文件相同。")
            ffmpeg = self._ffmpeg()
            self._get_info()
            self._refresh_dimensions()
            settings = self._encoding_settings()
        except Exception as exc:
            messagebox.showerror("无法开始处理", str(exc))
            return

        self.running = True
        self.start_button.configure(state="disabled")
        self.progress.configure(value=0, maximum=100, mode="determinate")
        self.status_var.set("正在处理视频…")
        self._log("开始处理任务…")
        args = dict(
            ffmpeg=ffmpeg,
            source=source,
            output=output,
            filter_mode=self._filter_key(),
            layout=self._layout_key(),
            custom_width=self.custom_width_var.get(),
            custom_height=self.custom_height_var.get(),
            pal_settings=self._pal_settings(),
            ntsc_settings=self._ntsc_settings(),
            encoding_settings=settings,
            progress=lambda done, total: self.queue.put(("progress", (done, total))),
            log=lambda text: self.queue.put(("log", text)),
        )
        threading.Thread(target=self._worker, kwargs=args, daemon=True).start()

    def _worker(self, **kwargs) -> None:
        try:
            process_video(**kwargs)
            self.queue.put(("done", "处理完成。"))
        except Exception as exc:
            self.queue.put(("error", str(exc)))

    def _drain_queue(self) -> None:
        try:
            while True:
                kind, payload = self.queue.get_nowait()
                if kind == "log":
                    self._log(str(payload))
                elif kind == "progress":
                    done, total = payload  # type: ignore[misc]
                    if total:
                        self.progress.configure(mode="determinate", maximum=total, value=done)
                        self.status_var.set(f"正在处理第 {done}/{total} 帧…")
                    else:
                        self.progress.configure(mode="indeterminate")
                        self.progress.start(10)
                        self.status_var.set(f"正在处理第 {done} 帧…")
                elif kind == "preview":
                    request_id, original, final, frame_index = payload  # type: ignore[misc]
                    self.preview_running = False
                    if request_id == self.preview_request_id:
                        self._cached_original = original.copy()
                        self._cached_frame_index = frame_index
                        self.preview_original.set_frame(original, f"原始画面 · {original.shape[1]}×{original.shape[0]}")
                        self.preview_final.set_frame(final, f"最终输出 · {final.shape[1]}×{final.shape[0]}")
                        self.preview_note_var.set(
                            f"已实时更新第 {frame_index} 帧。显示区仅用 nearest 缩放适配窗口，不会影响实际导出像素。"
                        )
                    if self.preview_pending or request_id != self.preview_request_id:
                        self.preview_pending = False
                        self._schedule_preview(force_decode=False, delay=30)
                elif kind == "preview_error":
                    request_id, error_text = payload  # type: ignore[misc]
                    self.preview_running = False
                    if request_id == self.preview_request_id:
                        self.preview_note_var.set("实时预览失败：" + error_text)
                        self._log("预览错误：" + error_text)
                    if self.preview_pending or request_id != self.preview_request_id:
                        self.preview_pending = False
                        self._schedule_preview(force_decode=False, delay=30)
                elif kind == "done":
                    self.running = False
                    self.progress.stop()
                    self.start_button.configure(state="normal")
                    self.status_var.set(str(payload))
                    self._log(str(payload))
                    messagebox.showinfo("处理完成", str(payload))
                elif kind == "error":
                    self.running = False
                    self.progress.stop()
                    self.start_button.configure(state="normal")
                    self.status_var.set("处理失败。")
                    self._log("错误：" + str(payload))
                    messagebox.showerror("处理失败", str(payload))
        except queue.Empty:
            pass
        self.after(80, self._drain_queue)


def _configure_styles(root: tk.Tk) -> None:
    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except tk.TclError:
        pass

    bg = "#f4f6f8"
    panel = "#ffffff"
    border = "#d9dee7"
    text = "#1d2733"
    muted = "#657285"
    accent = "#1769aa"
    accent_active = "#0f5b94"

    root.configure(background=bg)
    style.configure(".", font=("Microsoft YaHei UI", 9), background=bg, foreground=text)
    style.configure("TFrame", background=bg)
    style.configure("Sidebar.TFrame", background=bg)
    style.configure("Main.TFrame", background=bg)
    style.configure("Header.TFrame", background=panel)
    style.configure("Panel.TFrame", background=panel)
    style.configure("Status.TFrame", background=panel)
    style.configure("Title.TLabel", background=panel, foreground=text, font=("Microsoft YaHei UI", 17, "bold"))
    style.configure("Subtitle.TLabel", background=panel, foreground=muted, font=("Microsoft YaHei UI", 9))
    style.configure("Hint.TLabel", foreground=muted, font=("Microsoft YaHei UI", 8))
    style.configure("Status.TLabel", background=panel, foreground=muted)
    style.configure("PreviewCaption.TLabel", background=panel, foreground=text, font=("Microsoft YaHei UI", 9, "bold"))
    style.configure("Card.TLabelframe", background=panel, bordercolor=border, relief="solid")
    style.configure("Card.TLabelframe.Label", background=panel, foreground=text, font=("Microsoft YaHei UI", 10, "bold"))
    style.configure("TEntry", fieldbackground="#ffffff")
    style.configure("TCombobox", fieldbackground="#ffffff", background="#ffffff")
    style.configure("TNotebook", background=bg, borderwidth=0)
    style.configure("TNotebook.Tab", padding=(14, 8), font=("Microsoft YaHei UI", 9))
    style.configure("Accent.TButton", background=accent, foreground="#ffffff", padding=(12, 7), font=("Microsoft YaHei UI", 9, "bold"))
    style.map("Accent.TButton", background=[("active", accent_active), ("disabled", "#9eb8cf")])
    style.configure("Secondary.TButton", padding=(10, 6))


def launch() -> None:
    root = tk.Tk()
    configure_tk_scaling(root)
    _configure_styles(root)
    App(root)
    root.mainloop()
