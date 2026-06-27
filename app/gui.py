from __future__ import annotations

import os
from pathlib import Path
import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Optional

import numpy as np
from PIL import Image, ImageTk

from .encoding import (
    AUDIO_CHOICES,
    PRESETS,
    RATE_CONTROLS,
    EncodingSettings,
    available_video_encoders,
    available_audio_choices,
    encoder_help_text,
    encoder_by_key,
    recommended_extension,
)
from .ffmpeg_io import VideoInfo, find_ffmpeg, probe_video, process_video, read_frame
from .highdpi import configure_tk_scaling
from .filters import FILTERS, LAYOUTS, PalSettings, render_pipeline


class ImagePreview(ttk.Frame):
    def __init__(self, master: tk.Misc, title: str) -> None:
        super().__init__(master)
        self._image: Optional[Image.Image] = None
        self._photo: Optional[ImageTk.PhotoImage] = None
        self._caption = tk.StringVar(value=title)
        self.canvas = tk.Canvas(self, highlightthickness=0, background="#202020")
        self.canvas.pack(fill="both", expand=True)
        ttk.Label(self, textvariable=self._caption, anchor="center").pack(fill="x", pady=(4, 0))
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
    def __init__(self, master: tk.Tk) -> None:
        super().__init__(master, padding=12)
        self.master = master
        self.queue: queue.Queue[tuple[str, object]] = queue.Queue()
        self.running = False
        self.preview_running = False
        self.video_info: Optional[VideoInfo] = None
        self.encoder_specs = []
        self.encoder_label_to_key: dict[str, str] = {}
        self.available_audio_values: list[str] = []

        self.input_var = tk.StringVar()
        self.output_var = tk.StringVar()
        self.ffmpeg_var = tk.StringVar(value=find_ffmpeg() or "")
        self.filter_var = tk.StringVar(value=FILTERS[1])
        self.layout_var = tk.StringVar(value=LAYOUTS[1])
        self.custom_width_var = tk.IntVar(value=1152)
        self.custom_height_var = tk.IntVar(value=1080)
        self.frame_var = tk.IntVar(value=0)
        self.saturation_var = tk.IntVar(value=100)
        self.notch_var = tk.IntVar(value=100)
        self.sharpness_var = tk.IntVar(value=0)
        self.contrast_var = tk.IntVar(value=100)
        self.brightness_var = tk.IntVar(value=50)

        self.video_encoder_var = tk.StringVar()
        self.rate_control_var = tk.StringVar(value="CRF")
        self.bitrate_var = tk.DoubleVar(value=20.0)
        self.max_bitrate_var = tk.DoubleVar(value=35.0)
        self.buffer_var = tk.DoubleVar(value=40.0)
        self.quality_var = tk.IntVar(value=18)
        self.preset_var = tk.StringVar(value="Quality")
        self.audio_choice_var = tk.StringVar(value="AAC")
        self.audio_bitrate_var = tk.IntVar(value=320)

        self.status_var = tk.StringVar(value="Ready. Choose a source AVI/MP4/MKV file.")
        self.dimension_var = tk.StringVar(value="Expected output: choose/probe a video first.")
        self.preview_note_var = tk.StringVar(value="Load a preview frame to compare original and final output.")
        self.encoder_note_var = tk.StringVar(value="Choose FFmpeg and refresh the encoder list.")

        self._build()
        self.pack(fill="both", expand=True)
        self._refresh_encoders(silent=True)
        self.after(100, self._drain_queue)

    def _build(self) -> None:
        self.master.title("NES Video Post Processor v0.3")
        self.master.minsize(980, 710)
        self.master.geometry("1240x880")
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        config = ttk.Frame(self)
        config.grid(row=0, column=0, sticky="ew")
        config.columnconfigure(1, weight=1)
        self._file_row(config, 0, "Input video", self.input_var, self._pick_input, "Open")
        self._file_row(config, 1, "Output video", self.output_var, self._pick_output, "Save as")
        self._file_row(config, 2, "FFmpeg", self.ffmpeg_var, self._pick_ffmpeg, "Browse")

        controls = ttk.LabelFrame(config, text="Processing chain", padding=8)
        controls.grid(row=3, column=0, columnspan=3, sticky="ew", pady=(8, 0))
        controls.columnconfigure(1, weight=1)
        controls.columnconfigure(3, weight=1)
        ttk.Label(controls, text="Source-domain filter").grid(row=0, column=0, sticky="w", padx=(0, 7))
        filter_box = ttk.Combobox(controls, textvariable=self.filter_var, values=FILTERS, state="readonly")
        filter_box.grid(row=0, column=1, sticky="ew", padx=(0, 12))
        filter_box.bind("<<ComboboxSelected>>", lambda _e: self._refresh_dimensions())
        ttk.Label(controls, text="Output layout").grid(row=0, column=2, sticky="w", padx=(0, 7))
        layout_box = ttk.Combobox(controls, textvariable=self.layout_var, values=LAYOUTS, state="readonly")
        layout_box.grid(row=0, column=3, sticky="ew")
        layout_box.bind("<<ComboboxSelected>>", lambda _e: self._refresh_dimensions())

        ttk.Label(controls, text="Custom width").grid(row=1, column=0, sticky="w", pady=(8, 0))
        ttk.Spinbox(controls, from_=1, to=7680, textvariable=self.custom_width_var, width=10, command=self._refresh_dimensions).grid(row=1, column=1, sticky="w", pady=(8, 0))
        ttk.Label(controls, text="Custom height").grid(row=1, column=2, sticky="w", pady=(8, 0))
        ttk.Spinbox(controls, from_=1, to=4320, textvariable=self.custom_height_var, width=10, command=self._refresh_dimensions).grid(row=1, column=3, sticky="w", pady=(8, 0))
        ttk.Label(controls, textvariable=self.dimension_var, justify="left").grid(row=2, column=0, columnspan=4, sticky="w", pady=(8, 0))

        pal_settings = ttk.LabelFrame(config, text="PAL settings", padding=8)
        pal_settings.grid(row=4, column=0, columnspan=3, sticky="ew", pady=(8, 0))
        for col in range(5):
            pal_settings.columnconfigure(col, weight=1)
        self._spin(pal_settings, 0, "Saturation", self.saturation_var, 0, 200)
        self._spin(pal_settings, 1, "Notch", self.notch_var, 0, 100)
        self._spin(pal_settings, 2, "Sharpness", self.sharpness_var, -50, 50)
        self._spin(pal_settings, 3, "Contrast", self.contrast_var, 0, 200)
        self._spin(pal_settings, 4, "Brightness", self.brightness_var, 0, 100)

        encode = ttk.LabelFrame(config, text="Video and audio encoding", padding=8)
        encode.grid(row=5, column=0, columnspan=3, sticky="ew", pady=(8, 0))
        encode.columnconfigure(1, weight=1)
        encode.columnconfigure(3, weight=1)
        ttk.Label(encode, text="Video encoder").grid(row=0, column=0, sticky="w", padx=(0, 7))
        self.encoder_box = ttk.Combobox(encode, textvariable=self.video_encoder_var, state="readonly")
        self.encoder_box.grid(row=0, column=1, columnspan=2, sticky="ew", padx=(0, 7))
        self.encoder_box.bind("<<ComboboxSelected>>", lambda _e: self._refresh_encoder_note())
        ttk.Button(encode, text="Refresh encoders", command=self._refresh_encoders).grid(row=0, column=3, sticky="ew")

        ttk.Label(encode, text="Rate control").grid(row=1, column=0, sticky="w", pady=(8, 0))
        rc_box = ttk.Combobox(encode, textvariable=self.rate_control_var, values=RATE_CONTROLS, state="readonly", width=10)
        rc_box.grid(row=1, column=1, sticky="w", pady=(8, 0))
        rc_box.bind("<<ComboboxSelected>>", lambda _e: self._refresh_encoder_note())
        ttk.Label(encode, text="Preset").grid(row=1, column=2, sticky="e", pady=(8, 0), padx=(8, 7))
        ttk.Combobox(encode, textvariable=self.preset_var, values=PRESETS, state="readonly", width=12).grid(row=1, column=3, sticky="ew", pady=(8, 0))

        rate_grid = ttk.Frame(encode)
        rate_grid.grid(row=2, column=0, columnspan=4, sticky="ew", pady=(8, 0))
        for col in range(4):
            rate_grid.columnconfigure(col, weight=1)
        self._spin(rate_grid, 0, "Target Mbps (CBR/VBR)", self.bitrate_var, 0.1, 1000.0, increment=0.5)
        self._spin(rate_grid, 1, "Max Mbps (VBR)", self.max_bitrate_var, 0.1, 1000.0, increment=0.5)
        self._spin(rate_grid, 2, "Buffer Mbits", self.buffer_var, 0.1, 4000.0, increment=0.5)
        self._spin(rate_grid, 3, "Quality / CRF / QP", self.quality_var, 0, 255)

        ttk.Label(encode, text="Audio encoder").grid(row=3, column=0, sticky="w", pady=(8, 0))
        self.audio_box = ttk.Combobox(encode, textvariable=self.audio_choice_var, values=AUDIO_CHOICES, state="readonly")
        self.audio_box.grid(row=3, column=1, sticky="ew", pady=(8, 0))
        self.audio_box.bind("<<ComboboxSelected>>", lambda _e: self._on_audio_choice_changed())
        ttk.Label(encode, text="AAC bitrate (kbps)").grid(row=3, column=2, sticky="e", pady=(8, 0), padx=(8, 7))
        ttk.Spinbox(encode, from_=32, to=1024, textvariable=self.audio_bitrate_var, width=10).grid(row=3, column=3, sticky="ew", pady=(8, 0))
        ttk.Label(encode, textvariable=self.encoder_note_var, wraplength=1100, justify="left").grid(row=4, column=0, columnspan=4, sticky="w", pady=(8, 0))

        action_row = ttk.Frame(config)
        action_row.grid(row=6, column=0, columnspan=3, sticky="ew", pady=(8, 0))
        self.start_button = ttk.Button(action_row, text="Process video", command=self._start)
        self.start_button.pack(side="left")
        ttk.Button(action_row, text="Probe input", command=self._probe).pack(side="left", padx=(8, 0))
        self.preview_button = ttk.Button(action_row, text="Load preview frame", command=self._start_preview)
        self.preview_button.pack(side="left", padx=(8, 0))
        ttk.Label(action_row, text="Frame").pack(side="left", padx=(18, 4))
        ttk.Spinbox(action_row, from_=0, to=10_000_000, textvariable=self.frame_var, width=10).pack(side="left")

        preview_group = ttk.LabelFrame(self, text="Single-frame preview", padding=6)
        preview_group.grid(row=1, column=0, sticky="nsew", pady=(10, 0))
        preview_group.columnconfigure(0, weight=1)
        preview_group.rowconfigure(0, weight=1)
        paned = ttk.Panedwindow(preview_group, orient="horizontal")
        paned.grid(row=0, column=0, sticky="nsew")
        self.preview_original = ImagePreview(paned, "Original")
        self.preview_final = ImagePreview(paned, "Final output")
        paned.add(self.preview_original, weight=1)
        paned.add(self.preview_final, weight=1)
        ttk.Label(preview_group, textvariable=self.preview_note_var, wraplength=1100, justify="left").grid(row=1, column=0, sticky="ew", pady=(5, 0))

        footer = ttk.Frame(self)
        footer.grid(row=2, column=0, sticky="ew", pady=(8, 0))
        footer.columnconfigure(0, weight=1)
        self.progress = ttk.Progressbar(footer, orient="horizontal", mode="determinate")
        self.progress.grid(row=0, column=0, sticky="ew")
        ttk.Label(footer, textvariable=self.status_var).grid(row=1, column=0, sticky="w", pady=(4, 0))

        log_box = ttk.LabelFrame(self, text="Log", padding=5)
        log_box.grid(row=3, column=0, sticky="nsew", pady=(8, 0))
        self.rowconfigure(3, weight=1)
        log_box.rowconfigure(0, weight=1)
        log_box.columnconfigure(0, weight=1)
        self.log_text = tk.Text(log_box, height=8, wrap="word", state="disabled")
        self.log_text.grid(row=0, column=0, sticky="nsew")

        self._refresh_dimensions()

    @staticmethod
    def _file_row(parent: ttk.Frame, row: int, label: str, variable: tk.StringVar, command, button: str) -> None:
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=3)
        ttk.Entry(parent, textvariable=variable).grid(row=row, column=1, sticky="ew", pady=3)
        ttk.Button(parent, text=button, command=command).grid(row=row, column=2, sticky="ew", padx=(7, 0), pady=3)

    @staticmethod
    def _spin(parent: ttk.Frame, col: int, label: str, variable: tk.Variable, low: float, high: float, increment: float = 1.0) -> None:
        box = ttk.Frame(parent)
        box.grid(row=0, column=col, sticky="ew", padx=3)
        ttk.Label(box, text=label).pack(anchor="w")
        ttk.Spinbox(box, from_=low, to=high, increment=increment, textvariable=variable, width=11).pack(anchor="w", pady=(2, 0))

    def _log(self, text: str) -> None:
        self.log_text.configure(state="normal")
        self.log_text.insert("end", text.rstrip() + "\n")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _ffmpeg(self) -> str:
        result = find_ffmpeg(self.ffmpeg_var.get().strip() or None)
        if not result:
            raise RuntimeError("FFmpeg was not found. Select ffmpeg.exe or add it to PATH.")
        return result

    def _settings(self) -> PalSettings:
        return PalSettings(
            saturation=self.saturation_var.get(),
            notch=self.notch_var.get(),
            sharpness=self.sharpness_var.get(),
            contrast=self.contrast_var.get(),
            brightness=self.brightness_var.get(),
        )

    def _encoding_settings(self) -> EncodingSettings:
        label = self.video_encoder_var.get()
        key = self.encoder_label_to_key.get(label)
        if not key:
            raise RuntimeError("Refresh the encoder list and choose a video encoder.")
        return EncodingSettings(
            encoder_key=key,
            rate_control=self.rate_control_var.get(),
            bitrate_mbps=float(self.bitrate_var.get()),
            max_bitrate_mbps=float(self.max_bitrate_var.get()),
            buffer_mbps=float(self.buffer_var.get()),
            quality=int(self.quality_var.get()),
            preset=self.preset_var.get(),
            audio_choice=self.audio_choice_var.get(),
            audio_bitrate_kbps=int(self.audio_bitrate_var.get()),
        )

    def _get_info(self) -> VideoInfo:
        source = self.input_var.get().strip()
        if not Path(source).is_file():
            raise RuntimeError("Choose an existing input video first.")
        if self.video_info is None:
            self.video_info = probe_video(self._ffmpeg(), source)
        return self.video_info

    def _refresh_dimensions(self) -> None:
        try:
            if self.video_info is None:
                self.dimension_var.set("Expected output: probe a video to show exact dimensions. NES presets assume 256x240 input.")
                return
            info = self.video_info
            dummy = np.zeros((info.height, info.width, 3), dtype=np.uint8)
            filtered, final = render_pipeline(
                dummy,
                filter_mode=self.filter_var.get(),
                pal_settings=self._settings(),
                layout=self.layout_var.get(),
                custom_width=self.custom_width_var.get(),
                custom_height=self.custom_height_var.get(),
            )
            self.dimension_var.set(
                f"Input {info.width}x{info.height} → filter native {filtered.shape[1]}x{filtered.shape[0]} → final {final.shape[1]}x{final.shape[0]}"
            )
        except Exception as exc:
            self.dimension_var.set(f"Output size error: {exc}")

    def _refresh_encoders(self, silent: bool = False) -> None:
        try:
            specs = available_video_encoders(self._ffmpeg())
            if not specs:
                raise RuntimeError("This FFmpeg build reports no supported H.264 / HEVC / AV1 encoders.")
            self.encoder_specs = specs
            self.encoder_label_to_key = {spec.label: spec.key for spec in specs}
            labels = list(self.encoder_label_to_key)
            self.encoder_box.configure(values=labels)
            current = self.video_encoder_var.get()
            if current not in self.encoder_label_to_key:
                preferred = next((s.label for s in specs if s.key == "cpu_h264"), labels[0])
                self.video_encoder_var.set(preferred)

            self.available_audio_values = available_audio_choices(self._ffmpeg())
            self.audio_box.configure(values=self.available_audio_values)
            if self.audio_choice_var.get() not in self.available_audio_values:
                self.audio_choice_var.set("AAC" if "AAC" in self.available_audio_values else self.available_audio_values[0])
            self._refresh_encoder_note()
            if not silent:
                self._log("Available video encoders: " + "; ".join(spec.label for spec in specs))
                self._log("Available audio encoders: " + "; ".join(self.available_audio_values))
        except Exception as exc:
            self.encoder_specs = []
            self.encoder_label_to_key = {}
            self.encoder_box.configure(values=[])
            self.encoder_note_var.set("Encoder scan failed: " + str(exc))
            if not silent:
                messagebox.showerror("Encoder scan failed", str(exc))

    def _refresh_encoder_note(self) -> None:
        try:
            key = self.encoder_label_to_key.get(self.video_encoder_var.get())
            if not key:
                return
            spec = encoder_by_key(key, self.encoder_specs)
            note = encoder_help_text(spec, self.rate_control_var.get())
            note += " FFmpeg can list a hardware encoder even when the installed GPU/driver cannot execute it; export will report that case clearly."
            self.encoder_note_var.set(note)
        except Exception as exc:
            self.encoder_note_var.set(str(exc))

    def _pick_input(self) -> None:
        path = filedialog.askopenfilename(
            title="Select source video",
            filetypes=[("Video", "*.avi *.mp4 *.mkv *.mov *.m4v"), ("All files", "*.*")],
        )
        if not path:
            return
        self.input_var.set(path)
        self.video_info = None
        p = Path(path)
        suffix = recommended_extension(self.audio_choice_var.get())
        self.output_var.set(str(p.with_name(p.stem + "_processed" + suffix)))
        self._refresh_dimensions()

    def _pick_output(self) -> None:
        ext = recommended_extension(self.audio_choice_var.get())
        path = filedialog.asksaveasfilename(
            title="Save processed video",
            defaultextension=ext,
            filetypes=[("Matroska", "*.mkv"), ("MP4", "*.mp4 *.m4v"), ("QuickTime MOV", "*.mov")],
        )
        if path:
            self.output_var.set(path)

    def _pick_ffmpeg(self) -> None:
        path = filedialog.askopenfilename(
            title="Select ffmpeg executable",
            filetypes=[("FFmpeg", "ffmpeg.exe ffmpeg"), ("All files", "*.*")],
        )
        if path:
            self.ffmpeg_var.set(path)
            self.video_info = None
            self._refresh_encoders(silent=True)

    def _on_audio_choice_changed(self) -> None:
        # Do not overwrite a manually chosen filename, only update the extension if it is blank.
        if not self.output_var.get().strip() and self.input_var.get().strip():
            p = Path(self.input_var.get())
            self.output_var.set(str(p.with_name(p.stem + "_processed" + recommended_extension(self.audio_choice_var.get()))))

    def _probe(self) -> None:
        try:
            info = self._get_info()
            frames = str(info.frames) if info.frames is not None else "unknown"
            self._log(f"Probe: {info.width}x{info.height}, {info.fps}, frames={frames}, audio={info.has_audio}")
            self.status_var.set("Input probe succeeded.")
            self._refresh_dimensions()
            self._refresh_encoders(silent=True)
        except Exception as exc:
            messagebox.showerror("Probe failed", str(exc))

    def _start_preview(self) -> None:
        if self.preview_running:
            return
        try:
            info = self._get_info()
            frame_index = self.frame_var.get()
            if info.frames is not None and frame_index >= info.frames:
                raise RuntimeError(f"Preview frame must be below {info.frames}.")
        except Exception as exc:
            messagebox.showerror("Preview unavailable", str(exc))
            return
        self.preview_running = True
        self.preview_button.configure(state="disabled")
        self.preview_note_var.set("Decoding and filtering preview frame...")
        args = dict(
            ffmpeg=self._ffmpeg(),
            source=self.input_var.get().strip(),
            info=info,
            frame_index=self.frame_var.get(),
            filter_mode=self.filter_var.get(),
            layout=self.layout_var.get(),
            custom_width=self.custom_width_var.get(),
            custom_height=self.custom_height_var.get(),
            pal_settings=self._settings(),
        )
        threading.Thread(target=self._preview_worker, kwargs=args, daemon=True).start()

    def _preview_worker(self, **kwargs) -> None:
        try:
            original = read_frame(kwargs["ffmpeg"], kwargs["source"], kwargs["info"], kwargs["frame_index"])
            _, final = render_pipeline(
                original,
                filter_mode=kwargs["filter_mode"],
                pal_settings=kwargs["pal_settings"],
                layout=kwargs["layout"],
                custom_width=kwargs["custom_width"],
                custom_height=kwargs["custom_height"],
            )
            self.queue.put(("preview", (original, final, kwargs["frame_index"])))
        except Exception as exc:
            self.queue.put(("preview_error", str(exc)))

    def _start(self) -> None:
        if self.running:
            return
        try:
            source = self.input_var.get().strip()
            output = self.output_var.get().strip()
            if not Path(source).is_file():
                raise RuntimeError("Choose an existing input video.")
            if not output:
                raise RuntimeError("Choose an output filename.")
            if os.path.abspath(source) == os.path.abspath(output):
                raise RuntimeError("Output file must be different from input file.")
            ffmpeg = self._ffmpeg()
            self._get_info()
            self._refresh_dimensions()
            settings = self._encoding_settings()
        except Exception as exc:
            messagebox.showerror("Cannot start", str(exc))
            return

        self.running = True
        self.start_button.configure(state="disabled")
        self.progress.configure(value=0, maximum=100, mode="determinate")
        self.status_var.set("Processing video...")
        self._log("Starting processing job...")
        args = dict(
            ffmpeg=ffmpeg,
            source=source,
            output=output,
            filter_mode=self.filter_var.get(),
            layout=self.layout_var.get(),
            custom_width=self.custom_width_var.get(),
            custom_height=self.custom_height_var.get(),
            pal_settings=self._settings(),
            encoding_settings=settings,
            progress=lambda done, total: self.queue.put(("progress", (done, total))),
            log=lambda text: self.queue.put(("log", text)),
        )
        threading.Thread(target=self._worker, kwargs=args, daemon=True).start()

    def _worker(self, **kwargs) -> None:
        try:
            process_video(**kwargs)
            self.queue.put(("done", "Processing completed."))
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
                        self.status_var.set(f"Processing frame {done}/{total}...")
                    else:
                        self.progress.configure(mode="indeterminate")
                        self.progress.start(10)
                        self.status_var.set(f"Processing frame {done}...")
                elif kind == "preview":
                    original, final, frame_index = payload  # type: ignore[misc]
                    self.preview_original.set_frame(original, f"Original — {original.shape[1]}x{original.shape[0]}")
                    self.preview_final.set_frame(final, f"Final output — {final.shape[1]}x{final.shape[0]}")
                    self.preview_note_var.set(f"Preview frame {frame_index}. Canvas display uses nearest scaling only; it does not alter export pixels.")
                    self.preview_running = False
                    self.preview_button.configure(state="normal")
                elif kind == "preview_error":
                    self.preview_running = False
                    self.preview_button.configure(state="normal")
                    self.preview_note_var.set("Preview failed.")
                    messagebox.showerror("Preview failed", str(payload))
                elif kind == "done":
                    self.running = False
                    self.progress.stop()
                    self.start_button.configure(state="normal")
                    self.status_var.set(str(payload))
                    self._log(str(payload))
                    messagebox.showinfo("Completed", str(payload))
                elif kind == "error":
                    self.running = False
                    self.progress.stop()
                    self.start_button.configure(state="normal")
                    self.status_var.set("Processing failed.")
                    self._log("ERROR: " + str(payload))
                    messagebox.showerror("Processing failed", str(payload))
        except queue.Empty:
            pass
        self.after(100, self._drain_queue)


def launch() -> None:
    root = tk.Tk()
    configure_tk_scaling(root)
    try:
        ttk.Style().theme_use("vista")
    except tk.TclError:
        pass
    App(root)
    root.mainloop()
