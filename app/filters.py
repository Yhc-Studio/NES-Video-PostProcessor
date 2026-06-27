from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .digitalprime import quantize_to_digital_prime


@dataclass(frozen=True)
class PalSettings:
    saturation: int = 100
    notch: int = 100
    sharpness: int = 0
    contrast: int = 100
    brightness: int = 50


@dataclass(frozen=True)
class NtscSettings:
    """User controls for the Digital Prime NTSC 2x visual prototype.

    Values intentionally use familiar 0--200 / -100--100 ranges so the GUI can
    expose them as sliders. A value of 100 normally means the v0.4 baseline.
    """

    saturation: int = 100
    contrast: int = 100
    brightness: int = 50
    sharpness: int = 0
    bleed: int = 100
    fringing: int = 100
    artifacts: int = 100
    hue: int = 0


FILTERS = (
    "Clean / no source filter",
    "PAL 3x (FCEUX-inspired)",
    "NTSC 2x (Digital Prime prototype)",
)

# Keep output layouts deliberately small and explicit. The first two v0.4
# choices (native and filter-width+vertical-3x) were removed because the user
# wants final publication-oriented canvases only.
LAYOUTS = (
    "NES 3x canvas (768x720 from 256x240)",
    "NES 1080p canvas (1152x1080 from 256x240)",
    "8:7 canvas (1234x1080)",
    "7:6 canvas (1344x1080)",
    "4:3 canvas (1440x1080)",
    "16:9 canvas (1920x1080)",
    "Custom point-scaled canvas",
)


def _require_rgb(frame: np.ndarray) -> None:
    if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("Expected uint8 HxWx3 RGB frame")


def point_resize(frame: np.ndarray, out_width: int, out_height: int) -> np.ndarray:
    """Point / nearest sampling resize, including non-integer target sizes."""
    _require_rgb(frame)
    if out_width < 1 or out_height < 1:
        raise ValueError("Output dimensions must be positive.")
    in_height, in_width, _ = frame.shape
    if (in_width, in_height) == (out_width, out_height):
        return frame.copy()

    xs = np.floor((np.arange(out_width, dtype=np.float64) + 0.5) * in_width / out_width).astype(np.int64)
    ys = np.floor((np.arange(out_height, dtype=np.float64) + 0.5) * in_height / out_height).astype(np.int64)
    xs = np.clip(xs, 0, in_width - 1)
    ys = np.clip(ys, 0, in_height - 1)
    return frame[ys[:, None], xs[None, :]]


def nearest_scale(frame: np.ndarray, factor: int) -> np.ndarray:
    _require_rgb(frame)
    if factor < 1 or factor > 16:
        raise ValueError("nearest-neighbor factor must be in [1, 16]")
    return np.repeat(np.repeat(frame, factor, axis=0), factor, axis=1)


def pal3x(frame: np.ndarray, settings: PalSettings = PalSettings()) -> np.ndarray:
    """FCEUX PAL 3x-inspired source-domain filter.

    The original FCEUX implementation receives palette indices plus emphasis
    state; decoded AVI frames contain only RGB. This remains visually close,
    rather than bit-exact, while retaining PAL phase / notch / edge mixing.
    """
    _require_rgb(frame)
    src = frame.astype(np.float32)
    h, w, _ = src.shape

    r = src[..., 0]
    g = src[..., 1]
    b = src[..., 2]
    y_luma = 0.299 * r + 0.587 * g + 0.114 * b
    u_chroma = -0.14713 * r - 0.28886 * g + 0.436 * b
    v_chroma = 0.615 * r - 0.51499 * g - 0.10001 * b

    x = (np.arange(w, dtype=np.float32)[:, None] * 3.0 + np.arange(3, dtype=np.float32)[None, :])
    y = np.arange(h, dtype=np.float32)[:, None, None]
    alpha = (x[None, :, :] * (10.0 / 18.0) + y * (2.0 / 6.0)) * np.float32(np.pi)
    alpha = np.where((np.arange(h)[:, None, None] % 2) == 0, -alpha, alpha)

    signal = y_luma[..., None] + u_chroma[..., None] * np.sin(alpha) + v_chroma[..., None] * np.cos(alpha)
    sat = float(settings.saturation) / 100.0
    contrast = float(settings.contrast) / 100.0
    bright = float(settings.brightness - 50)

    moire = np.stack((
        signal * contrast + bright + 1.13983 * v_chroma[..., None] * sat,
        signal * contrast + bright - 0.39465 * u_chroma[..., None] * sat - 0.58060 * v_chroma[..., None] * sat,
        signal * contrast + bright + 2.03211 * u_chroma[..., None] * sat,
    ), axis=-1)
    moire = np.clip(moire, 0.0, 255.0)

    phase6 = (np.arange(6, dtype=np.float32) * (10.0 / 18.0)) * np.float32(np.pi)
    sig6 = y_luma[..., None] + u_chroma[..., None] * np.sin(phase6) + v_chroma[..., None] * np.cos(phase6)
    notch_variants = np.stack((
        sig6 * contrast + bright + 1.13983 * v_chroma[..., None] * sat,
        sig6 * contrast + bright - 0.39465 * u_chroma[..., None] * sat - 0.58060 * v_chroma[..., None] * sat,
        sig6 * contrast + bright + 2.03211 * u_chroma[..., None] * sat,
    ), axis=-1)
    notch_strength = np.clip(float(settings.notch) / 100.0, 0.0, 1.0)
    notch_avg = np.clip(np.mean(notch_variants, axis=2), 0.0, 255.0)
    notch_avg = notch_avg * notch_strength + src * (1.0 - notch_strength)

    prev = np.concatenate((src[:, :1], src[:, :-1]), axis=1)
    nxt = np.concatenate((src[:, 1:], src[:, -1:]), axis=1)
    diff_prev = np.any(src != prev, axis=2)
    diff_next = np.any(src != nxt, axis=2)

    weights = np.zeros((h, w, 3), dtype=np.float32)
    weights[..., 0] = np.where(diff_prev, 0.90, np.where(diff_next, 0.30, 0.0))
    weights[..., 1] = np.where(diff_prev | diff_next, 0.60, 0.0)
    weights[..., 2] = np.where(diff_next, 0.90, np.where(diff_prev, 0.30, 0.0))

    out = notch_avg[..., None, :] * (1.0 - weights[..., :, None]) + moire * weights[..., :, None]
    out = out.reshape(h, w * 3, 3)

    sharp = np.clip(50.0 + float(settings.sharpness), 0.0, 100.0) / 100.0
    if sharp < 0.999:
        left = np.concatenate((out[:, :1], out[:, :-1]), axis=1)
        changed = np.any(np.abs(out - left) > 0.5, axis=2, keepdims=True)
        blended = out * sharp + left * (1.0 - sharp)
        out = np.where(changed, blended, out)

    return np.clip(out + 0.5, 0.0, 255.0).astype(np.uint8)


def _resample_1d(values: np.ndarray, out_width: int, sample_offset: float = 0.0) -> np.ndarray:
    h, width = values.shape
    positions = (np.arange(out_width, dtype=np.float32) + sample_offset) * (width - 1) / max(out_width - 1, 1)
    lo = np.floor(positions).astype(np.int32)
    hi = np.minimum(lo + 1, width - 1)
    frac = (positions - lo).astype(np.float32)
    return values[:, lo] * (1.0 - frac)[None, :] + values[:, hi] * frac[None, :]


def _horizontal_blur(values: np.ndarray) -> np.ndarray:
    """Small boundary-safe horizontal blur for luma/chroma controls."""
    if values.shape[1] <= 1:
        return values.copy()
    out = (np.roll(values, 1, axis=1) + 2.0 * values + np.roll(values, -1, axis=1)) * 0.25
    out[:, 0] = (values[:, 0] * 3.0 + values[:, 1]) * 0.25
    out[:, -1] = (values[:, -1] * 3.0 + values[:, -2]) * 0.25
    return out


def ntsc2x_prototype(frame: np.ndarray, settings: NtscSettings = NtscSettings()) -> np.ndarray:
    """Digital Prime NTSC 2x visual prototype with a 602-pixel native width.

    This is an RGB-domain approximation, not a direct wrapper over FCEUX
    ``nes_ntsc``. The controls map to visible analogue-style behaviours:
    colour bleed, colour fringing, phase artifacts, hue, luma sharpness,
    contrast, brightness, and saturation.
    """
    _require_rgb(frame)
    base = quantize_to_digital_prime(frame).astype(np.float32)
    h, w, _ = base.shape
    out_w = int(round(w * 602.0 / 256.0))

    r = base[..., 0]
    g = base[..., 1]
    b = base[..., 2]
    y_luma = 0.299 * r + 0.587 * g + 0.114 * b
    u = -0.14713 * r - 0.28886 * g + 0.436 * b
    v = 0.615 * r - 0.51499 * g - 0.10001 * b

    # Hue rotates the chroma vector before modulation/demodulation.
    hue = np.deg2rad(float(settings.hue))
    c = np.float32(np.cos(hue))
    s = np.float32(np.sin(hue))
    u, v = u * c - v * s, u * s + v * c

    sat = np.clip(float(settings.saturation) / 100.0, 0.0, 2.0)
    u *= sat
    v *= sat

    luma_blur = _horizontal_blur(y_luma)
    sharpness = np.clip(float(settings.sharpness) / 100.0, -1.0, 1.0)
    y_luma = y_luma + sharpness * (y_luma - luma_blur)
    y_luma = y_luma * (float(settings.contrast) / 100.0) + float(settings.brightness - 50)

    # Bleed controls how much chroma is spread horizontally.
    u_blur = _horizontal_blur(u)
    v_blur = _horizontal_blur(v)
    bleed = np.clip(float(settings.bleed) / 100.0, 0.0, 2.0)
    if bleed <= 1.0:
        u_filtered = u * (1.0 - bleed) + u_blur * bleed
        v_filtered = v * (1.0 - bleed) + v_blur * bleed
    else:
        # Above 100, apply one extra blur blend rather than clipping the effect.
        u_blur2 = _horizontal_blur(u_blur)
        v_blur2 = _horizontal_blur(v_blur)
        extra = bleed - 1.0
        u_filtered = u_blur * (1.0 - extra) + u_blur2 * extra
        v_filtered = v_blur * (1.0 - extra) + v_blur2 * extra

    fringing = np.clip(float(settings.fringing) / 100.0, 0.0, 2.0)
    y_out = _resample_1d(y_luma, out_w)
    u_out = _resample_1d(u_filtered, out_w, sample_offset=0.30 * fringing)
    v_out = _resample_1d(v_filtered, out_w, sample_offset=0.65 * fringing)

    artifacts = np.clip(float(settings.artifacts) / 100.0, 0.0, 2.0)
    phase = np.cos((np.arange(out_w, dtype=np.float32)[None, :] % 4.0) * (np.pi / 2.0))
    u_out = u_out + phase * (1.2 * artifacts)
    v_out = v_out - phase * (0.8 * artifacts)

    out = np.stack((
        y_out + 1.13983 * v_out,
        y_out - 0.39465 * u_out - 0.58060 * v_out,
        y_out + 2.03211 * u_out,
    ), axis=-1)
    return np.clip(out + 0.5, 0.0, 255.0).astype(np.uint8)


def apply_filter(
    frame: np.ndarray,
    mode: str,
    pal_settings: PalSettings,
    ntsc_settings: NtscSettings,
) -> np.ndarray:
    if mode == FILTERS[0]:
        return frame.copy()
    if mode == FILTERS[1]:
        return pal3x(frame, pal_settings)
    if mode == FILTERS[2]:
        return ntsc2x_prototype(frame, ntsc_settings)
    raise ValueError(f"Unsupported filter mode: {mode}")


def resolve_layout(
    *,
    source_width: int,
    source_height: int,
    filtered_width: int,
    filtered_height: int,
    layout: str,
    custom_width: int = 0,
    custom_height: int = 0,
) -> tuple[int, int]:
    """Resolve the final publication canvas after the source filter has run."""
    del filtered_width, filtered_height  # Layouts intentionally target final canvases.
    if layout == LAYOUTS[0]:
        return source_width * 3, source_height * 3
    if layout == LAYOUTS[1]:
        # 256x240 -> 1152x1080 (4.5x point / nearest mapping).
        return int(round(source_width * 4.5)), int(round(source_height * 4.5))
    if layout == LAYOUTS[2]:
        return 1234, 1080
    if layout == LAYOUTS[3]:
        return 1344, 1080
    if layout == LAYOUTS[4]:
        return 1440, 1080
    if layout == LAYOUTS[5]:
        return 1920, 1080
    if layout == LAYOUTS[6]:
        if custom_width < 1 or custom_height < 1:
            raise ValueError("Custom output width and height must both be positive.")
        return custom_width, custom_height
    raise ValueError(f"Unsupported output layout: {layout}")


def render_pipeline(
    frame: np.ndarray,
    *,
    filter_mode: str,
    pal_settings: PalSettings,
    ntsc_settings: NtscSettings,
    layout: str,
    custom_width: int = 0,
    custom_height: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(filtered_frame, final_frame)`` for preview/export."""
    _require_rgb(frame)
    filtered = apply_filter(frame, filter_mode, pal_settings, ntsc_settings)
    out_w, out_h = resolve_layout(
        source_width=frame.shape[1],
        source_height=frame.shape[0],
        filtered_width=filtered.shape[1],
        filtered_height=filtered.shape[0],
        layout=layout,
        custom_width=custom_width,
        custom_height=custom_height,
    )
    final = point_resize(filtered, out_w, out_h)
    return filtered, final
