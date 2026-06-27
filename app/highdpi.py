from __future__ import annotations

import ctypes
import sys
import tkinter as tk


def enable_windows_per_monitor_dpi() -> str:
    """Enable the best DPI-awareness mode available before Tk creates a window."""
    if sys.platform != "win32":
        return "Non-Windows platform"

    user32 = ctypes.windll.user32
    try:
        # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = -4.
        if user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):
            return "Per-monitor DPI aware v2"
    except Exception:
        pass

    try:
        # PROCESS_PER_MONITOR_DPI_AWARE = 2.
        shcore = ctypes.windll.shcore
        if shcore.SetProcessDpiAwareness(2) == 0:
            return "Per-monitor DPI aware"
    except Exception:
        pass

    try:
        if user32.SetProcessDPIAware():
            return "System DPI aware"
    except Exception:
        pass
    return "DPI awareness unavailable"


def configure_tk_scaling(root: tk.Tk) -> float:
    """Synchronize Tk's logical scaling with the current monitor DPI."""
    try:
        dpi = float(root.winfo_fpixels("1i"))
        scaling = max(1.0, dpi / 72.0)
        root.tk.call("tk", "scaling", scaling)
        return scaling
    except tk.TclError:
        return 1.0
