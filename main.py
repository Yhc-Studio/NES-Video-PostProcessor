from app.highdpi import enable_windows_per_monitor_dpi

# Must run before tkinter creates the root window.
enable_windows_per_monitor_dpi()

from app.gui import launch

if __name__ == "__main__":
    launch()
