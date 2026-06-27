"""Small non-GUI smoke test for filters and final publication canvases."""
from __future__ import annotations

import numpy as np

from app.filters import FILTERS, LAYOUTS, NtscSettings, PalSettings, render_pipeline


def main() -> None:
    frame = np.zeros((240, 256, 3), dtype=np.uint8)
    frame[:, :128] = (255, 32, 32)
    frame[:, 128:] = (32, 64, 255)

    for mode in FILTERS:
        filtered, final = render_pipeline(
            frame,
            filter_mode=mode,
            pal_settings=PalSettings(),
            ntsc_settings=NtscSettings(),
            layout=LAYOUTS[0],
        )
        print(f"{mode}: filtered={filtered.shape[1]}x{filtered.shape[0]}, final={final.shape[1]}x{final.shape[0]}")

    expected = {
        LAYOUTS[0]: (768, 720),
        LAYOUTS[1]: (1152, 1080),
        LAYOUTS[2]: (1234, 1080),
        LAYOUTS[3]: (1344, 1080),
        LAYOUTS[4]: (1440, 1080),
        LAYOUTS[5]: (1920, 1080),
    }
    for layout, (width, height) in expected.items():
        _, final = render_pipeline(
            frame,
            filter_mode=FILTERS[1],
            pal_settings=PalSettings(),
            ntsc_settings=NtscSettings(),
            layout=layout,
        )
        assert final.shape == (height, width, 3), (layout, final.shape)
        print(f"{layout}: {width}x{height} OK")


if __name__ == "__main__":
    main()
