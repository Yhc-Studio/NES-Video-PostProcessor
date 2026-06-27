"""Small non-GUI smoke test for the filter and output-layout pipeline."""
from __future__ import annotations

import numpy as np

from app.filters import FILTERS, LAYOUTS, PalSettings, render_pipeline


def main() -> None:
    frame = np.zeros((240, 256, 3), dtype=np.uint8)
    frame[:, :128] = (255, 32, 32)
    frame[:, 128:] = (32, 64, 255)

    for mode in FILTERS:
        filtered, final = render_pipeline(
            frame,
            filter_mode=mode,
            pal_settings=PalSettings(),
            layout=LAYOUTS[1],
        )
        print(f"{mode}: filtered={filtered.shape[1]}x{filtered.shape[0]}, final={final.shape[1]}x{final.shape[0]}")

    _, pal_1080 = render_pipeline(
        frame,
        filter_mode=FILTERS[1],
        pal_settings=PalSettings(),
        layout=LAYOUTS[3],
    )
    assert pal_1080.shape == (1080, 1152, 3)
    print("PAL NES 1080p preset: 1152x1080 OK")


if __name__ == "__main__":
    main()
