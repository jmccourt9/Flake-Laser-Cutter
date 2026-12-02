"""Turn whatever image the user loads into an RGBA picture the planner can show."""
from typing import List, Tuple

import numpy as np
from PIL import Image, ImageOps

_SCIENTIFIC_MODES = ("I;16", "I;16B", "I;16L", "I", "F")


def _stretch_to_rgba(image: Image.Image) -> Image.Image:
    """Stretch a 16-bit/32-bit image to 8-bit over its finite pixels.

    Non-finite pixels (NaN/inf from Raman/AFM exports) become transparent.
    """
    data = np.asarray(image).astype(np.float64)
    finite = np.isfinite(data)
    out = np.zeros(data.shape + (4,), dtype=np.uint8)
    if finite.any():
        lo = data[finite].min()
        hi = data[finite].max()
        if hi > lo:
            grey = np.where(finite, (data - lo) / (hi - lo) * 255.0, 0.0)
            grey = np.rint(grey).astype(np.uint8)
        else:
            grey = np.zeros(data.shape, dtype=np.uint8)
        out[..., 0] = out[..., 1] = out[..., 2] = grey
    out[..., 3] = np.where(finite, 255, 0)
    return Image.fromarray(out, mode="RGBA")


def prepare_image(image: Image.Image) -> Tuple[Image.Image, List[str]]:
    """Return (RGBA image, status notes). Applies EXIF rotation, takes frame 0
    of multi-frame files, and stretches 16-bit/float data to 8-bit."""
    notes: List[str] = []
    n_frames = getattr(image, "n_frames", 1)
    if n_frames > 1:
        image.seek(0)
        notes.append(f"Used the first of its {n_frames} frames.")
    image = ImageOps.exif_transpose(image)
    if image.mode in _SCIENTIFIC_MODES:
        return _stretch_to_rgba(image), notes
    return image.convert("RGBA"), notes
