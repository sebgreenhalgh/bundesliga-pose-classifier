"""OpenCV image I/O with an explicit BGR disk boundary and (height, width) sizes."""

from pathlib import Path

import cv2
import numpy as np


def read_image(path, flags=cv2.IMREAD_COLOR):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Image missing: {path}")
    # imdecode also handles Unicode Windows filenames.
    data = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(data, flags) if data.size else None
    if image is None:
        raise ValueError(f"OpenCV could not decode image: {path}")
    return image


def fitted_size(shape, target_size):
    h, w = shape[:2]
    th, tw = target_size
    if min(h, w, th, tw) <= 0:
        raise ValueError(f"Invalid source or target dimensions: {shape}, {target_size}")
    scale = min(th / h, tw / w)
    return max(1, round(h * scale)), max(1, round(w * scale))


def resize_with_padding(image, target_size, *, is_mask=False, pad_value=0):
    """Letterbox one modality. Nearest-neighbor interpolation preserves mask labels."""
    th, tw = (target_size, target_size) if isinstance(target_size, int) else target_size
    h, w = fitted_size(image.shape, (th, tw))
    interp = cv2.INTER_AREA if h < image.shape[0] or w < image.shape[1] else cv2.INTER_LINEAR
    content = cv2.resize(image, (w, h), interpolation=cv2.INTER_NEAREST if is_mask else interp)
    canvas = np.full((th, tw, *content.shape[2:]), pad_value, dtype=content.dtype)
    top, left = (th - h) // 2, (tw - w) // 2
    canvas[top:top+h, left:left+w] = content
    return canvas


def save_image(path, array):
    """Write one new PNG. The caller supplies OpenCV channel order."""
    ok, encoded = cv2.imencode(".png", array)
    if not ok:
        raise OSError(f"Could not encode PNG for {path}")
    with Path(path).open("xb") as stream:
        stream.write(encoded.tobytes())
