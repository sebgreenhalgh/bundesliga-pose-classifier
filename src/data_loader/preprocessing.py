"""Shared raw-image transformation used offline and at inference."""

import cv2
import numpy as np

from .depth_utils import get_depth
from .io_utils import fitted_size, read_image, resize_with_padding
from .segmentation import improved_segmentation


def preprocess_image(image, image_size, *, depth_model):
    """Return uint8 [R,G,B,foreground mask,relative depth]. Array inputs must be BGR."""
    bgr = image if isinstance(image, np.ndarray) else read_image(image)
    if bgr.dtype != np.uint8 or bgr.ndim != 3 or bgr.shape[-1] != 3:
        raise ValueError("Expected uint8 H x W x 3 OpenCV BGR input.")
    rgb = resize_with_padding(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), image_size)
    # Exclude artificial letterbox bars from GrabCut's background and face estimates.
    h, w = fitted_size(bgr.shape, image_size)
    top, left = (image_size[0] - h) // 2, (image_size[1] - w) // 2
    mask = np.zeros(image_size, dtype=np.uint8)
    mask[top:top+h, left:left+w] = improved_segmentation(rgb[top:top+h, left:left+w])
    depth = resize_with_padding(get_depth(bgr, depth_model), image_size)
    return np.dstack((rgb, mask, depth))
