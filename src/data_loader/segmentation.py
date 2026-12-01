"""Studio-photo foreground segmentation. All public color inputs use RGB."""

from functools import lru_cache

import cv2
import numpy as np


@lru_cache(maxsize=1)
def _get_face_cascade():
    path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(path)
    if cascade.empty():
        raise FileNotFoundError(f"OpenCV face cascade missing: {path}")
    return cascade


def refine_contours(mask, min_size=500):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cleaned = np.zeros_like(mask)
    for contour in contours:
        if cv2.contourArea(contour) > min_size:
            cv2.drawContours(cleaned, [contour], -1, 255, cv2.FILLED)
    return cleaned


def improved_segmentation(image):
    """Use thresholding, contour cleanup, face seeds and GrabCut. Foreground = 255."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    if min(h, w) < 3 or gray.min() == gray.max():
        return np.zeros((h, w), dtype=np.uint8)
    faces = _get_face_cascade().detectMultiScale(gray, 1.1, 5, minSize=(50, 50))
    headshot = h / w > 1.2 or len(faces) > 0
    gray = cv2.equalizeHist(gray)
    if headshot:
        gray = cv2.medianBlur(gray, 5)
    border = np.concatenate((gray[0], gray[-1], gray[:, 0], gray[:, -1]))
    # Historical thresholding assumed a light backdrop. Orient dark studio backgrounds first.
    if np.median(border) < 128:
        gray = cv2.bitwise_not(gray)
    adaptive = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 19, 6)
    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    mask = refine_contours(cv2.bitwise_or(adaptive, otsu), min(500, h * w * 0.01))
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    if headshot:
        eroded = cv2.erode(mask, kernel, iterations=2)
        if eroded.any():
            mask = eroded
    if not mask.any():
        return mask
    seeds = np.where(mask > 0, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
    # Keep an interior foreground seed when the player's clothing is a uniform color.
    # Marking every eroded-away clothing pixel as definite background can erase the player.
    interior = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    seeds[interior >= 0.7 * interior.max()] = cv2.GC_FGD
    for x, y, fw, fh in faces:
        seeds[y:y+fh, x:x+fw] = cv2.GC_FGD
    b = max(1, min(10, h // 10, w // 10))
    seeds[:b] = seeds[-b:] = seeds[:, :b] = seeds[:, -b:] = cv2.GC_BGD
    if np.count_nonzero(seeds & 1) < 5 or np.count_nonzero(seeds == cv2.GC_BGD) < 5:
        return mask
    cv2.setRNGSeed(0)
    bg, fg = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(cv2.cvtColor(image, cv2.COLOR_RGB2BGR), seeds, None, bg, fg, 5, cv2.GC_INIT_WITH_MASK)
    foreground = np.isin(seeds, [cv2.GC_FGD, cv2.GC_PR_FGD]).astype(np.uint8) * 255
    return cv2.medianBlur(foreground, 5)
