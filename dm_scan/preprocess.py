import cv2
import numpy as np
from .config import ScanConfig

def to_gray(img: np.ndarray) -> np.ndarray:
    """Convert BGR → grayscale if needed."""
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

def denoise(gray: np.ndarray, ksize: int) -> np.ndarray:
    """Apply median blur denoising."""
    k = ksize if ksize % 2 == 1 else ksize + 1
    return cv2.medianBlur(gray, k)

def apply_clahe(gray: np.ndarray, clip: float, tile: int) -> np.ndarray:
    """Apply CLAHE contrast enhancement."""
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile))
    return clahe.apply(gray)

def binarize(gray: np.ndarray, mode: int) -> np.ndarray:
    """Binarize grayscale image using Otsu or adaptive thresholding."""
    if mode == 0:  # Otsu
        _, bw = cv2.threshold(gray, 0, 255,
                              cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    elif mode == 1:  # Adaptive mean
        bw = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
            cv2.THRESH_BINARY, 31, 5
        )
    else:  # Adaptive Gaussian
        bw = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 31, 5
        )
    return bw

def morph_cleanup(bw: np.ndarray, ksize: int) -> np.ndarray:
    """Clean binary mask with morphological open operation."""
    k = ksize if ksize % 2 == 1 else ksize + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    opened = cv2.morphologyEx(bw, cv2.MORPH_OPEN, kernel, iterations=1)
    return opened

def find_candidate_rois(bw: np.ndarray, cfg: ScanConfig) -> list[tuple[int, int, int, int]]:
    """
    Find candidate DataMatrix regions in binary image.
    Returns list of (x, y, w, h).
    """
    contours, _ = cv2.findContours(255 - bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rois: list[tuple[int, int, int, int]] = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w < cfg.min_roi_side or h < cfg.min_roi_side:
            continue
        if w > cfg.max_roi_side or h > cfg.max_roi_side:
            continue
        area = w * h
        if area < cfg.min_roi_area:
            continue
        # Prefer near-squares
        ar = w / max(h, 1)
        if 0.6 <= ar <= 1.6:
            rois.append((x, y, w, h))
    # Sort by area (largest first)
    rois.sort(key=lambda r: r[2] * r[3], reverse=True)
    return rois

def preprocess_full(gray: np.ndarray, cfg: ScanConfig) -> tuple[np.ndarray, np.ndarray]:
    """
    Run the full preprocessing pipeline:
    1. Denoise
    2. CLAHE
    3. Threshold
    4. Morph cleanup
    Returns (enhanced grayscale, binary mask).
    """
    g = denoise(gray, cfg.median_ksize)
    cv2.imwrite("debug_step1_denoised.png", g)

    g = apply_clahe(g, cfg.clahe_clip, cfg.clahe_tile)
    cv2.imwrite("debug_step2_clahe.png", g)

    bw = binarize(g, cfg.threshold_mode)
    cv2.imwrite("debug_step3_bw_raw.png", bw)

    bw = morph_cleanup(bw, cfg.morph_open)
    cv2.imwrite("debug_step4_bw_morph.png", bw)

    return g, bw
