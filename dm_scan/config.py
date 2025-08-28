from dataclasses import dataclass

@dataclass
class ScanConfig:
    # --- Denoising ---
    # A bit stronger than default to reduce noise in faint scans
    median_ksize: int = 5   # must be odd

    # --- Contrast (CLAHE) ---
    # Higher clip limit = stronger local contrast enhancement
    clahe_clip: float = 5.0
    clahe_tile: int = 8

    # --- Thresholding ---
    # 0 = Otsu (global), 1 = Adaptive Mean, 2 = Adaptive Gaussian
    # Gaussian works best for uneven lighting or faint codes
    threshold_mode: int = 2

    # --- Morphology ---
    # Small kernel so we don’t lose details of faint codes
    morph_open: int = 1

    # --- ROI Filtering ---
    # Lower minimums so small faint codes aren’t discarded
    min_roi_side: int = 8
    max_roi_side: int = 2048
    min_roi_area: int = 8 * 8

    # --- Decoding ---
    try_invert: bool = True       # also try white-on-black
    roi_attempt_limit: int = 100  # allow more ROI decode attempts
