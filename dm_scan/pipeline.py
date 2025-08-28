import cv2
import numpy as np
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass
from PIL import Image
from pylibdmtx.pylibdmtx import decode as dm_decode
from .config import ScanConfig  # Keep your original config for compatibility

@dataclass
class EnhancedScanConfig:
    # Image scaling
    upscale_factor: float = 3.0
    min_image_size: int = 400
    
    # Preprocessing variants
    use_multiple_variants: bool = True
    
    # Denoising
    bilateral_d: int = 9
    bilateral_sigma_color: float = 75
    bilateral_sigma_space: float = 75
    
    # Sharpening
    sharpen_strength: float = 1.5
    
    # CLAHE variants
    clahe_configs: List[Tuple[float, int]] = None
    
    # Threshold variants  
    use_multiple_thresholds: bool = True
    
    # Morphology
    morph_iterations: int = 1
    
    # ROI detection
    min_contour_area: int = 50
    max_contour_area: int = 50000
    aspect_ratio_range: Tuple[float, float] = (0.5, 2.0)
    
    def __post_init__(self):
        if self.clahe_configs is None:
            self.clahe_configs = [
                (2.0, 8), (4.0, 8), (6.0, 8), (8.0, 8),
                (3.0, 4), (5.0, 16)
            ]

# Keep your original DataMatrixScanner for backward compatibility
class DataMatrixScanner:
    def __init__(self, cfg: ScanConfig = None):
        self.cfg = cfg or ScanConfig()
        # Also create an enhanced scanner internally
        self.enhanced = EnhancedDataMatrixScanner()

    def process(self, gray: np.ndarray):
        # Try original method first (fast)
        from . import preprocess, decoder
        
        # Step 1: upscale faint codes
        gray_resized = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        
        # Step 2: preprocess
        g, bw = preprocess.preprocess_full(gray_resized, self.cfg)
        
        # Step 3: full-frame decode
        res = decoder.decode_fullframe(gray_resized, try_invert=self.cfg.try_invert)
        if res:
            return {"ok": True, "mode": "original_full", "result": res}

        # Step 4: ROI decode
        rois = preprocess.find_candidate_rois(bw, self.cfg)
        res = decoder.decode_rois(gray_resized, rois, try_invert=self.cfg.try_invert,
                                  limit=self.cfg.roi_attempt_limit)
        if res:
            return {"ok": True, "mode": "original_roi", "result": res}

        # Step 5: If original method fails, use enhanced method
        print("Original method failed, trying enhanced method...")
        return self.enhanced.process(gray)

class EnhancedDataMatrixScanner:
    def __init__(self, config: EnhancedScanConfig = None):
        self.config = config or EnhancedScanConfig()
    
    def preprocess_image(self, img: np.ndarray) -> np.ndarray:
        """Basic preprocessing: resize and convert to grayscale"""
        if img.ndim == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Ensure minimum size
        h, w = img.shape
        if min(h, w) < self.config.min_image_size:
            scale = self.config.min_image_size / min(h, w)
            new_w, new_h = int(w * scale), int(h * scale)
            img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        
        # Additional upscaling for very small codes
        if self.config.upscale_factor > 1.0:
            img = cv2.resize(img, None, 
                           fx=self.config.upscale_factor, 
                           fy=self.config.upscale_factor, 
                           interpolation=cv2.INTER_CUBIC)
        
        return img
    
    def create_variants(self, img: np.ndarray) -> List[np.ndarray]:
        """Create multiple processed variants of the image"""
        variants = []
        
        # Original
        variants.append(img.copy())
        
        if not self.config.use_multiple_variants:
            return variants
        
        # Bilateral filtering (noise reduction while preserving edges)
        bilateral = cv2.bilateralFilter(
            img, 
            self.config.bilateral_d,
            self.config.bilateral_sigma_color,
            self.config.bilateral_sigma_space
        )
        variants.append(bilateral)
        
        # Sharpening
        kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]]) * self.config.sharpen_strength
        sharpened = cv2.filter2D(img, -1, kernel)
        sharpened = np.clip(sharpened, 0, 255).astype(np.uint8)
        variants.append(sharpened)
        
        # Gaussian blur + unsharp mask
        blurred = cv2.GaussianBlur(img, (3, 3), 1.0)
        unsharp = cv2.addWeighted(img, 1.5, blurred, -0.5, 0)
        unsharp = np.clip(unsharp, 0, 255).astype(np.uint8)
        variants.append(unsharp)
        
        # CLAHE variants
        for clip_limit, tile_size in self.config.clahe_configs:
            clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_size, tile_size))
            clahe_img = clahe.apply(img)
            variants.append(clahe_img)
        
        # Histogram equalization
        equalized = cv2.equalizeHist(img)
        variants.append(equalized)
        
        # Gamma correction variants
        for gamma in [0.5, 0.7, 1.3, 1.8]:
            gamma_corrected = self.adjust_gamma(img, gamma)
            variants.append(gamma_corrected)
        
        return variants
    
    def adjust_gamma(self, image: np.ndarray, gamma: float = 1.0) -> np.ndarray:
        """Apply gamma correction"""
        inv_gamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in range(256)]).astype(np.uint8)
        return cv2.LUT(image, table)
    
    def create_binary_variants(self, img: np.ndarray) -> List[np.ndarray]:
        """Create multiple binary versions using different thresholding methods"""
        binary_variants = []
        
        # Otsu thresholding
        _, otsu = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        binary_variants.append(otsu)
        binary_variants.append(255 - otsu)  # Inverted
        
        if not self.config.use_multiple_thresholds:
            return binary_variants
        
        # Adaptive thresholding variants
        for method in [cv2.ADAPTIVE_THRESH_MEAN_C, cv2.ADAPTIVE_THRESH_GAUSSIAN_C]:
            for block_size in [11, 21, 31, 51]:
                for C in [2, 5, 10, 15]:
                    adaptive = cv2.adaptiveThreshold(
                        img, 255, method, cv2.THRESH_BINARY, block_size, C
                    )
                    binary_variants.append(adaptive)
                    binary_variants.append(255 - adaptive)  # Inverted
        
        # Triangle thresholding (good for bimodal distributions)
        try:
            _, triangle = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_TRIANGLE)
            binary_variants.append(triangle)
            binary_variants.append(255 - triangle)
        except:
            pass
        
        # Manual threshold variants
        for thresh_val in range(50, 200, 25):
            _, manual = cv2.threshold(img, thresh_val, 255, cv2.THRESH_BINARY)
            binary_variants.append(manual)
            binary_variants.append(255 - manual)
        
        return binary_variants
    
    def morphological_cleanup(self, binary_img: np.ndarray) -> List[np.ndarray]:
        """Apply different morphological operations"""
        cleaned_variants = [binary_img.copy()]
        
        # Different kernel sizes and shapes
        for kernel_size in [2, 3, 4, 5]:
            for shape in [cv2.MORPH_RECT, cv2.MORPH_ELLIPSE]:
                kernel = cv2.getStructuringElement(shape, (kernel_size, kernel_size))
                
                # Opening (remove noise)
                opened = cv2.morphologyEx(binary_img, cv2.MORPH_OPEN, kernel, 
                                        iterations=self.config.morph_iterations)
                cleaned_variants.append(opened)
                
                # Closing (fill gaps)
                closed = cv2.morphologyEx(binary_img, cv2.MORPH_CLOSE, kernel,
                                        iterations=self.config.morph_iterations)
                cleaned_variants.append(closed)
        
        return cleaned_variants
    
    def decode_with_pylibdmtx(self, img: np.ndarray) -> Optional[Dict[str, Any]]:
        """Attempt to decode using pylibdmtx"""
        try:
            pil_img = Image.fromarray(img)
            results = dm_decode(pil_img)
            
            if results:
                result = results[0]
                rect_data = None
                
                # Handle rectangle data safely
                if hasattr(result, 'rect') and result.rect:
                    # Ensure positive dimensions
                    x = max(0, result.rect.left)
                    y = max(0, result.rect.top)
                    w = max(1, abs(result.rect.width))
                    h = max(1, abs(result.rect.height))
                    
                    rect_data = {"x": x, "y": y, "w": w, "h": h}
                
                return {
                    "text": result.data.decode('utf-8', errors='ignore'),
                    "rect": rect_data,
                    "quality": getattr(result, 'quality', None)
                }
        except Exception as e:
            pass  # Silent fail for cleaner output
            
        return None
    
    def find_candidate_regions(self, binary_img: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Find potential Data Matrix regions"""
        contours, _ = cv2.findContours(binary_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        candidates = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if self.config.min_contour_area <= area <= self.config.max_contour_area:
                x, y, w, h = cv2.boundingRect(contour)
                aspect_ratio = w / float(h)
                
                if (self.config.aspect_ratio_range[0] <= aspect_ratio <= 
                    self.config.aspect_ratio_range[1]):
                    candidates.append((x, y, w, h))
        
        # Sort by area (largest first)
        candidates.sort(key=lambda c: c[2] * c[3], reverse=True)
        return candidates
    
    def process(self, img: np.ndarray) -> Dict[str, Any]:
        """Main processing pipeline"""
        print("Starting enhanced Data Matrix scanning...")
        
        # Preprocess
        img = self.preprocess_image(img)
        print(f"Preprocessed image size: {img.shape}")
        
        # Try full image decode first
        result = self.decode_with_pylibdmtx(img)
        if result:
            return {"ok": True, "mode": "enhanced_direct", "result": result}
        
        # Create grayscale variants
        gray_variants = self.create_variants(img)
        print(f"Created {len(gray_variants)} grayscale variants")
        
        # Try each grayscale variant
        for i, variant in enumerate(gray_variants):
            result = self.decode_with_pylibdmtx(variant)
            if result:
                return {"ok": True, "mode": f"enhanced_grayscale_{i}", "result": result}
        
        # Create binary variants and try decoding
        print("Trying binary variants...")
        for i, gray_variant in enumerate(gray_variants[:5]):  # Limit to first 5 to avoid too many combinations
            binary_variants = self.create_binary_variants(gray_variant)
            
            for j, binary in enumerate(binary_variants[:20]):  # Limit binary variants
                # Try direct decode
                result = self.decode_with_pylibdmtx(binary)
                if result:
                    return {"ok": True, "mode": f"enhanced_binary_{i}_{j}", "result": result}
                
                # Try ROI-based decoding
                candidates = self.find_candidate_regions(binary)
                for l, (x, y, w, h) in enumerate(candidates[:5]):  # Limit candidates
                    roi = gray_variant[y:y+h, x:x+w]
                    if roi.size > 0:
                        result = self.decode_with_pylibdmtx(roi)
                        if result:
                            # Adjust coordinates back to original image
                            if result["rect"]:
                                result["rect"]["x"] += x
                                result["rect"]["y"] += y
                            return {"ok": True, "mode": f"enhanced_roi_{i}_{j}_{l}", "result": result}
        
        return {"ok": False, "mode": "enhanced_failed", "result": None}