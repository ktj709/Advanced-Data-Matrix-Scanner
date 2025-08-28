import numpy as np
from PIL import Image
from pylibdmtx.pylibdmtx import decode as dm_decode

def _decode_numpy(gray: np.ndarray):
    pil = Image.fromarray(gray)
    return dm_decode(pil)

def decode_fullframe(gray: np.ndarray, try_invert: bool = True):
    for variant in (gray, 255 - gray) if try_invert else (gray,):
        results = _decode_numpy(variant)
        if results:
            r = results[0]
            return {
                "text": r.data.decode(errors="ignore"),
                "rect": getattr(r, "rect", None),
                "quality": getattr(r, "quality", None),
            }
    return None

def decode_rois(gray: np.ndarray, rois, try_invert=True, limit=100):
    attempts = 0
    for (x, y, w, h) in rois:
        crop = gray[y:y+h, x:x+w]
        res = decode_fullframe(crop, try_invert)
        attempts += 1
        if res:
            res["rect"] = {"x": int(x), "y": int(y), "w": int(w), "h": int(h)}
            return res
        if attempts >= limit:
            break
    return None
