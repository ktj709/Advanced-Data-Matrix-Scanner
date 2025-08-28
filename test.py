from pylibdmtx.pylibdmtx import encode
from PIL import Image
import cv2
import numpy as np

from dm_scan.config import ScanConfig
from dm_scan.preprocess import preprocess_full

# Step 1: Generate a test DataMatrix image
data = b"HELLO123"
encoded = encode(data)
img = Image.frombytes('RGB', (encoded.width, encoded.height), encoded.pixels)
img.save("test_code.png")
print("✅ Saved test barcode as test_code.png")

# Step 2: Load it back as grayscale (for pipeline)
gray = cv2.imread("test_code.png", cv2.IMREAD_GRAYSCALE)

# Step 3: Run preprocessing
cfg = ScanConfig()
g, bw = preprocess_full(gray, cfg)

# Step 4: Show results
cv2.imshow("Gray (CLAHE)", g)
cv2.imshow("Binary (Thresholded)", bw)
cv2.waitKey(0)
cv2.destroyAllWindows()
