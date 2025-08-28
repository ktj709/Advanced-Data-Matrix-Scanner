import cv2
import numpy as np

def load_image(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read {path}")
    return img

def open_camera(index: int = 0):
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera {index}")
    return cap

def read_frame(cap) -> np.ndarray:
    ret, frame = cap.read()
    if not ret:
        raise RuntimeError("Failed to grab frame")
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
