from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
import numpy as np
import cv2
from .pipeline import DataMatrixScanner


app = FastAPI(title="DataMatrix Scanner API")
scanner = DataMatrixScanner()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/decode")
async def decode(file: UploadFile = File(...)):
    raw = await file.read()
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return JSONResponse({"ok": False, "error": "bad_image"}, status_code=400)
    out = scanner.process(img)
    return out
