import argparse
import cv2
from dm_scan.acquisition import load_image, open_camera, read_frame
from dm_scan.pipeline import DataMatrixScanner

def draw_bbox(img, rect, color=(0, 255, 0)):
    if not rect: return img
    bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if hasattr(rect, "left"):  # from pylibdmtx.Rect
        x, y, w, h = rect.left, rect.top, rect.width, rect.height
    else:
        x, y, w, h = rect["x"], rect["y"], rect["w"], rect["h"]
    cv2.rectangle(bgr, (x, y), (x+w, y+h), color, 2)
    return bgr

def run_on_image(path: str):
    img = load_image(path)
    scanner = DataMatrixScanner()
    out = scanner.process(img)
    print(out)
    vis = draw_bbox(img, out.get("result", {}).get("rect")) if out.get("ok") else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    cv2.imshow("result", vis)
    cv2.waitKey(0)

def run_on_camera(index: int = 0):
    cap = open_camera(index)
    scanner = DataMatrixScanner()
    while True:
        gray = read_frame(cap)
        out = scanner.process(gray)
        vis = draw_bbox(gray, out.get("result", {}).get("rect")) if out.get("ok") else cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        cv2.imshow("camera", vis)
        if cv2.waitKey(1) & 0xFF == 27:  # ESC to quit
            break

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, help="Path to test image")
    parser.add_argument("--camera", type=int, help="Camera index")
    args = parser.parse_args()

    if args.image:
        run_on_image(args.image)
    elif args.camera is not None:
        run_on_camera(args.camera)
    else:
        print("Use --image path or --camera index")
