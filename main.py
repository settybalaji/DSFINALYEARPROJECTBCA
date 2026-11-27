"""Command line interface.

Examples:
  python main.py --image data/sample_images/sample1.jpg
  python main.py --folder data/sample_images
  python main.py --video path/to/video.mp4
  python main.py --webcam
"""
import argparse, glob, os
import cv2, pandas as pd
from lpr import PlateRecognizer

EXT = ("*.jpg", "*.jpeg", "*.png", "*.bmp")


def run_images(rec, paths, out_dir):
    rows = []
    for p in paths:
        img = cv2.imread(p)
        if img is None:
            print(f"Skipping unreadable file: {p}")
            continue
        annotated, results = rec.recognize(img)
        cv2.imwrite(os.path.join(out_dir, "annotated_" + os.path.basename(p)), annotated)
        if not results:
            print(f"{os.path.basename(p)}: no plate found")
            rows.append({"file": os.path.basename(p), "plate": "", "confidence": 0, "valid_format": False})
        for r in results:
            print(f"{os.path.basename(p)}: {r['text']}  (conf={r['confidence']}, valid={r['valid_format']})")
            rows.append({"file": os.path.basename(p), "plate": r["text"],
                         "confidence": r["confidence"], "valid_format": r["valid_format"]})
    csv = os.path.join(out_dir, "results.csv")
    pd.DataFrame(rows).to_csv(csv, index=False)
    print(f"\nSaved results to {csv}")


def run_stream(rec, source):
    cap = cv2.VideoCapture(source)
    seen, n = set(), 0
    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        n += 1
        if n % 5 == 0:  # process every 5th frame for speed
            frame, results = rec.recognize(frame)
            for r in results:
                if r["valid_format"] and r["text"] not in seen:
                    seen.add(r["text"]); print("Detected:", r["text"])
        cv2.imshow("License Plate Recognition (q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release(); cv2.destroyAllWindows()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image"); ap.add_argument("--folder")
    ap.add_argument("--video"); ap.add_argument("--webcam", action="store_true")
    ap.add_argument("--ocr", default="tesseract", choices=["tesseract", "easyocr"])
    ap.add_argument("--out", default="output")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rec = PlateRecognizer(a.ocr)
    if a.image:
        run_images(rec, [a.image], a.out)
    elif a.folder:
        files = sorted(sum([glob.glob(os.path.join(a.folder, e)) for e in EXT], []))
        run_images(rec, files, a.out)
    elif a.video:
        run_stream(rec, a.video)
    elif a.webcam:
        run_stream(rec, 0)
    else:
        ap.print_help()
