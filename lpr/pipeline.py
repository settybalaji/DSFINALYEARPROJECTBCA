import cv2
from .detector import detect_plates
from .preprocess import preprocess_plate
from .ocr import OCREngine


class PlateRecognizer:
    def __init__(self, ocr_backend="tesseract"):
        self.ocr = OCREngine(ocr_backend)

    def recognize(self, img):
        """Return (annotated_image, results). results: list of dict."""
        out = img.copy()
        results = []
        for (x, y, w, h) in detect_plates(img):
            pad = 4
            crop = img[max(0, y - pad): y + h + pad, max(0, x - pad): x + w + pad]
            text, conf, valid = self.ocr.best_text(preprocess_plate(crop))
            if len(text) < 6:
                continue
            results.append({"text": text, "confidence": round(conf, 3),
                            "valid_format": valid, "box": (x, y, w, h)})
        results.sort(key=lambda r: (r["valid_format"], r["confidence"]), reverse=True)
        for r in results:
            x, y, w, h = r["box"]
            color = (0, 200, 0) if r["valid_format"] else (0, 165, 255)
            cv2.rectangle(out, (x, y), (x + w, y + h), color, 2)
            cv2.putText(out, r["text"], (x, max(20, y - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        return out, results
