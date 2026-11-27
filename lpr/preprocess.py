import cv2


def preprocess_plate(plate_bgr):
    """Return several preprocessed variants of a cropped plate for OCR."""
    gray = cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    # trim the plate frame/border so it is not read as characters
    my, mx = int(h * 0.12), int(w * 0.04)
    gray = gray[my:h - my, mx:w - mx]
    h, w = gray.shape
    scale = max(1.0, 200.0 / h)
    gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    gray = cv2.bilateralFilter(gray, 9, 75, 75)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enh = clahe.apply(gray)

    _, otsu = cv2.threshold(enh, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    adapt = cv2.adaptiveThreshold(enh, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                  cv2.THRESH_BINARY, 31, 10)
    if otsu.mean() < 127:  # ensure dark text on white background
        otsu = cv2.bitwise_not(otsu)
    # white margin helps Tesseract a lot
    pad = lambda im: cv2.copyMakeBorder(im, 20, 20, 30, 30, cv2.BORDER_CONSTANT, value=255)
    return {"gray": pad(enh), "otsu": pad(otsu), "adaptive": pad(adapt)}
