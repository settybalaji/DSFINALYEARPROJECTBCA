"""Classical computer-vision plate detector (no training data needed)."""
import cv2
import numpy as np


def _candidates_from_edges(gray):
    blur = cv2.bilateralFilter(gray, 11, 17, 17)
    edged = cv2.Canny(blur, 30, 200)
    edged = cv2.dilate(edged, None, iterations=1)
    cnts, _ = cv2.findContours(edged, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    return sorted(cnts, key=cv2.contourArea, reverse=True)[:30]


def _candidates_from_morph(gray):
    """Blackhat + gradient approach: good for dark text on light plates."""
    rect = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 7))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, rect)
    grad = cv2.Sobel(blackhat, cv2.CV_32F, 1, 0, ksize=-1)
    grad = np.absolute(grad)
    mn, mx = grad.min(), grad.max()
    grad = (255 * (grad - mn) / (mx - mn + 1e-6)).astype("uint8")
    grad = cv2.GaussianBlur(grad, (5, 5), 0)
    grad = cv2.morphologyEx(grad, cv2.MORPH_CLOSE, rect)
    _, thr = cv2.threshold(grad, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    thr = cv2.erode(thr, None, iterations=2)
    thr = cv2.dilate(thr, None, iterations=3)
    cnts, _ = cv2.findContours(thr, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return sorted(cnts, key=cv2.contourArea, reverse=True)[:15]


def detect_plates(img, min_ar=2.0, max_ar=6.5, max_candidates=5):
    """Return list of (x, y, w, h) boxes likely to contain a licence plate."""
    h_img, w_img = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    boxes = []
    for cnts in (_candidates_from_edges(gray), _candidates_from_morph(gray)):
        for c in cnts:
            x, y, w, h = cv2.boundingRect(c)
            if h == 0:
                continue
            ar = w / float(h)
            area_ratio = (w * h) / float(w_img * h_img)
            if min_ar <= ar <= max_ar and 0.005 <= area_ratio <= 0.4 and w > 60:
                boxes.append((x, y, w, h))
    final = []
    for b in sorted(boxes, key=lambda b: b[2] * b[3], reverse=True):
        if all(_iou(b, f) < 0.5 for f in final):
            final.append(b)
    return final[:max_candidates]


def _iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = aw * ah + bw * bh - inter
    return inter / union if union else 0
