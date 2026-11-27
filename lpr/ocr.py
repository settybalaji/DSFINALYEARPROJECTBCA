from .utils import fix_indian_plate, is_valid_plate


class OCREngine:
    def __init__(self, backend="tesseract"):
        self.backend = backend
        if backend == "easyocr":
            import easyocr
            self.reader = easyocr.Reader(["en"], gpu=False)
        else:
            import pytesseract
            self.pt = pytesseract

    def read(self, image):
        if self.backend == "easyocr":
            res = self.reader.readtext(image, allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
            return "".join(r[1] for r in res), (sum(r[2] for r in res) / len(res) if res else 0.0)
        best = ("", 0.0)
        for psm in (7, 8):
            cfg = f"--oem 3 --psm {psm} -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
            data = self.pt.image_to_data(image, config=cfg, output_type=self.pt.Output.DICT)
            words = [(w, float(c)) for w, c in zip(data["text"], data["conf"]) if w.strip() and float(c) >= 0]
            if not words:
                continue
            text = "".join(w for w, _ in words)
            conf = sum(c for _, c in words) / len(words) / 100.0
            if conf == 0.0:  # some Tesseract builds report 0 when a whitelist is set
                conf = self._plain_conf(image, psm)
            if (len(text) >= 6, conf) > (len(best[0]) >= 6, best[1]):
                best = (text, conf)
        return best

    def _plain_conf(self, image, psm):
        d = self.pt.image_to_data(image, config=f"--oem 3 --psm {psm}", output_type=self.pt.Output.DICT)
        cs = [float(c) for t, c in zip(d["text"], d["conf"]) if t.strip() and float(c) >= 0]
        return sum(cs) / len(cs) / 100.0 if cs else 0.0

    def best_text(self, variants):
        """Try each preprocessed variant; prefer valid-format plates, then confidence."""
        best = ("", 0.0, False)
        for img in variants.values():
            raw, conf = self.read(img)
            txt = fix_indian_plate(raw)
            valid = is_valid_plate(txt)
            if (valid, conf, len(txt)) > (best[2], best[1], len(best[0])):
                best = (txt, conf, valid)
        return best
