import re

# Indian plate format, e.g. KA09AB1234, KA01A1234, DL3CAB1234
INDIA_PLATE = re.compile(r"^[A-Z]{2}\d{1,2}[A-Z]{1,3}\d{4}$")

# Common OCR confusions, applied by position
TO_DIGIT = {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "Z": "2", "S": "5", "B": "8", "G": "6"}
TO_ALPHA = {"0": "O", "1": "I", "2": "Z", "5": "S", "8": "B", "6": "G"}


def clean_text(text: str) -> str:
    """Keep only A-Z and 0-9, uppercase."""
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def fix_indian_plate(text: str) -> str:
    """Fix typical OCR confusions using the AA00AA0000 layout (10-char plates)."""
    t = clean_text(text)
    if len(t) == 10:
        pattern = "AADDAADDDD"
    elif len(t) == 9:
        pattern = "AADDADDDD"
    else:
        return t
    out = []
    for ch, kind in zip(t, pattern):
        if kind == "D":
            out.append(TO_DIGIT.get(ch, ch))
        else:
            out.append(TO_ALPHA.get(ch, ch))
    return "".join(out)


def is_valid_plate(text: str) -> bool:
    return bool(INDIA_PLATE.match(text))
