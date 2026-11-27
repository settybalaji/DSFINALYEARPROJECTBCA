"""Measure accuracy on labelled images.

Put images in data/sample_images/ and create data/labels.csv:
    file,plate
    car1.jpg,KA09AB1234
Run: python evaluate.py
"""
import cv2, pandas as pd
from lpr import PlateRecognizer
from lpr.utils import clean_text

labels = pd.read_csv("data/labels.csv")
rec = PlateRecognizer()
correct = 0
rows = []
for _, r in labels.iterrows():
    img = cv2.imread(f"data/sample_images/{r['file']}")
    _, res = rec.recognize(img)
    pred = res[0]["text"] if res else ""
    ok = pred == clean_text(r["plate"])
    correct += ok
    rows.append({"file": r["file"], "actual": r["plate"], "predicted": pred, "correct": ok})
df = pd.DataFrame(rows)
print(df.to_string(index=False))
print(f"\nAccuracy: {correct}/{len(df)} = {100 * correct / max(1, len(df)):.1f}%")
df.to_csv("output/evaluation.csv", index=False)
