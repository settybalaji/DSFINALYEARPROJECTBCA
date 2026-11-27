"""Generates synthetic sample vehicle images so you can test without a dataset."""
import cv2, numpy as np, os, pandas as pd

os.makedirs("data/sample_images", exist_ok=True)
plates = ["KA09AB1234", "KA35M4821", "MH12DE1433", "KA01HG7788"]
rows = []
rng = np.random.default_rng(1)
for i, p in enumerate(plates, 1):
    img = np.full((480, 720, 3), (90, 90, 95), np.uint8)
    img += rng.integers(0, 15, img.shape, dtype=np.uint8)
    cv2.rectangle(img, (60, 120), (660, 440), (40, 60, 150), -1)   # car body
    cv2.rectangle(img, (150, 60), (570, 150), (60, 80, 170), -1)   # roof
    x, y, w, h = 230, 320, 260, 70
    cv2.rectangle(img, (x, y), (x + w, y + h), (255, 255, 255), -1)
    cv2.rectangle(img, (x, y), (x + w, y + h), (0, 0, 0), 3)
    txt = p[:2] + " " + p[2:4] + " " + p[4:-4] + " " + p[-4:]
    cv2.putText(img, txt, (x + 12, y + 48), cv2.FONT_HERSHEY_DUPLEX, 0.95, (0, 0, 0), 2)
    cv2.imwrite(f"data/sample_images/sample{i}.jpg", img)
    rows.append({"file": f"sample{i}.jpg", "plate": p})
pd.DataFrame(rows).to_csv("data/labels.csv", index=False)
print("Sample images created.")
