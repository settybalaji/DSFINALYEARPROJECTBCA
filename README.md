# License Plate Recognition (Data Science Project)

Detects vehicle number plates in images / video / webcam and reads the text
using **OpenCV** (detection + preprocessing) and **OCR** (Tesseract or EasyOCR).
Includes Indian plate format validation (e.g. `KA09AB1234`), a CSV export,
a Streamlit web app and an accuracy evaluation script.

## Pipeline
1. **Detection** - bilateral filter + Canny edges + contours, and a blackhat/Sobel
   morphology method; candidates are filtered by aspect ratio and area.
2. **Preprocessing** - crop, trim frame, resize, CLAHE, Otsu and adaptive threshold.
3. **OCR** - Tesseract (default) or EasyOCR on every variant.
4. **Post-processing** - fix O/0, I/1, S/5, B/8 confusions by position and
   validate with the Indian plate regex; best valid, highest-confidence result wins.
5. **Output** - annotated image + `output/results.csv`.

## Setup
1. Install Python 3.9+
2. Install the Tesseract OCR engine:
   - Windows: https://github.com/UB-Mannheim/tesseract/wiki  (then add it to PATH,
     or set `pytesseract.pytesseract.tesseract_cmd` in `lpr/ocr.py`)
   - Ubuntu: `sudo apt install tesseract-ocr`
   - macOS: `brew install tesseract`
3. `pip install -r requirements.txt`

## Run
```
python make_sample.py                         # create test images (optional)
python main.py --image data/sample_images/sample1.jpg
python main.py --folder data/sample_images    # whole folder -> output/results.csv
python main.py --video my_video.mp4           # press q to quit
python main.py --webcam
python main.py --folder data/sample_images --ocr easyocr   # needs: pip install easyocr
streamlit run app.py                          # web interface
python evaluate.py                            # accuracy using data/labels.csv
```

## Use your own data
Put real vehicle photos in `data/sample_images/`, add rows to `data/labels.csv`
(`file,plate`) and run `python evaluate.py`.

## Structure
```
main.py        command line app          app.py       Streamlit web app
evaluate.py    accuracy report           make_sample.py  synthetic test images
lpr/detector.py   plate detection        lpr/preprocess.py  image cleanup
lpr/ocr.py        OCR engines            lpr/pipeline.py    full pipeline
lpr/utils.py      cleaning + validation
```

## Limitations / future work
Classical detection works best on clear, front-facing plates. For harder real-world
images, train a YOLOv8 plate detector and plug it into `lpr/detector.py`.
# DSFINALYEARPROJECTBCA
