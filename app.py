"""Web UI:  streamlit run app.py"""
import cv2, numpy as np, pandas as pd, streamlit as st
from lpr import PlateRecognizer

st.set_page_config(page_title="License Plate Recognition", layout="wide")
st.title("🚗 License Plate Recognition")
st.caption("Data Science project - OpenCV + OCR")


@st.cache_resource
def load(backend):
    return PlateRecognizer(backend)


backend = st.sidebar.selectbox("OCR engine", ["tesseract", "easyocr"])
file = st.file_uploader("Upload a vehicle image", type=["jpg", "jpeg", "png"])
if file:
    img = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)
    annotated, results = load(backend).recognize(img)
    c1, c2 = st.columns(2)
    c1.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption="Original")
    c2.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), caption="Detected")
    if results:
        df = pd.DataFrame([{k: v for k, v in r.items() if k != "box"} for r in results])
        st.dataframe(df, use_container_width=True)
        st.download_button("Download CSV", df.to_csv(index=False), "plates.csv")
    else:
        st.warning("No plate detected. Try a clearer, closer image.")
