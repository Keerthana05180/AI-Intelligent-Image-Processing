import streamlit as st
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from io import BytesIO
import zipfile
import tempfile
import os

st.set_page_config(page_title="AI Image Processing & Analysis", page_icon="🌙", layout="wide")

st.markdown("""
<style>
.main {background-color:#f7f9fc;}
h1 {color:#17365d;}
[data-testid="stMetric"] {background:#eaf2f8;padding:12px;border-radius:10px;}
</style>
""", unsafe_allow_html=True)

st.title("🌙 AI-Based Intelligent Image Processing and Analysis System")
st.caption("DSC4019 – Digital Image Processing | Low-Light Image Enhancement, Analysis and Visualization")
st.markdown("Upload a low-light image and explore enhancement, frequency analysis, segmentation, feature extraction and image-quality metrics.")

def pil_to_bgr(pil):
    rgb = np.array(pil.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

def bgr_to_rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

def enhance_image(img, gamma=0.65, clip=2.0, denoise=True, sharpen=True):
    work = img.copy()
    if denoise:
        work = cv2.fastNlMeansDenoisingColored(work, None, 5, 5, 7, 21)
    lut = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)]).clip(0,255).astype("uint8")
    gamma_img = cv2.LUT(work, lut)
    lab = cv2.cvtColor(gamma_img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8,8))
    l = clahe.apply(l)
    out = cv2.cvtColor(cv2.merge((l,a,b)), cv2.COLOR_LAB2BGR)
    if sharpen:
        blur = cv2.GaussianBlur(out, (0,0), 1.2)
        out = cv2.addWeighted(out, 1.5, blur, -0.5, 0)
    return out

def metrics(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return {"Brightness (mean gray)": round(brightness,2),
            "Contrast (gray std)": round(contrast,2),
            "Sharpness (Laplacian variance)": round(sharpness,2),
            "Image width": int(img.shape[1]), "Image height": int(img.shape[0]),
            "Channels": int(img.shape[2])}

def fft_spectrum(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    f = np.fft.fft2(gray)
    shifted = np.fft.fftshift(f)
    mag = 20 * np.log(np.abs(shifted) + 1)
    return mag.astype(np.float32)

def segment(img, threshold):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
    kernel = np.ones((5,5), np.uint8)
    clean = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, kernel)
    edges = cv2.Canny(gray, 60, 150)
    return mask, clean, edges

def feature_summary(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    b,g,r = cv2.mean(img)[:3]
    edges = cv2.Canny(gray, 80, 160)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    largest = max((cv2.contourArea(c) for c in contours), default=0)
    hist = cv2.calcHist([gray],[0],None,[16],[0,256]).flatten()
    hist = hist / (hist.sum() + 1e-8)
    entropy = float(-np.sum(hist * np.log2(hist + 1e-8)))
    return {"Mean Red":round(r,2),"Mean Green":round(g,2),"Mean Blue":round(b,2),
            "Mean HSV Saturation":round(float(np.mean(hsv[:,:,1])),2),
            "Gray-level entropy (texture proxy)":round(entropy,3),
            "Edge pixels (%)":round(100*np.count_nonzero(edges)/edges.size,2),
            "Largest edge contour area":round(float(largest),2)}

def image_download(img):
    ok, encoded = cv2.imencode(".png", img)
    return encoded.tobytes() if ok else None

uploaded = st.sidebar.file_uploader("Upload an image", type=["png","jpg","jpeg","bmp","tif","tiff"])
st.sidebar.header("Enhancement settings")
gamma = st.sidebar.slider("Gamma correction", 0.25, 1.20, 0.65, 0.05)
clip = st.sidebar.slider("CLAHE contrast limit", 1.0, 5.0, 2.0, 0.5)
use_denoise = st.sidebar.checkbox("Noise reduction", True)
use_sharpen = st.sidebar.checkbox("Sharpening", True)

if uploaded is None:
    st.info("Upload an image from your computer or a low-light image from the Kaggle LOL dataset to begin.")
    st.markdown("**Recommended dataset:** [LOL Low-Light Image Dataset on Kaggle](https://www.kaggle.com/datasets/soumikrakshit/lol-dataset)")
    st.markdown("Use the low-light/input images to test this application. If the dataset includes normal-light reference images, compare them visually or use the optional reference-image metric section below.")
    st.stop()

try:
    pil = Image.open(uploaded)
    original = pil_to_bgr(pil)
except Exception as e:
    st.error(f"Could not read image: {e}")
    st.stop()

enhanced = enhance_image(original, gamma, clip, use_denoise, use_sharpen)
tab1, tab2, tab3, tab4, tab5 = st.tabs(["✨ Enhancement", "📊 Image Quality", "🌌 Frequency Analysis", "🧩 Segmentation & Edges", "🧠 Feature Analytics"])

with tab1:
    st.subheader("Low-light image enhancement")
    c1,c2 = st.columns(2)
    c1.image(bgr_to_rgb(original), caption="Original input", use_container_width=True)
    c2.image(bgr_to_rgb(enhanced), caption="Enhanced output (Gamma + CLAHE + optional denoise/sharpen)", use_container_width=True)
    st.download_button("Download enhanced image", image_download(enhanced), file_name="enhanced_image.png", mime="image/png")
    st.write("Pipeline: color denoising → gamma correction → LAB/CLAHE contrast enhancement → optional sharpening.")

with tab2:
    st.subheader("Before and after quality indicators")
    before, after = metrics(original), metrics(enhanced)
    c1,c2,c3 = st.columns(3)
    c1.metric("Brightness", after["Brightness (mean gray)"], f"{after['Brightness (mean gray)']-before['Brightness (mean gray)']:+.2f}")
    c2.metric("Contrast", after["Contrast (gray std)"], f"{after['Contrast (gray std)']-before['Contrast (gray std)']:+.2f}")
    c3.metric("Sharpness", after["Sharpness (Laplacian variance)"], f"{after['Sharpness (Laplacian variance)']-before['Sharpness (Laplacian variance)']:+.2f}")
    st.dataframe(pd.DataFrame([before,after], index=["Original","Enhanced"]), use_container_width=True)
    st.caption("These are no-reference indicators, not a guarantee of perceptual quality. Enhancement may increase noise or artifacts.")

with tab3:
    st.subheader("Fourier transform / frequency-domain analysis")
    spectrum = fft_spectrum(original)
    fig, ax = plt.subplots(figsize=(7,4))
    ax.imshow(spectrum, cmap="magma")
    ax.set_title("Centered log magnitude spectrum")
    ax.axis("off")
    st.pyplot(fig)
    st.caption("The center represents low spatial frequencies; farther areas represent high frequencies such as edges and fine details.")
    gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    f = np.fft.fft2(gray); fs = np.fft.fftshift(f)
    h,w = gray.shape; mask = np.zeros((h,w),np.uint8)
    radius = st.slider("Low-pass filter radius", 5, min(100, max(6,min(h,w)//2)), 30)
    cv2.circle(mask,(w//2,h//2),radius,1,-1)
    filtered = np.fft.ifft2(np.fft.ifftshift(fs*mask)).real
    filtered = np.clip(filtered,0,255).astype(np.uint8)
    st.image(filtered, caption="Low-pass filtered image (smooth/low-frequency content)", use_container_width=True)

with tab4:
    st.subheader("Thresholding, morphology and edge detection")
    threshold = st.slider("Binary threshold", 0, 255, 100)
    binary, cleaned, edges = segment(enhanced, threshold)
    c1,c2,c3 = st.columns(3)
    c1.image(binary, caption="Threshold segmentation", use_container_width=True)
    c2.image(cleaned, caption="Morphology: opening + closing", use_container_width=True)
    c3.image(edges, caption="Canny edge map", use_container_width=True)
    st.caption("Thresholding separates bright/dark regions. Morphology removes small noise and fills small gaps. Canny highlights boundaries.")

with tab5:
    st.subheader("Colour, texture-proxy and shape descriptors")
    feats = feature_summary(enhanced)
    st.dataframe(pd.DataFrame([feats]).T.rename(columns={0:"Value"}), use_container_width=True)
    gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
    fig, ax = plt.subplots(figsize=(8,3))
    ax.hist(gray.ravel(), bins=32, range=(0,256), color="#2878B5")
    ax.set_title("Enhanced image grayscale histogram")
    ax.set_xlabel("Intensity"); ax.set_ylabel("Pixel count")
    st.pyplot(fig)
    st.download_button("Download feature report CSV", pd.DataFrame([feats]).to_csv(index=False).encode(), file_name="image_features.csv", mime="text/csv")

st.sidebar.markdown("---")
st.sidebar.success("Application ready • OpenCV + NumPy + Streamlit")
