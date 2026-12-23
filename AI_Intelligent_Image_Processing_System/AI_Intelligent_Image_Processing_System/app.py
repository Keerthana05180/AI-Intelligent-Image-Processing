
import streamlit as st
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from io import BytesIO

# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AI Image Processing & Analysis",
    page_icon="🌌",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# PREMIUM DARK THEME WITH VISIBLE TEXT
# ============================================================

st.markdown("""
<style>

/* MAIN BACKGROUND */

.stApp {
    background: linear-gradient(
        135deg,
        #080d1c 0%,
        #11152b 50%,
        #1a1033 100%
    );
    color: #ffffff;
}

/* GENERAL TEXT COLOR */

html, body, [class*="css"] {
    color: #f1f5f9;
}

/* MAIN TITLES */

h1 {
    color: #ffffff !important;
    text-shadow: 0 0 15px #8b5cf6;
}

h2, h3, h4, h5 {
    color: #c4b5fd !important;
}

/* PARAGRAPHS */

p, span, label, li {
    color: #e2e8f0 !important;
}

/* DASHBOARD HEADER */

.main-title {
    font-size: 40px;
    font-weight: 800;
    text-align: center;
    color: #ffffff !important;
    text-shadow: 0 0 20px #8b5cf6;
}

.subtitle {
    text-align: center;
    font-size: 16px;
    color: #67e8f9 !important;
    margin-bottom: 30px;
}

/* SIDEBAR */

section[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #10162b,
        #1b1235
    );
    border-right: 1px solid #4c1d95;
}

section[data-testid="stSidebar"] * {
    color: #f1f5f9 !important;
}

/* METRIC CARDS */

div[data-testid="stMetric"] {
    background: linear-gradient(
        145deg,
        #171d38,
        #21163e
    );
    border: 1px solid #7c3aed;
    border-radius: 15px;
    padding: 20px;
    box-shadow: 0 0 15px rgba(139, 92, 246, 0.25);
}

/* METRIC LABELS */

div[data-testid="stMetricLabel"] {
    color: #67e8f9 !important;
    font-size: 16px !important;
    font-weight: bold !important;
}

div[data-testid="stMetricLabel"] p {
    color: #67e8f9 !important;
    font-size: 16px !important;
    font-weight: bold !important;
}

/* METRIC VALUES */

div[data-testid="stMetricValue"] {
    color: #ffffff !important;
    font-size: 30px !important;
    font-weight: bold !important;
}

div[data-testid="stMetricValue"] > div {
    color: #ffffff !important;
}

/* METRIC DELTA */

div[data-testid="stMetricDelta"] {
    color: #22d3ee !important;
}

/* TABS */

.stTabs [data-baseweb="tab-list"] {
    gap: 10px;
    background-color: #11162b;
    padding: 10px;
    border-radius: 12px;
}

/* TAB TEXT */

.stTabs [data-baseweb="tab"] {
    background-color: #1c2340;
    color: #ffffff !important;
    border-radius: 10px;
    padding: 12px 20px;
    border: 1px solid #4338ca;
}

/* TAB LABEL */

.stTabs [data-baseweb="tab"] p {
    color: #ffffff !important;
    font-weight: bold !important;
}

/* SELECTED TAB */

.stTabs [aria-selected="true"] {
    background: linear-gradient(
        90deg,
        #7c3aed,
        #4f46e5
    ) !important;
    color: #ffffff !important;
    border: 1px solid #c084fc !important;
}

/* SELECTED TAB TEXT */

.stTabs [aria-selected="true"] p {
    color: #ffffff !important;
}

/* BUTTONS */

.stButton > button {
    background: linear-gradient(
        90deg,
        #7c3aed,
        #4f46e5
    );
    color: #ffffff !important;
    border-radius: 10px;
    border: 1px solid #a78bfa;
    font-weight: bold;
}

.stButton > button p {
    color: #ffffff !important;
}

.stButton > button:hover {
    background: linear-gradient(
        90deg,
        #9333ea,
        #6366f1
    );
    box-shadow: 0 0 20px rgba(139, 92, 246, 0.5);
}

/* DOWNLOAD BUTTONS */

.stDownloadButton > button {
    background: linear-gradient(
        90deg,
        #0891b2,
        #4f46e5
    );
    color: #ffffff !important;
    border-radius: 10px;
    border: 1px solid #67e8f9;
}

.stDownloadButton > button p {
    color: #ffffff !important;
}

/* DATAFRAMES */

div[data-testid="stDataFrame"] {
    border: 1px solid #6d28d9;
    border-radius: 12px;
}

/* DATAFRAME TEXT */

div[data-testid="stDataFrame"] * {
    color: #ffffff !important;
}

/* INPUT LABELS */

.stSlider label,
.stCheckbox label,
.stFileUploader label {
    color: #67e8f9 !important;
    font-weight: bold !important;
}

/* IMAGE CAPTIONS */

.stImage p {
    color: #67e8f9 !important;
}

/* INFO BOX */

div[data-testid="stAlert"] {
    background-color: #171d38;
    border: 1px solid #7c3aed;
    border-radius: 12px;
}

div[data-testid="stAlert"] p {
    color: #ffffff !important;
}

/* IMAGE BORDER */

div[data-testid="stImage"] img {
    border-radius: 12px;
    border: 1px solid #4c1d95;
    box-shadow: 0 0 12px rgba(139, 92, 246, 0.15);
}

/* EXPANDER */

.streamlit-expanderHeader {
    background-color: #1c2340;
    color: #ffffff !important;
}

/* HORIZONTAL LINE */

hr {
    border-color: #4c1d95;
}

/* SELECTBOX AND INPUT */

input, textarea {
    background-color: #171d38 !important;
    color: #ffffff !important;
}

/* FILE UPLOADER */

section[data-testid="stFileUploaderDropzone"] {
    background-color: #171d38;
    border: 1px dashed #8b5cf6;
}

section[data-testid="stFileUploaderDropzone"] * {
    color: #ffffff !important;
}

/* MATPLOTLIB TEXT */

.stPlotlyChart, .stPyplot {
    color: #ffffff;
}

</style>
""", unsafe_allow_html=True)

# ============================================================
# HEADER
# ============================================================

st.markdown("""
<div class="main-title">
    🌌 AI-Based Intelligent Image Processing System
</div>

<div class="subtitle">
    Advanced Image Enhancement • Quality Analysis • Frequency Domain
    • Segmentation • AI Feature Analytics
</div>
""", unsafe_allow_html=True)

st.markdown("---")

# ============================================================
# IMAGE CONVERSION
# ============================================================

def pil_to_bgr(image):
    return cv2.cvtColor(
        np.array(image.convert("RGB")),
        cv2.COLOR_RGB2BGR
    )


def bgr_to_rgb(image):
    return cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )


# ============================================================
# IMAGE ENHANCEMENT
# ============================================================

def enhance_image(
    image,
    gamma=1.0,
    use_denoise=True,
    use_clahe=True,
    use_sharpen=True
):

    enhanced = image.copy()

    if use_denoise:
        enhanced = cv2.fastNlMeansDenoisingColored(
            enhanced,
            None,
            10,
            10,
            7,
            21
        )

    if gamma != 1.0:

        inv_gamma = 1.0 / gamma

        table = np.array([
            ((i / 255.0) ** inv_gamma) * 255
            for i in range(256)
        ]).astype("uint8")

        enhanced = cv2.LUT(
            enhanced,
            table
        )

    if use_clahe:

        lab = cv2.cvtColor(
            enhanced,
            cv2.COLOR_BGR2LAB
        )

        l, a, b = cv2.split(lab)

        clahe = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8)
        )

        cl = clahe.apply(l)

        merged = cv2.merge((cl, a, b))

        enhanced = cv2.cvtColor(
            merged,
            cv2.COLOR_LAB2BGR
        )

    if use_sharpen:

        kernel = np.array([
            [0, -1, 0],
            [-1, 5, -1],
            [0, -1, 0]
        ])

        enhanced = cv2.filter2D(
            enhanced,
            -1,
            kernel
        )

    return enhanced


# ============================================================
# IMAGE METRICS
# ============================================================

def metrics(image):

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    brightness = np.mean(gray)

    contrast = np.std(gray)

    sharpness = cv2.Laplacian(
        gray,
        cv2.CV_64F
    ).var()

    height, width = gray.shape

    return {
        "Brightness": round(float(brightness), 2),
        "Contrast": round(float(contrast), 2),
        "Sharpness": round(float(sharpness), 2),
        "Width": width,
        "Height": height,
        "Total Pixels": width * height
    }


# ============================================================
# FFT ANALYSIS
# ============================================================

def fft_spectrum(image):

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    f = np.fft.fft2(gray)

    fshift = np.fft.fftshift(f)

    magnitude = 20 * np.log(
        np.abs(fshift) + 1
    )

    return magnitude


# ============================================================
# SEGMENTATION
# ============================================================

def segment(image):

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    _, threshold = cv2.threshold(
        gray,
        127,
        255,
        cv2.THRESH_BINARY
    )

    kernel = np.ones(
        (5, 5),
        np.uint8
    )

    morphology = cv2.morphologyEx(
        threshold,
        cv2.MORPH_OPEN,
        kernel
    )

    edges = cv2.Canny(
        gray,
        100,
        200
    )

    return threshold, morphology, edges


# ============================================================
# FEATURE ANALYTICS
# ============================================================

def feature_summary(image):

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV
    )

    r_mean = np.mean(image[:, :, 2])

    g_mean = np.mean(image[:, :, 1])

    b_mean = np.mean(image[:, :, 0])

    saturation = np.mean(hsv[:, :, 1])

    entropy_hist = cv2.calcHist(
        [gray],
        [0],
        None,
        [256],
        [0, 256]
    )

    probabilities = entropy_hist / np.sum(entropy_hist)

    entropy = -np.sum(
        probabilities * np.log2(probabilities + 1e-10)
    )

    edges = cv2.Canny(
        gray,
        100,
        200
    )

    edge_pixels = np.sum(edges > 0)

    contours, _ = cv2.findContours(
        edges,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    largest_contour = 0

    if contours:
        largest_contour = max(
            cv2.contourArea(c)
            for c in contours
        )

    return {
        "Red Mean": round(float(r_mean), 2),
        "Green Mean": round(float(g_mean), 2),
        "Blue Mean": round(float(b_mean), 2),
        "Average Saturation": round(float(saturation), 2),
        "Image Entropy": round(float(entropy), 3),
        "Edge Pixels": int(edge_pixels),
        "Largest Contour Area": round(float(largest_contour), 2)
    }


# ============================================================
# IMAGE DOWNLOAD
# ============================================================

def image_download(image):

    rgb = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    pil_image = Image.fromarray(rgb)

    buffer = BytesIO()

    pil_image.save(
        buffer,
        format="PNG"
    )

    return buffer.getvalue()


# ============================================================
# PLOT STYLE
# ============================================================

def style_plot(fig, ax):

    fig.patch.set_facecolor("#11162b")

    ax.set_facecolor("#171d38")

    ax.tick_params(
        colors="#ffffff",
        labelsize=10
    )

    ax.xaxis.label.set_color("#67e8f9")

    ax.yaxis.label.set_color("#67e8f9")

    ax.title.set_color("#ffffff")

    for spine in ax.spines.values():
        spine.set_color("#8b5cf6")

    ax.grid(
        True,
        linestyle="--",
        alpha=0.20,
        color="#a78bfa"
    )


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.markdown("""
<h2 style="text-align:center;color:#c4b5fd;">
    ⚙️ Image Controls
</h2>
""", unsafe_allow_html=True)

st.sidebar.markdown("---")

uploaded_file = st.sidebar.file_uploader(
    "📂 Upload an Image",
    type=["jpg", "jpeg", "png", "bmp"]
)

st.sidebar.markdown("### 🎨 Enhancement Settings")

gamma = st.sidebar.slider(
    "Gamma Correction",
    0.5,
    2.5,
    1.0,
    0.1
)

use_denoise = st.sidebar.checkbox(
    "Noise Reduction",
    True
)

use_clahe = st.sidebar.checkbox(
    "Contrast Enhancement",
    True
)

use_sharpen = st.sidebar.checkbox(
    "Image Sharpening",
    True
)

st.sidebar.markdown("---")

st.sidebar.markdown("""
<div style="
    background:linear-gradient(135deg,#171d38,#21163e);
    border:1px solid #7c3aed;
    border-radius:12px;
    padding:15px;
    text-align:center;
">
    <h4 style="color:#c4b5fd;">🧠 AI Image Intelligence</h4>
    <p style="color:#67e8f9;font-size:13px;">
        Enhance, analyze and extract meaningful information from images.
    </p>
</div>
""", unsafe_allow_html=True)

# ============================================================
# NO IMAGE UPLOADED
# ============================================================

if uploaded_file is None:

    st.markdown("""
    <div style="
        background:linear-gradient(135deg,#171d38,#21163e);
        border:1px solid #7c3aed;
        border-radius:20px;
        padding:40px;
        text-align:center;
        box-shadow:0 0 25px rgba(139,92,246,0.15);
    ">
        <h1 style="color:#c4b5fd;">
            🖼️ Welcome to AI Image Processing
        </h1>

        <p style="color:#67e8f9;font-size:18px;">
            Upload an image from the sidebar to start intelligent image analysis.
        </p>

        <h3 style="color:#e9d5ff;">
            Available Features
        </h3>

        <p style="color:#ffffff;">
            ✨ Image Enhancement | 📊 Image Quality Analysis
        </p>

        <p style="color:#ffffff;">
            🌌 Frequency Analysis | 🔬 Segmentation & Edge Detection
        </p>

        <p style="color:#ffffff;">
            🧠 Feature Analytics | 📥 Image Download
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.info(
        "Please upload a JPG, JPEG, PNG or BMP image using the sidebar."
    )

    st.stop()


# ============================================================
# PROCESS IMAGE
# ============================================================

image = Image.open(
    uploaded_file
).convert("RGB")

original = pil_to_bgr(image)

enhanced = enhance_image(
    original,
    gamma,
    use_denoise,
    use_clahe,
    use_sharpen
)

original_rgb = bgr_to_rgb(original)

enhanced_rgb = bgr_to_rgb(enhanced)

original_metrics = metrics(original)

enhanced_metrics = metrics(enhanced)

feature_data = feature_summary(enhanced)

# ============================================================
# IMAGE OVERVIEW
# ============================================================

st.markdown("## 📌 Image Overview")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Image Width",
        f"{original_metrics['Width']} px"
    )

with col2:
    st.metric(
        "Image Height",
        f"{original_metrics['Height']} px"
    )

with col3:
    st.metric(
        "Brightness",
        original_metrics["Brightness"]
    )

with col4:
    st.metric(
        "Contrast",
        original_metrics["Contrast"]
    )

st.markdown("---")

# ============================================================
# TABS
# ============================================================

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "✨ Enhancement",
    "📊 Image Quality",
    "🌌 Frequency Analysis",
    "🔬 Segmentation & Edges",
    "🧠 Feature Analytics"
])

# ============================================================
# TAB 1
# ============================================================

with tab1:

    st.markdown("## ✨ Intelligent Image Enhancement")

    st.markdown(
        "Compare the original image with the enhanced output."
    )

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("### 🖼️ Original Image")

        st.image(
            original_rgb,
            use_container_width=True
        )

    with col2:

        st.markdown("### 💎 Enhanced Image")

        st.image(
            enhanced_rgb,
            use_container_width=True
        )

    st.markdown("---")

    st.markdown("### 📈 Enhancement Performance")

    c1, c2, c3 = st.columns(3)

    with c1:

        st.metric(
            "Brightness",
            enhanced_metrics["Brightness"],
            delta=round(
                enhanced_metrics["Brightness"]
                - original_metrics["Brightness"],
                2
            )
        )

    with c2:

        st.metric(
            "Contrast",
            enhanced_metrics["Contrast"],
            delta=round(
                enhanced_metrics["Contrast"]
                - original_metrics["Contrast"],
                2
            )
        )

    with c3:

        st.metric(
            "Sharpness",
            enhanced_metrics["Sharpness"],
            delta=round(
                enhanced_metrics["Sharpness"]
                - original_metrics["Sharpness"],
                2
            )
        )

    st.markdown("---")

    st.download_button(
        label="📥 Download Enhanced Image",
        data=image_download(enhanced),
        file_name="enhanced_image.png",
        mime="image/png"
    )

# ============================================================
# TAB 2
# ============================================================

with tab2:

    st.markdown("## 📊 Image Quality Analysis")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("### 📋 Original Image Metrics")

        st.dataframe(
            pd.DataFrame(
                original_metrics.items(),
                columns=["Metric", "Value"]
            ),
            use_container_width=True,
            hide_index=True
        )

    with col2:

        st.markdown("### 📋 Enhanced Image Metrics")

        st.dataframe(
            pd.DataFrame(
                enhanced_metrics.items(),
                columns=["Metric", "Value"]
            ),
            use_container_width=True,
            hide_index=True
        )

    st.markdown("---")

    st.markdown("### 🌈 Grayscale Intensity Histogram")

    gray_original = cv2.cvtColor(
        original,
        cv2.COLOR_BGR2GRAY
    )

    gray_enhanced = cv2.cvtColor(
        enhanced,
        cv2.COLOR_BGR2GRAY
    )

    fig, ax = plt.subplots(
        figsize=(12, 5)
    )

    ax.hist(
        gray_original.ravel(),
        bins=256,
        range=(0, 256),
        color="#8b5cf6",
        alpha=0.65,
        label="Original Image",
        edgecolor="#11162b",
        linewidth=0.15
    )

    ax.hist(
        gray_enhanced.ravel(),
        bins=256,
        range=(0, 256),
        color="#22d3ee",
        alpha=0.65,
        label="Enhanced Image",
        edgecolor="#11162b",
        linewidth=0.15
    )

    ax.set_title(
        "Original vs Enhanced Intensity Distribution",
        fontsize=15
    )

    ax.set_xlabel("Pixel Intensity")

    ax.set_ylabel("Pixel Frequency")

    ax.legend(
        facecolor="#171d38",
        edgecolor="#6d28d9",
        labelcolor="#ffffff"
    )

    style_plot(fig, ax)

    st.pyplot(fig)

    plt.close(fig)

# ============================================================
# TAB 3
# ============================================================

with tab3:

    st.markdown("## 🌌 Frequency Domain Analysis")

    st.markdown(
        "Fourier Transform helps analyze image frequency components."
    )

    spectrum = fft_spectrum(original)

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("### 🖼️ Original Image")

        st.image(
            original_rgb,
            use_container_width=True
        )

    with col2:

        st.markdown("### 🌌 Fourier Spectrum")

        fig, ax = plt.subplots(
            figsize=(6, 5)
        )

        ax.imshow(
            spectrum,
            cmap="magma"
        )

        ax.set_title(
            "2D Fourier Transform",
            fontsize=15
        )

        ax.set_xlabel("Frequency X")

        ax.set_ylabel("Frequency Y")

        style_plot(fig, ax)

        st.pyplot(fig)

        plt.close(fig)

    st.markdown("---")

    st.markdown("### 🔍 Frequency Filtering")

    gray = cv2.cvtColor(
        original,
        cv2.COLOR_BGR2GRAY
    )

    f = np.fft.fft2(gray)

    fshift = np.fft.fftshift(f)

    rows, cols = gray.shape

    crow, ccol = rows // 2, cols // 2

    mask = np.zeros(
        (rows, cols),
        np.uint8
    )

    radius = min(rows, cols) // 8

    cv2.circle(
        mask,
        (ccol, crow),
        radius,
        1,
        -1
    )

    filtered = fshift * mask

    inverse = np.fft.ifft2(
        np.fft.ifftshift(filtered)
    )

    inverse = np.abs(inverse)

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("### 🔵 Low Frequency Filter")

        fig, ax = plt.subplots(
            figsize=(6, 5)
        )

        ax.imshow(
            mask,
            cmap="cool"
        )

        ax.set_title(
            "Low Frequency Mask"
        )

        style_plot(fig, ax)

        st.pyplot(fig)

        plt.close(fig)

    with col2:

        st.markdown("### 💜 Filtered Image")

        fig, ax = plt.subplots(
            figsize=(6, 5)
        )

        ax.imshow(
            inverse,
            cmap="gray"
        )

        ax.set_title(
            "Low-Pass Filtered Image"
        )

        style_plot(fig, ax)

        st.pyplot(fig)

        plt.close(fig)

# ============================================================
# TAB 4
# ============================================================

with tab4:

    st.markdown("## 🔬 Image Segmentation & Edge Detection")

    threshold, morphology, edges = segment(original)

    col1, col2, col3 = st.columns(3)

    with col1:

        st.markdown("### ⚫ Threshold Segmentation")

        st.image(
            threshold,
            use_container_width=True
        )

    with col2:

        st.markdown("### 🧹 Morphological Processing")

        st.image(
            morphology,
            use_container_width=True
        )

    with col3:

        st.markdown("### ✨ Canny Edge Detection")

        st.image(
            edges,
            use_container_width=True
        )

    st.markdown("---")

    edge_percentage = (
        np.sum(edges > 0) / edges.size
    ) * 100

    c1, c2, c3 = st.columns(3)

    with c1:

        st.metric(
            "Edge Pixels",
            int(np.sum(edges > 0))
        )

    with c2:

        st.metric(
            "Total Pixels",
            edges.size
        )

    with c3:

        st.metric(
            "Edge Percentage",
            f"{edge_percentage:.2f}%"
        )

# ============================================================
# TAB 5
# ============================================================

with tab5:

    st.markdown("## 🧠 Image Feature Analytics")

    st.markdown(
        "Extract numerical features from the enhanced image."
    )

    feature_df = pd.DataFrame(
        feature_data.items(),
        columns=["Feature", "Value"]
    )

    st.dataframe(
        feature_df,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("---")

    st.markdown("### 🎨 RGB Color Distribution")

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    colors = [
        "#ef4444",
        "#22c55e",
        "#3b82f6"
    ]

    rgb_values = [
        feature_data["Red Mean"],
        feature_data["Green Mean"],
        feature_data["Blue Mean"]
    ]

    rgb_labels = [
        "Red",
        "Green",
        "Blue"
    ]

    bars = ax.bar(
        rgb_labels,
        rgb_values,
        color=colors,
        edgecolor="#c4b5fd",
        linewidth=1.5,
        width=0.55
    )

    ax.set_title(
        "Average RGB Channel Intensity",
        fontsize=15
    )

    ax.set_xlabel("Color Channels")

    ax.set_ylabel("Average Intensity")

    ax.set_ylim(0, 255)

    for bar in bars:

        height = bar.get_height()

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + 5,
            f"{height:.2f}",
            ha="center",
            color="#ffffff",
            fontsize=11,
            fontweight="bold"
        )

    style_plot(fig, ax)

    st.pyplot(fig)

    plt.close(fig)

    st.markdown("---")

    st.markdown("### 📊 Feature Summary")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Image Entropy",
            feature_data["Image Entropy"]
        )

    with col2:

        st.metric(
            "Average Saturation",
            feature_data["Average Saturation"]
        )

    with col3:

        st.metric(
            "Largest Contour Area",
            feature_data["Largest Contour Area"]
        )

    st.markdown("---")

    st.download_button(
        label="📥 Download Feature Analytics CSV",
        data=feature_df.to_csv(index=False).encode("utf-8"),
        file_name="image_feature_analytics.csv",
        mime="text/csv"
    )

# ============================================================
# FOOTER
# ============================================================

st.markdown("---")

st.markdown("""
<div style="
    background:linear-gradient(90deg,#171d38,#21163e);
    border:1px solid #6d28d9;
    border-radius:12px;
    padding:18px;
    text-align:center;
">
    <h4 style="color:#c4b5fd;">
        🌌 AI-Based Intelligent Image Processing & Analysis System
    </h4>

    <p style="color:#67e8f9;">
        Image Enhancement | Quality Analysis | Frequency Analysis |
        Segmentation | Feature Extraction
    </p>

    <p style="color:#94a3b8;font-size:12px;">
        Powered by Python • OpenCV • NumPy • Matplotlib • Streamlit
    </p>
</div>
""", unsafe_allow_html=True)
