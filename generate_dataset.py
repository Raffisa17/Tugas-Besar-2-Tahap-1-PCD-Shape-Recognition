import cv2
import numpy as np
import pandas as pd
import streamlit as st
from pathlib import Path


# ==========================================
# APP CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Shape Recognition",
    page_icon="🔷",
    layout="wide",
    initial_sidebar_state="collapsed"
)

BASE_DIR = Path(__file__).parent
DATASET_DIR = BASE_DIR / "dataset"
OUTPUT_DIR = BASE_DIR / "output"

OUTPUT_DIR.mkdir(exist_ok=True)

SHAPES = [
    "lingkaran",
    "segitiga",
    "kotak",
    "bintang",
    "segilima"
]

COLORS = [
    "#5268CF",
    "#56A6A0",
    "#F3B96B",
    "#9B81D4",
    "#8CAEDB"
]

FEATURE_COLUMNS = [
    "Object", "Shape", "Vertices", "Area",
    "Perimeter", "Aspect Ratio",
    "Circularity", "Solidity"
]


# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #F2F4F8;
}

.block-container {
    max-width: 1500px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}

header[data-testid="stHeader"] {
    background: transparent;
}

#MainMenu, footer {
    visibility: hidden;
}

/* TOP NAVBAR */

.navbar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    background: #FFFFFF;
    padding: 18px 24px;
    border-radius: 14px;
    margin-bottom: 5px;
    box-shadow: 0 3px 12px rgba(36,55,108,0.04);
}

.brand {
    display: flex;
    align-items: center;
    gap: 12px;
    font-size: 23px;
    font-weight: 750;
    color: #19253B;
}

.brand-icon {
    width: 34px;
    height: 34px;
}

.nav-subtitle {
    color: #64748B;
    font-size: 14px;
    font-weight: 500;
}

/* HERO BANNER */

.hero {
    position: relative;
    display: flex;
    justify-content: space-between;
    align-items: center;
    overflow: hidden;
    background: linear-gradient(
        110deg, #24376C, #5268CF
    );
    padding: 30px 35px;
    border-radius: 20px;
    margin-bottom: 8px;
}

.hero-eyebrow {
    font-size: 11px;
    letter-spacing: 2px;
    color: #D4DCFF;
    font-weight: 600;
}

.hero-title {
    color: white;
    font-size: 37px;
    line-height: 1.2;
    font-weight: 750;
    margin: 10px 0;
}

.hero-description {
    color: #D4DCFF;
    font-size: 15px;
}

.hero-art {
    width: 210px;
    flex-shrink: 0;
    opacity: 0.85;
}

/* STREAMLIT COMPONENTS */

div[data-testid="stVerticalBlockBorderWrapper"] {
    background: #FFFFFF;
    border-radius: 16px;
}

div[data-testid="stMetric"] {
    background: white;
    padding: 16px;
    border-radius: 14px;
}

div[data-testid="stImage"] img {
    border-radius: 10px;
}

div[data-testid="stButton"] button,
div[data-testid="stDownloadButton"] button {
    border-radius: 10px;
    font-weight: 600;
    min-height: 42px;
}

div[data-testid="stSegmentedControl"] button {
    border-radius: 9px;
    font-weight: 500;
    min-height: 42px;
}

div[data-testid="stExpander"] {
    background: #FFFFFF;
    border-radius: 12px;
}

h2, h3 {
    color: #24334C;
}

/* DONUT CHART */

.donut-layout {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 22px;
    flex-wrap: wrap;
    padding: 14px 0;
}

.donut {
    width: 145px;
    height: 145px;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
}

.donut-center {
    width: 111px;
    height: 111px;
    border-radius: 50%;
    background: white;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
}

.donut-number {
    font-size: 34px;
    font-weight: 750;
    color: #24334C;
    line-height: 1.1;
}

.donut-caption {
    color: #94A3B8;
    font-size: 10px;
    letter-spacing: 1px;
}

.legend-item {
    display: flex;
    align-items: center;
    gap: 9px;
    font-size: 13px;
    color: #64748B;
    padding: 5px 0;
}

.legend-dot {
    width: 9px;
    height: 9px;
    border-radius: 50%;
}

.legend-number {
    margin-left: auto;
    padding-left: 15px;
    font-weight: 650;
    color: #24334C;
}

/* RECOGNITION SUMMARY */

.recognition-box {
    background: #EDF8F2;
    border-radius: 12px;
    padding: 14px 16px;
    margin-top: 10px;
    display: flex;
    justify-content: space-between;
    align-items: center;
}

.recognition-label {
    color: #16834C;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 1px;
}

.recognition-value {
    color: #16834C;
    font-size: 25px;
    font-weight: 750;
}

/* FEATURE SUMMARY */

.feature-strip {
    color: #64748B;
    font-size: 13px;
    padding: 5px 0;
}

/* FOOTER */

.app-footer {
    text-align: center;
    font-size: 12px;
    color: #94A3B8;
    padding: 20px 0 5px;
}

@media (max-width: 700px) {
    .hero-art {
        display: none;
    }

    .hero-title {
        font-size: 28px;
    }

    .brand {
        font-size: 18px;
    }

    .nav-subtitle {
        font-size: 10px;
    }
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 1. PREPROCESSING
# ==========================================

def preprocessing(img, threshold):

    gray = cv2.cvtColor(
        img, cv2.COLOR_BGR2GRAY
    )

    _, binary = cv2.threshold(
        gray,
        threshold,
        255,
        cv2.THRESH_BINARY
    )

    return gray, binary


# ==========================================
# 2. CONTOUR DETECTION
# ==========================================

def contour_detection(binary, min_area):

    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    contours = [
        contour for contour in contours
        if cv2.contourArea(contour) >= min_area
    ]

    return contours


# ==========================================
# 3. FEATURE EXTRACTION
# ==========================================

def feature_extraction(contour, epsilon):

    area = cv2.contourArea(contour)

    perimeter = cv2.arcLength(
        contour, True
    )

    # Vertices
    approx = cv2.approxPolyDP(
        contour,
        epsilon * perimeter,
        True
    )

    vertices = len(approx)

    # Aspect Ratio
    rect = cv2.minAreaRect(contour)
    w, h = rect[1]

    aspect_ratio = (
        max(w, h) / min(w, h)
        if min(w, h) > 0 else 0
    )

    # Circularity
    circularity = (
        4 * np.pi * area / perimeter**2
        if perimeter > 0 else 0
    )

    # Solidity
    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)

    solidity = (
        area / hull_area
        if hull_area > 0 else 0
    )

    return (
        vertices,
        area,
        perimeter,
        aspect_ratio,
        circularity,
        solidity,
        approx
    )


# ==========================================
# 4. SHAPE CLASSIFICATION
# ==========================================

def shape_classification(
    vertices, ar, circularity, solidity
):

    if vertices == 3 and solidity >= 0.90:
        return "Segitiga"

    elif vertices == 4 and solidity >= 0.90:
        return "Kotak"

    elif vertices == 5 and solidity >= 0.90:
        return "Segilima"

    elif 8 <= vertices <= 12 and solidity < 0.80:
        return "Bintang"

    elif (
        vertices >= 6
        and circularity >= 0.82
        and 1 <= ar <= 1.20
        and solidity >= 0.90
    ):
        return "Lingkaran"

    else:
        return "Tidak Dikenal"


# ==========================================
# 5. SHAPE COUNTING
# ==========================================

def shape_counting(counts, shape):

    shape = shape.lower()

    if shape in counts:
        counts[shape] += 1

    return counts


# ==========================================
# 6. SHAPE RECOGNITION PIPELINE
# ==========================================

def shape_recognition(
    img, threshold, epsilon, min_area
):

    gray, binary = preprocessing(
        img, threshold
    )

    contours = contour_detection(
        binary, min_area
    )

    contour_img = img.copy()
    feature_img = img.copy()
    result = img.copy()

    counts = {
        shape: 0 for shape in SHAPES
    }

    features = []

    # Menampilkan seluruh kontur
    cv2.drawContours(
        contour_img,
        contours,
        -1,
        (0, 255, 0),
        2
    )

    for i, contour in enumerate(contours):

        # Feature Extraction
        v, a, p, ar, c, s, approx = (
            feature_extraction(contour, epsilon)
        )

        # Classification
        shape = shape_classification(
            v, ar, c, s
        )

        # Counting
        counts = shape_counting(
            counts, shape
        )

        # Menyimpan fitur objek
        features.append({
            "Object": i + 1,
            "Shape": shape,
            "Vertices": v,
            "Area": round(a, 2),
            "Perimeter": round(p, 2),
            "Aspect Ratio": round(ar, 3),
            "Circularity": round(c, 3),
            "Solidity": round(s, 3)
        })

        x, y, w, h = cv2.boundingRect(
            contour
        )

        # Visualisasi pendekatan poligon
        cv2.drawContours(
            feature_img,
            [approx],
            -1,
            (255, 150, 0),
            2
        )

        # Menampilkan titik sudut
        for point in approx:

            px, py = point[0]

            cv2.circle(
                feature_img,
                (int(px), int(py)),
                4,
                (0, 0, 255),
                -1
            )

        cv2.putText(
            feature_img,
            f"#{i + 1} | V={v}",
            (x, max(y - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 150, 0),
            2
        )

        # Warna kontur hasil klasifikasi
        color = (0, 255, 0)

        if shape == "Tidak Dikenal":
            color = (0, 165, 255)

        cv2.drawContours(
            result,
            [contour],
            -1,
            color,
            2
        )

        # Memberikan label bentuk
        cv2.putText(
            result,
            shape,
            (x, max(y - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2
        )

    df = pd.DataFrame(
        features,
        columns=FEATURE_COLUMNS
    )

    return {
        "gray": gray,
        "binary": binary,
        "contour": contour_img,
        "feature": feature_img,
        "result": result,
        "counts": counts,
        "features": df,
        "total": len(contours)
    }


# ==========================================
# UI HELPER: IMAGE PANEL
# ==========================================

def image_panel(title, image):

    st.markdown(f"**{title}**")

    if len(image.shape) == 3:

        st.image(
            image,
            channels="BGR",
            width="stretch"
        )

    else:

        st.image(
            image,
            width="stretch"
        )


# ==========================================
# UI HELPER: DONUT CHART
# ==========================================

def donut_chart(counts, unknown):

    values = list(counts.values())
    labels = [
        name.capitalize()
        for name in counts
    ]

    colors = COLORS.copy()

    if unknown > 0:

        values.append(unknown)
        labels.append("Unknown")
        colors.append("#CBD5E1")

    total = sum(values)

    segments = []
    position = 0

    if total > 0:

        for value, color in zip(
            values, colors
        ):

            percentage = value / total * 100

            if value > 0:

                segments.append(
                    f"{color} {position}% "
                    f"{position + percentage}%"
                )

            position += percentage

        gradient = (
            "conic-gradient("
            + ", ".join(segments)
            + ")"
        )

    else:

        gradient = "#E2E8F0"

    legend = ""

    for name, value, color in zip(
        labels, values, colors
    ):

        legend += f"""
<div class="legend-item">
    <span class="legend-dot"
          style="background:{color};"></span>
    <span>{name}</span>
    <span class="legend-number">{value}</span>
</div>
"""

    st.markdown(f"""
<div class="donut-layout">
    <div class="donut"
         style="background:{gradient};">
        <div class="donut-center">
            <div class="donut-number">{total}</div>
            <div class="donut-caption">OBJECTS</div>
        </div>
    </div>
    <div>{legend}</div>
</div>
""", unsafe_allow_html=True)


# ==========================================
# UI HELPER: FEATURE TABLE
# ==========================================

def feature_table(df):

    st.dataframe(
        df,
        hide_index=True,
        width="stretch",
        column_config={
            "Area": st.column_config.NumberColumn(
                format="%.2f"
            ),
            "Perimeter": st.column_config.NumberColumn(
                format="%.2f"
            ),
            "Aspect Ratio": st.column_config.NumberColumn(
                format="%.3f"
            ),
            "Circularity": st.column_config.NumberColumn(
                format="%.3f"
            ),
            "Solidity": st.column_config.NumberColumn(
                format="%.3f"
            )
        }
    )


# ==========================================
# TOP NAVIGATION HEADER
# ==========================================

st.markdown("""
<div class="navbar">

    <div class="brand">

        <svg class="brand-icon"
             viewBox="0 0 40 40"
             fill="none"
             stroke="#5268CF"
             stroke-width="2.5">

            <polygon points="18,5 33,32 3,32"/>
            <circle cx="25" cy="17" r="11"/>

        </svg>

        <span>Shape Recognition</span>

    </div>

    <div class="nav-subtitle">
        Digital Image Processing
    </div>

</div>
""", unsafe_allow_html=True)


# ==========================================
# HERO BANNER
# ==========================================

st.markdown("""
<div class="hero">

    <div>

        <div class="hero-eyebrow">
            GEOMETRIC FEATURE EXTRACTION
        </div>

        <div class="hero-title">
            From pixels to patterns.
        </div>

        <div class="hero-description">
            An interactive geometric recognition system.
        </div>

    </div>

    <svg class="hero-art"
         viewBox="0 0 210 120"
         fill="none"
         stroke="#B5C3FF"
         stroke-width="1.8">

        <circle cx="55" cy="60" r="36"/>

        <rect x="78" y="25"
              width="70" height="70"
              rx="5"
              transform="rotate(25 113 60)"/>

        <polygon points="151,15 197,99 105,99"
                 stroke="#FFFFFF"/>

        <circle cx="55" cy="24" r="3"
                fill="#FFFFFF"/>

        <circle cx="151" cy="15" r="3"
                fill="#FFFFFF"/>

    </svg>

</div>
""", unsafe_allow_html=True)


# ==========================================
# SIX INTERACTIVE NAVIGATION STAGES
# ==========================================

stages = [
    "01 Input Image",
    "02 Preprocessing",
    "03 Contours",
    "04 Features",
    "05 Classification",
    "06 Results"
]

stage = st.segmented_control(
    "Processing Stages",
    options=stages,
    default=stages[5],
    key="active_stage",
    label_visibility="collapsed",
    width="stretch"
)

if stage is None:
    stage = stages[5]


# ==========================================
# GLOBAL INPUT CONTROLS
# ==========================================

with st.container(border=True):

    source_col, file_col = st.columns([1, 3])

    with source_col:

        source = st.radio(
            "Input Source",
            ["Dataset", "Upload Image"],
            horizontal=True
        )

    img = None
    filename = ""

    with file_col:

        if source == "Dataset":

            files = sorted([
                p for p in DATASET_DIR.glob("*")
                if p.suffix.lower() in [
                    ".png", ".jpg",
                    ".jpeg", ".bmp"
                ]
            ])

            if files:

                selected = st.selectbox(
                    "Select Dataset",
                    files,
                    format_func=lambda p: p.name
                )

                filename = selected.name

                img = cv2.imread(
                    str(selected)
                )

            else:

                st.warning(
                    "Dataset folder is empty."
                )

        else:

            uploaded = st.file_uploader(
                "Upload Binary Image",
                type=[
                    "png", "jpg",
                    "jpeg", "bmp"
                ]
            )

            if uploaded is not None:

                filename = uploaded.name

                data = np.frombuffer(
                    uploaded.getvalue(),
                    np.uint8
                )

                img = cv2.imdecode(
                    data,
                    cv2.IMREAD_COLOR
                )

                if img is None:
                    st.error(
                        "Unable to read the image."
                    )


# ==========================================
# ALGORITHM SETTINGS
# ==========================================

with st.expander("Algorithm Settings"):

    col1, col2, col3 = st.columns(3)

    with col1:

        threshold = st.slider(
            "Threshold",
            0, 254, 127
        )

    with col2:

        epsilon_percent = st.slider(
            "Polygon Epsilon (%)",
            0.5, 5.0, 2.0, 0.5
        )

        epsilon = epsilon_percent / 100

    with col3:

        min_area = st.slider(
            "Minimum Area (px²)",
            0, 1000, 100, 10
        )

    st.caption(
        "Adjust the parameters to explore "
        "their effects on shape recognition."
    )


# ==========================================
# PROCESS INPUT IMAGE
# ==========================================

if img is None:

    st.info(
        "Select a dataset or upload an image "
        "to begin the analysis."
    )

    st.stop()


data = shape_recognition(
    img,
    threshold,
    epsilon,
    min_area
)

counts = data["counts"]
df = data["features"]

total = data["total"]
recognized = sum(counts.values())
unknown = total - recognized

output = "; ".join(
    f"{shape}={count}"
    for shape, count in counts.items()
)

final_output = (
    f"Hasil Deteksi Bentuk: {output}"
)


# ==========================================
# PAGE 01 - INPUT IMAGE
# ==========================================

if stage == stages[0]:

    st.subheader("Input Image")

    st.caption(
        "Select an image to start "
        "the recognition process."
    )

    left, right = st.columns([2, 1])

    with left:

        with st.container(border=True):

            image_panel(
                "Original Image",
                img
            )

    with right:

        with st.container(border=True):

            st.markdown("### Image Information")

            st.write("**File:**", filename)

            st.write(
                "**Resolution:**",
                f"{img.shape[1]} × {img.shape[0]} px"
            )

            st.write(
                "**Channels:**",
                img.shape[2]
            )

            st.write(
                "**Data Type:**",
                str(img.dtype)
            )

            st.divider()

            st.markdown("**Input Requirements**")

            st.markdown("""
            - Black background
            - White foreground
            - Non-overlapping objects
            - PNG, JPG or BMP format
            """)


# ==========================================
# PAGE 02 - PREPROCESSING
# ==========================================

elif stage == stages[1]:

    st.subheader("Image Preprocessing")

    st.caption(
        "Convert the original image into "
        "a binary representation."
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        with st.container(border=True):

            image_panel(
                "01 — Original Image",
                img
            )

    with col2:

        with st.container(border=True):

            image_panel(
                "02 — Grayscale Image",
                data["gray"]
            )

    with col3:

        with st.container(border=True):

            image_panel(
                "03 — Binary Image",
                data["binary"]
            )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Threshold",
        threshold
    )

    col2.metric(
        "White Pixels",
        int(np.count_nonzero(
            data["binary"] == 255
        ))
    )

    col3.metric(
        "Black Pixels",
        int(np.count_nonzero(
            data["binary"] == 0
        ))
    )

    with st.container(border=True):

        st.markdown("### Thresholding Method")

        st.latex(
            r"g(x,y)=\begin{cases}"
            r"255,&f(x,y)>T\\"
            r"0,&f(x,y)\leq T"
            r"\end{cases}"
        )

        st.write(
            "Pixel values:",
            np.unique(
                data["binary"]
            ).tolist()
        )


# ==========================================
# PAGE 03 - CONTOUR DETECTION
# ==========================================

elif stage == stages[2]:

    st.subheader("Contour Detection")

    st.caption(
        "Extract the outer boundaries "
        "of individual objects."
    )

    left, right = st.columns(2)

    with left:

        with st.container(border=True):

            image_panel(
                "Binary Image",
                data["binary"]
            )

    with right:

        with st.container(border=True):

            image_panel(
                "Detected Contours",
                data["contour"]
            )

    col1, col2 = st.columns(2)

    col1.metric(
        "Detected Contours",
        total
    )

    col2.metric(
        "Minimum Area",
        f"{min_area} px²"
    )

    with st.container(border=True):

        st.markdown("### Contour Method")

        st.code("""
cv2.findContours(
    binary,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)
""", language="python")

        st.caption(
            "Green lines represent the "
            "outer boundaries of detected objects."
        )


# ==========================================
# PAGE 04 - FEATURE EXTRACTION
# ==========================================

elif stage == stages[3]:

    st.subheader("Geometric Feature Extraction")

    st.caption(
        "Analyze geometric characteristics "
        "of each detected object."
    )

    left, right = st.columns([1, 1])

    with left:

        with st.container(border=True):

            image_panel(
                "Polygon Approximation",
                data["feature"]
            )

            st.caption(
                "Blue lines: approximated polygon | "
                "Red dots: vertices"
            )

    with right:

        with st.container(border=True):

            st.markdown("### Shape Descriptors")

            st.markdown("**Aspect Ratio**")

            st.latex(
                r"AR=\frac{\max(w,h)}{\min(w,h)}"
            )

            st.markdown("**Circularity**")

            st.latex(
                r"C=\frac{4\pi A}{P^2}"
            )

            st.markdown("**Solidity**")

            st.latex(
                r"S=\frac{A_{contour}}{A_{hull}}"
            )

    with st.container(border=True):

        st.markdown("### Extracted Features")

        feature_table(df)


# ==========================================
# PAGE 05 - SHAPE CLASSIFICATION
# ==========================================

elif stage == stages[4]:

    st.subheader("Shape Classification")

    st.caption(
        "Identify shapes using rule-based "
        "geometric classification."
    )

    left, right = st.columns([1, 1])

    with left:

        with st.container(border=True):

            image_panel(
                "Recognized Shapes",
                data["result"]
            )

            st.caption(
                "Green: recognized | Orange: unknown"
            )

    with right:

        with st.container(border=True):

            st.markdown("### Classification Rules")

            rules = pd.DataFrame({
                "Shape": [
                    "Segitiga",
                    "Kotak",
                    "Segilima",
                    "Bintang",
                    "Lingkaran"
                ],
                "Vertices": [
                    "3",
                    "4",
                    "5",
                    "8–12",
                    "≥ 6"
                ],
                "Condition": [
                    "S ≥ 0.90",
                    "S ≥ 0.90",
                    "S ≥ 0.90",
                    "S < 0.80",
                    "C ≥ 0.82, AR ≤ 1.20, S ≥ 0.90"
                ]
            })

            st.dataframe(
                rules,
                hide_index=True,
                width="stretch"
            )

            st.caption(
                "C = Circularity | "
                "AR = Aspect Ratio | "
                "S = Solidity"
            )

    with st.container(border=True):

        st.markdown(
            "### Classification Results"
        )

        feature_table(df)


# ==========================================
# PAGE 06 - FINAL RESULTS
# ==========================================

elif stage == stages[5]:

    st.subheader("Recognition Results")

    st.caption(
        f"{filename} | "
        f"{img.shape[1]} × {img.shape[0]} pixels"
    )

    # Bento layout
    visual_col, chart_col = st.columns([2.2, 1])

    # Visual Analysis
    with visual_col:

        with st.container(border=True):

            st.markdown("### Visual Analysis")

            col1, col2 = st.columns(2)

            with col1:

                image_panel(
                    "Original Image",
                    img
                )

            with col2:

                image_panel(
                    "Recognized Shapes",
                    data["result"]
                )

            st.caption(
                "Green contours indicate "
                "recognized shapes."
            )

    # Shape Distribution
    with chart_col:

        with st.container(border=True):

            st.markdown("### Shape Distribution")

            donut_chart(
                counts,
                unknown
            )

            st.markdown(f"""
<div class="recognition-box">
    <div>
        <div class="recognition-label">
            RECOGNIZED
        </div>
        <div style="color:#16834C;font-size:13px;">
            {recognized} of {total} objects
        </div>
    </div>
    <div class="recognition-value">
        {recognized}/{total}
    </div>
</div>
""", unsafe_allow_html=True)

    # Shape Counting Cards
    st.markdown("### Shape Counting")

    icons = [
        "○",
        "△",
        "□",
        "☆",
        "⬠"
    ]

    cols = st.columns(5)

    for col, (shape, count), icon in zip(
        cols,
        counts.items(),
        icons
    ):

        with col:

            st.metric(
                f"{icon} {shape.capitalize()}",
                count,
                border=True
            )

    # Geometric Feature Summary
    with st.container(border=True):

        col1, col2 = st.columns([4, 1])

        with col1:

            st.markdown(
                "**Geometric Features**"
            )

            st.caption(
                "Vertices · Area · Perimeter · "
                "Aspect Ratio · Circularity · Solidity"
            )

        with col2:

            def open_features():
                st.session_state.active_stage = (
                    stages[3]
                )

            st.button(
                "View Details →",
                on_click=open_features,
                width="stretch"
            )

    # Terminal Output
    with st.container(border=True):

        st.markdown("### Detection Output")

        st.code(
            final_output,
            language="text"
        )

        if unknown > 0:

            st.warning(
                f"{unknown} objects could "
                "not be classified."
            )

        elif total == 0:

            st.warning(
                "No objects detected."
            )

        else:

            st.success(
                "All processed contours "
                "have been classified."
            )

    # Export Result
    with st.container(border=True):

        st.markdown("### Export Results")

        st.caption(
            "Download the recognition result "
            "and extracted geometric features."
        )

        _, encoded = cv2.imencode(
            ".png",
            data["result"]
        )

        stem = Path(filename).stem

        csv_data = df.to_csv(
            index=False
        ).encode("utf-8")

        col1, col2, col3 = st.columns(3)

        with col1:

            st.download_button(
                "Download Image",
                data=encoded.tobytes(),
                file_name=f"{stem}_hasil.png",
                mime="image/png",
                width="stretch"
            )

        with col2:

            st.download_button(
                "Download CSV",
                data=csv_data,
                file_name=f"{stem}_features.csv",
                mime="text/csv",
                width="stretch"
            )

        with col3:

            if st.button(
                "Save to Folder",
                type="primary",
                width="stretch"
            ):

                saved = cv2.imwrite(
                    str(
                        OUTPUT_DIR /
                        f"{stem}_hasil.png"
                    ),
                    data["result"]
                )

                if saved:

                    df.to_csv(
                        OUTPUT_DIR /
                        f"{stem}_features.csv",
                        index=False
                    )

                    st.success(
                        "Results saved to output folder."
                    )

                else:

                    st.error(
                        "Failed to save the image."
                    )


# ==========================================
# TERMINAL OUTPUT
# ==========================================

print("\n===== SHAPE RECOGNITION =====")

print("File:", filename)

print("Total contours:", total)

print("Recognized:", recognized)

print("Unknown:", unknown)

print(final_output)


# ==========================================
# FOOTER
# ==========================================

st.markdown("""
<div class="app-footer">
    Shape Recognition · Digital Image Processing
    <br>
    Classical Computer Vision using OpenCV
</div>
""", unsafe_allow_html=True)
