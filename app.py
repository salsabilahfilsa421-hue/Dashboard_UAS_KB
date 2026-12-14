from __future__ import annotations

import html
import json
import sqlite3
from datetime import datetime
from pathlib import Path

import cv2
import folium
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from skimage.color import rgb2gray
from skimage.feature import hog
from streamlit_cropper import st_cropper
from streamlit_folium import st_folium

# ---------------------------------------------------------------------
# APP CONFIGURATION
# ---------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
DATA_DIR = ROOT / "data"
ASTAR_DIR = ROOT / "astar"

for folder in (MODELS_DIR, DATA_DIR, ASTAR_DIR):
    folder.mkdir(parents=True, exist_ok=True)

MOBILE_MODEL_PATH = MODELS_DIR / "mobilenetv2_final.keras"
SVM_MODEL_PATH = MODELS_DIR / "hog_svm_final.joblib"
CLASS_NAMES_PATH = ROOT / "class_names.json"
EXPERIMENT_CONFIG_PATH = ROOT / "experiment_config.json"
GRAPH_PATH = ASTAR_DIR / "kendari_road_network.graphml"
DATABASE_PATH = DATA_DIR / "road_damage.db"

APP_NAME = "ROAD DAMAGE INTELLIGENCE"
APP_SUBTITLE = "AI-powered road condition analysis"
CLASS_COLORS = {
    "alligator cracking": "#F97316",
    "lateral cracking": "#EAB308",
    "longitudinal cracking": "#0EA5E9",
    "pothole": "#EF4444",
}
CLASS_LABELS = {
    "alligator cracking": "Alligator cracking",
    "lateral cracking": "Lateral cracking",
    "longitudinal cracking": "Longitudinal cracking",
    "pothole": "Pothole",
}
CLASS_DESCRIPTIONS = {
    "alligator cracking": "Retak kulit buaya dengan pola retakan saling terhubung.",
    "lateral cracking": "Retak melintang terhadap arah memanjang jalan.",
    "longitudinal cracking": "Retak yang memanjang searah badan jalan.",
    "pothole": "Lubang atau kehilangan material pada permukaan perkerasan.",
}

st.set_page_config(
    page_title="Road Damage Intelligence",
    page_icon="🛣️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------
# VISUAL SYSTEM
# ---------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@400;500;600;700;800&display=swap');

    :root {
        --navy: #10233F;
        --navy-2: #17365D;
        --blue: #2878E5;
        --cyan: #35B8D5;
        --ink: #172B4D;
        --muted: #6B7C93;
        --line: #E5ECF5;
        --surface: #FFFFFF;
        --canvas: #F3F7FC;
    }

    html, body, [class*="css"] {
        font-family: 'DM Sans', 'Manrope', sans-serif;
    }
    .stApp {
        background: var(--canvas);
        color: var(--ink);
    }
    [data-testid="stHeader"] {
        background: rgba(243,247,252,0.88);
    }
    .block-container {
        max-width: 1440px;
        padding-top: 1.6rem;
        padding-bottom: 3rem;
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #10233F 0%, #142F50 100%);
        border-right: 1px solid rgba(255,255,255,0.08);
    }
    [data-testid="stSidebar"] * {
        color: #EAF2FC !important;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        padding: 8px 10px;
        border-radius: 9px;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
        background: rgba(255,255,255,0.09);
    }
    [data-testid="stSidebar"] hr {
        border-color: rgba(255,255,255,0.16);
    }
    h1, h2, h3 {
        color: var(--navy);
        letter-spacing: -0.035em;
        font-weight: 800 !important;
    }
    h1 { font-size: clamp(1.8rem, 3vw, 2.55rem) !important; }
    h2 { font-size: 1.55rem !important; }
    h3 { font-size: 1.12rem !important; }
    p, li, label { color: #40536D; }
    [data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid var(--line);
        border-radius: 16px;
        padding: 17px 18px;
        box-shadow: 0 5px 18px rgba(20, 45, 80, 0.045);
    }
    [data-testid="stMetricLabel"] {
        color: #6B7C93 !important;
        font-weight: 600;
    }
    [data-testid="stMetricValue"] {
        color: #10233F !important;
        font-weight: 800;
    }
    div[data-testid="stButton"] > button,
    div[data-testid="stDownloadButton"] > button {
        border-radius: 10px;
        font-weight: 700;
        min-height: 2.7rem;
        border: 1px solid #D5E2F2;
    }
    div[data-testid="stButton"] > button[kind="primary"] {
        background: linear-gradient(100deg, #246FE5, #20A6D2);
        border: 0;
        color: white;
    }
    div[data-testid="stFileUploader"] {
        background: white;
        border: 1px dashed #AFC5DF;
        border-radius: 15px;
        padding: 8px;
    }
    [data-testid="stDataFrame"] {
        border: 1px solid var(--line);
        border-radius: 12px;
        overflow: hidden;
    }
    .hero {
        background: linear-gradient(115deg, #10233F 0%, #174A79 62%, #187FA8 100%);
        padding: 30px 32px;
        border-radius: 22px;
        color: white;
        margin-bottom: 22px;
        box-shadow: 0 14px 35px rgba(16, 50, 83, 0.16);
        position: relative;
        overflow: hidden;
    }
    .hero:after {
        content: "";
        position: absolute;
        width: 260px;
        height: 260px;
        right: -75px;
        top: -115px;
        border: 1px solid rgba(255,255,255,0.18);
        border-radius: 50%;
        box-shadow: 0 0 0 28px rgba(255,255,255,0.035),
                    0 0 0 58px rgba(255,255,255,0.025);
    }
    .hero-kicker {
        color: #9EDCF3;
        font-size: 0.76rem;
        font-weight: 800;
        letter-spacing: 0.15em;
        text-transform: uppercase;
        margin-bottom: 8px;
    }
    .hero-title {
        color: #FFFFFF;
        font-size: clamp(1.7rem, 3.3vw, 2.55rem);
        line-height: 1.12;
        font-weight: 800;
        margin: 0 0 10px 0;
        max-width: 850px;
    }
    .hero-copy {
        color: #D8E8F7;
        font-size: 0.98rem;
        max-width: 760px;
        margin: 0;
        line-height: 1.65;
    }
    .section-eyebrow {
        color: #2878E5;
        font-size: 0.72rem;
        font-weight: 800;
        letter-spacing: 0.14em;
        text-transform: uppercase;
        margin-bottom: 4px;
    }
    .soft-card {
        background: #FFFFFF;
        border: 1px solid var(--line);
        border-radius: 16px;
        padding: 18px 19px;
        box-shadow: 0 5px 18px rgba(20, 45, 80, 0.04);
        height: 100%;
    }
    .soft-card-title {
        color: #6B7C93;
        font-size: 0.78rem;
        font-weight: 700;
        margin-bottom: 8px;
    }
    .soft-card-value {
        color: #10233F;
        font-size: 1.55rem;
        font-weight: 800;
        line-height: 1.2;
    }
    .soft-card-note {
        color: #7B8BA1;
        font-size: 0.76rem;
        margin-top: 7px;
    }
    .status-pill {
        display: inline-block;
        padding: 5px 10px;
        border-radius: 999px;
        background: rgba(53,184,213,0.14);
        color: #147D9A;
        font-size: 0.72rem;
        font-weight: 800;
        letter-spacing: 0.03em;
    }
    .sidebar-brand {
        font-size: 1.06rem;
        line-height: 1.2;
        font-weight: 800;
        letter-spacing: -0.02em;
        color: white;
    }
    .sidebar-sub {
        color: #AFC4DD;
        font-size: 0.72rem;
        margin-top: 4px;
    }
    .small-muted {
        color: #75869D;
        font-size: 0.82rem;
    }
    .class-chip {
        display: inline-block;
        border-radius: 8px;
        padding: 5px 9px;
        font-size: 0.76rem;
        font-weight: 700;
        background: #EFF5FC;
        color: #24476F;
        margin: 2px 4px 2px 0;
    }
    footer {visibility: hidden;}
    #MainMenu {visibility: hidden;}
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------
# DATABASE
# ---------------------------------------------------------------------
def db_init() -> None:
    with sqlite3.connect(DATABASE_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS detections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                filename TEXT NOT NULL,
                latitude REAL NOT NULL,
                longitude REAL NOT NULL,
                mobile_class TEXT NOT NULL,
                mobile_confidence REAL NOT NULL,
                svm_class TEXT NOT NULL,
                notes TEXT
            )
            """
        )


def get_records() -> pd.DataFrame:
    with sqlite3.connect(DATABASE_PATH) as conn:
        return pd.read_sql_query(
            "SELECT * FROM detections ORDER BY id DESC", conn
        )


def save_record(filename: str, latitude: float, longitude: float,
                result: dict, notes: str) -> int:
    with sqlite3.connect(DATABASE_PATH) as conn:
        cursor = conn.execute(
            """
            INSERT INTO detections
            (filename, latitude, longitude, mobile_class,
             mobile_confidence, svm_class, notes)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                filename, latitude, longitude,
                result["mobile_class"], result["mobile_confidence"],
                result["svm_class"], notes,
            ),
        )
        return int(cursor.lastrowid)


db_init()

# ---------------------------------------------------------------------
# MODEL LOADING AND INFERENCE
# ---------------------------------------------------------------------
@st.cache_resource(show_spinner="Memuat model AI...")
def load_models():
    missing = [
        str(path) for path in
        (MOBILE_MODEL_PATH, SVM_MODEL_PATH, CLASS_NAMES_PATH)
        if not path.exists()
    ]
    if missing:
        raise FileNotFoundError(
            "File model belum ditemukan: " + ", ".join(missing)
        )

    # Import TensorFlow only when a model-dependent page is opened.
    import tensorflow as tf

    mobile_model = tf.keras.models.load_model(
        MOBILE_MODEL_PATH, compile=False
    )
    svm_model = joblib.load(SVM_MODEL_PATH)
    classes = json.loads(CLASS_NAMES_PATH.read_text(encoding="utf-8"))

    if len(classes) != 4:
        raise ValueError("class_names.json harus berisi tepat 4 kelas.")
    if tuple(mobile_model.input_shape[1:]) != (224, 224, 3):
        raise ValueError(
            f"Input MobileNetV2 tidak sesuai: {mobile_model.input_shape}"
        )
    if int(svm_model.n_features_in_) != 8100:
        raise ValueError(
            f"Fitur HOG SVM tidak sesuai: {svm_model.n_features_in_}, "
            "seharusnya 8100."
        )
    return mobile_model, svm_model, classes


def predict_image(rgb_image: np.ndarray, mobile_model, svm_model,
                  classes: list[str]) -> dict:
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

    # MobileNetV2: match the notebook training pipeline exactly:
    # TensorFlow bilinear resize to 224x224, then preprocess_input.
    import tensorflow as tf

    mobile_image = tf.image.resize(
        tf.convert_to_tensor(rgb_image),
        (224, 224),
        method="bilinear",
        antialias=False,
    ).numpy()
    mobile_input = preprocess_input(
        mobile_image.astype(np.float32)
    )[None, ...]
    probabilities = mobile_model.predict(
        mobile_input, verbose=0
    )[0]

    if len(probabilities) != len(classes):
        raise ValueError(
            "Jumlah output MobileNetV2 tidak sama dengan jumlah kelas."
        )

    mobile_index = int(np.argmax(probabilities))

    # HOG-SVM: grayscale 128x128, 9 orientations, 8x8 cells, 2x2 blocks.
    svm_image = cv2.resize(
        rgb_image, (128, 128), interpolation=cv2.INTER_AREA
    )
    features = hog(
        rgb2gray(svm_image),
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    ).astype(np.float32).reshape(1, -1)

    svm_index = int(svm_model.predict(features)[0])
    if svm_index < 0 or svm_index >= len(classes):
        raise ValueError(
            f"Label prediksi SVM di luar rentang kelas: {svm_index}"
        )

    # LinearSVC menghasilkan decision score, bukan probabilitas.
    # Skor disejajarkan dengan urutan kelas pada class_names.json.
    decision_values = np.asarray(
        svm_model.decision_function(features),
        dtype=float
    )
    if decision_values.ndim == 2:
        decision_values = decision_values[0]
    else:
        decision_values = decision_values.reshape(-1)

    model_class_ids = np.asarray(
        getattr(svm_model, "classes_", np.arange(len(decision_values)))
    ).reshape(-1)

    if len(decision_values) != len(model_class_ids):
        raise ValueError(
            "Jumlah decision score HOG-SVM tidak sesuai dengan kelas model."
        )

    decision_by_class = {
        int(class_id): float(score)
        for class_id, score in zip(model_class_ids, decision_values)
    }

    svm_decision_scores = [
        decision_by_class.get(class_id, float("nan"))
        for class_id in range(len(classes))
    ]
    svm_decision_score = decision_by_class.get(svm_index)

    if svm_decision_score is None:
        raise ValueError(
            f"Decision score untuk kelas prediksi {svm_index} tidak tersedia."
        )

    return {
        "mobile_class": classes[mobile_index],
        "mobile_confidence": float(probabilities[mobile_index]),
        "mobile_probs": probabilities,
        "svm_class": classes[svm_index],
        "svm_decision_score": float(svm_decision_score),
        "svm_decision_scores": svm_decision_scores,
    }


# ---------------------------------------------------------------------
# MAPS AND HELPERS
# ---------------------------------------------------------------------
def display_class(value: str) -> str:
    return CLASS_LABELS.get(value, value.replace("_", " ").title())


def make_map(
    frame: pd.DataFrame,
    route_coords=None,
    class_column: str = "mobile_class",
    model_label: str = "MobileNetV2",
):
    if frame.empty:
        center = [-3.99, 122.51]
    else:
        center = [
            float(frame["latitude"].mean()),
            float(frame["longitude"].mean()),
        ]

    map_object = folium.Map(
        location=center,
        zoom_start=13,
        tiles="OpenStreetMap",
        control_scale=True,
    )

    if route_coords:
        folium.PolyLine(
            route_coords,
            color="#2878E5",
            weight=5,
            opacity=0.9,
            tooltip="Rute inspeksi A-Star",
        ).add_to(map_object)

    for _, row in frame.iterrows():
        category = str(row[class_column])
        color = CLASS_COLORS.get(category, "#2878E5")
        safe_filename = html.escape(str(row["filename"]))
        popup_html = f"""
        <div style="font-family:Arial;min-width:180px">
            <b>Inspeksi #{int(row['id'])}</b><br>
            {safe_filename}<hr>
            <b>Model sumber rute ({html.escape(model_label)}):</b>
            {display_class(category)}<br>
            MobileNetV2: {display_class(str(row['mobile_class']))}
            ({float(row['mobile_confidence']):.1%})<br>
            HOG-SVM: {display_class(str(row['svm_class']))}
        </div>
        """
        folium.CircleMarker(
            location=[float(row["latitude"]), float(row["longitude"])],
            radius=9,
            color="#FFFFFF",
            weight=2,
            fill=True,
            fill_color=color,
            fill_opacity=0.95,
            tooltip=f"#{int(row['id'])} · {display_class(category)}",
            popup=folium.Popup(popup_html, max_width=300),
        ).add_to(map_object)

    return map_object


def hero(kicker: str, title: str, copy: str):
    st.markdown(
        f"""
        <div class="hero">
            <div class="hero-kicker">{kicker}</div>
            <div class="hero-title">{title}</div>
            <p class="hero-copy">{copy}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_heading(eyebrow: str, title: str, description: str | None = None):
    st.markdown(
        f'<div class="section-eyebrow">{eyebrow}</div>',
        unsafe_allow_html=True,
    )
    st.subheader(title)
    if description:
        st.caption(description)


def file_status(path: Path) -> str:
    return "Tersedia" if path.exists() else "Belum tersedia"


# ---------------------------------------------------------------------
# SIDEBAR NAVIGATION
# ---------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div style="padding:8px 4px 18px 4px">
            <div style="font-size:1.8rem">🛣️</div>
            <div class="sidebar-brand">ROAD DAMAGE<br>INTELLIGENCE</div>
            <div class="sidebar-sub">Road infrastructure research platform</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("---")
    page = st.radio(
        "MENU UTAMA",
        [
            "Overview",
            "AI Detection",
            "Peta Kerusakan",
            "Optimasi Rute A-Star",
            "Database Inspeksi",
            "Etika & SDGs",
            "Informasi Model",
        ],
        label_visibility="visible",
    )
    st.markdown("---")
    st.markdown("**STATUS ARTEFAK**")
    st.caption(f"MobileNetV2 · {file_status(MOBILE_MODEL_PATH)}")
    st.caption(f"HOG-SVM · {file_status(SVM_MODEL_PATH)}")
    st.caption(f"Jaringan jalan · {file_status(GRAPH_PATH)}")
    st.markdown("---")
    st.markdown(
        '<div class="sidebar-sub">Wilayah penelitian<br><b>Kendari, Sulawesi Tenggara</b></div>',
        unsafe_allow_html=True,
    )

records_df = get_records()

# ---------------------------------------------------------------------
# OVERVIEW
# ---------------------------------------------------------------------
if page == "Overview":
    hero(
        "AI · COMPUTER VISION · GIS",
        "Road Damage Intelligence",
        "Platform demonstrasi klasifikasi kerusakan permukaan jalan "
        "menggunakan komparasi MobileNetV2 dan HOG-SVM, dilengkapi "
        "pemetaan lokasi serta perencanaan rute inspeksi A-Star.",
    )

    st.markdown(
        '<div class="section-eyebrow">RINGKASAN SISTEM</div>',
        unsafe_allow_html=True,
    )
    metric_cols = st.columns(4)
    total_records = len(records_df)
    unique_classes = (
        records_df["mobile_class"].nunique() if total_records else 0
    )
    avg_confidence = (
        records_df["mobile_confidence"].mean() if total_records else 0
    )
    mapped_locations = (
        records_df[["latitude", "longitude"]].drop_duplicates().shape[0]
        if total_records else 0
    )

    metric_cols[0].metric("Total inspeksi", f"{total_records:,}")
    metric_cols[1].metric("Kelas terdeteksi", f"{unique_classes}/4")
    metric_cols[2].metric("Lokasi tersimpan", f"{mapped_locations:,}")
    metric_cols[3].metric(
        "Rata-rata skor output",
        f"{avg_confidence:.1%}" if total_records else "—",
    )

    left, right = st.columns([1.25, 0.75], gap="large")
    with left:
        with st.container(border=True):
            section_heading(
                "ALUR KERJA",
                "Dari foto menjadi rencana inspeksi",
                "Gunakan alur berikut untuk mencoba sistem.",
            )
            steps = [
                ("01", "Unggah foto", "Pilih foto jalan dan crop area kerusakan."),
                ("02", "Jalankan AI", "Bandingkan hasil MobileNetV2 dan HOG-SVM."),
                ("03", "Simpan lokasi", "Masukkan koordinat GPS hasil survei."),
                ("04", "Lihat peta", "Tampilkan titik inspeksi pada peta."),
                ("05", "Optimasi rute", "Susun rute kunjungan menggunakan A-Star."),
            ]
            for number, title, description in steps:
                st.markdown(
                    f"""
                    <div style="display:flex;gap:13px;align-items:flex-start;
                                padding:10px 0;border-bottom:1px solid #EDF1F6">
                        <div style="background:#EAF3FF;color:#2878E5;
                                    border-radius:10px;padding:7px 9px;
                                    font-weight:800;font-size:0.8rem">{number}</div>
                        <div><b style="color:#17365D">{title}</b><br>
                        <span style="color:#718198;font-size:0.83rem">{description}</span></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
    with right:
        with st.container(border=True):
            section_heading("KELAS MODEL", "Empat kategori kerusakan")
            for class_name in [
                "alligator cracking",
                "lateral cracking",
                "longitudinal cracking",
                "pothole",
            ]:
                color = CLASS_COLORS[class_name]
                st.markdown(
                    f"""
                    <div style="display:flex;align-items:center;gap:10px;
                                padding:9px 0">
                        <span style="width:10px;height:10px;border-radius:50%;
                                     background:{color};display:inline-block"></span>
                        <span style="font-weight:700;color:#29415F">
                            {display_class(class_name)}
                        </span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            st.markdown("---")
            st.markdown(
                '<span class="status-pill">MOBILE NETV2 + HOG-SVM</span>',
                unsafe_allow_html=True,
            )
            st.caption(
                "Hasil kedua model ditampilkan berdampingan untuk "
                "mendukung perbandingan prediksi."
            )

    section_heading(
        "AKTIVITAS TERBARU",
        "Catatan inspeksi terakhir",
        "Data berasal dari hasil klasifikasi yang disimpan pengguna.",
    )
    if records_df.empty:
        st.info(
            "Belum ada data inspeksi. Buka menu **AI Detection** untuk "
            "mengunggah foto dan menjalankan prediksi pertama."
        )
    else:
        show_cols = [
            "id", "created_at", "filename", "mobile_class",
            "mobile_confidence", "svm_class",
        ]
        recent = records_df[show_cols].head(8).copy()
        recent["mobile_class"] = recent["mobile_class"].map(display_class)
        recent["svm_class"] = recent["svm_class"].map(display_class)
        recent["mobile_confidence"] = recent["mobile_confidence"].map(
            lambda x: f"{x:.1%}"
        )
        st.dataframe(recent, use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------
# AI DETECTION
# ---------------------------------------------------------------------
elif page == "AI Detection":
    hero(
        "COMPUTER VISION",
        "Deteksi kerusakan jalan",
        "Unggah foto, pilih area kerusakan, lalu bandingkan hasil "
        "klasifikasi dari dua model yang digunakan dalam penelitian.",
    )

    try:
        mobile_model, svm_model, classes = load_models()
    except Exception as error:
        st.error(f"Model belum dapat dimuat: {error}")
        st.info(
            "Pastikan folder models/ berisi mobilenetv2_final.keras dan "
            "hog_svm_final.joblib, serta class_names.json tersedia di "
            "folder utama aplikasi."
        )
        st.stop()

    uploaded = st.file_uploader(
        "Pilih foto permukaan jalan",
        type=["jpg", "jpeg", "png", "webp"],
        help="Gunakan foto yang jelas dan area kerusakan terlihat.",
    )

    if uploaded is None:
        with st.container(border=True):
            st.markdown("### Mulai analisis gambar")
            st.write(
                "Format yang didukung: JPG, JPEG, PNG, dan WEBP. "
                "Setelah gambar diunggah, pilih crop yang berisi objek "
                "kerusakan jalan."
            )
        st.stop()

    try:
        original_image = Image.open(uploaded).convert("RGB")
    except Exception as error:
        st.error(f"Gambar tidak dapat dibaca: {error}")
        st.stop()

    st.markdown("#### 1. Pilih area kerusakan")
    st.caption(
        "Pilih crop berbentuk persegi yang mencakup area kerusakan dan "
        "sedikit area di sekitarnya. Saat pelatihan, citra dibuat melalui "
        "adaptive cropping persegi dengan konteks tambahan."
    )
    crop_image = st_cropper(
        original_image,
        realtime_update=True,
        box_color="#2878E5",
        return_type="image",
        aspect_ratio=(1, 1),
    )

    image_col, crop_col = st.columns(2, gap="large")
    with image_col:
        with st.container(border=True):
            st.markdown("**Foto asli**")
            st.image(original_image, use_container_width=True)
    with crop_col:
        with st.container(border=True):
            st.markdown("**Area analisis**")
            if crop_image is not None:
                st.image(crop_image, use_container_width=True)

    st.markdown("#### 2. Informasi lokasi inspeksi")
    st.caption(
        "Masukkan koordinat GPS aktual dari HP atau hasil survei. "
        "Aplikasi tidak mengambil koordinat otomatis dari foto."
    )
    loc1, loc2 = st.columns(2)
    latitude = loc1.number_input(
        "Latitude", min_value=-90.0, max_value=90.0,
        value=0.0, format="%.7f",
    )
    longitude = loc2.number_input(
        "Longitude", min_value=-180.0, max_value=180.0,
        value=0.0, format="%.7f",
    )
    notes = st.text_input(
        "Catatan lapangan (opsional)",
        placeholder="Contoh: Jalan berlubang dekat persimpangan...",
    )
    verified_gps = st.checkbox(
        "Saya sudah memeriksa bahwa koordinat tersebut adalah lokasi inspeksi."
    )

    run_col, clear_col = st.columns([1, 1])
    run_clicked = run_col.button(
        "Jalankan klasifikasi AI",
        type="primary",
        use_container_width=True,
    )
    if clear_col.button("Bersihkan hasil", use_container_width=True):
        for key in ("prediction_result", "prediction_filename",
                    "prediction_lat", "prediction_lon", "prediction_notes"):
            st.session_state.pop(key, None)
        st.rerun()

    if run_clicked:
        if crop_image is None:
            st.warning("Area crop belum tersedia.")
        elif latitude == 0.0 and longitude == 0.0:
            st.warning("Masukkan koordinat GPS aktual, bukan 0, 0.")
        elif not verified_gps:
            st.warning("Centang konfirmasi koordinat GPS terlebih dahulu.")
        else:
            with st.spinner("Kedua model sedang menganalisis gambar..."):
                try:
                    result = predict_image(
                        np.asarray(crop_image.convert("RGB")),
                        mobile_model, svm_model, classes,
                    )
                    st.session_state["prediction_result"] = result
                    st.session_state["prediction_filename"] = uploaded.name
                    st.session_state["prediction_lat"] = float(latitude)
                    st.session_state["prediction_lon"] = float(longitude)
                    st.session_state["prediction_notes"] = notes
                except Exception as error:
                    st.error(f"Prediksi gagal: {error}")

    if "prediction_result" in st.session_state:
        result = st.session_state["prediction_result"]
        st.markdown("---")
        section_heading(
            "HASIL INFERENSI",
            "Perbandingan hasil model",
            "MobileNetV2 menampilkan skor output softmax, sedangkan "
            "HOG-SVM menampilkan decision score LinearSVC. "
            "Kedua jenis skor memiliki skala berbeda dan tidak dibandingkan "
            "langsung sebagai persentase.",
        )

        result_left, result_right = st.columns(2, gap="large")

        with result_left:
            with st.container(border=True):
                st.markdown("**MobileNetV2**")
                st.markdown(
                    f"<div style='font-size:1.6rem;font-weight:800;"
                    f"color:#17365D'>{display_class(result['mobile_class'])}</div>",
                    unsafe_allow_html=True,
                )
                st.metric(
                    "Skor output softmax",
                    f"{result['mobile_confidence']:.2%}",
                )
                st.progress(
                    min(max(float(result["mobile_confidence"]), 0.0), 1.0)
                )
                st.caption(
                    "Nilai menunjukkan output softmax untuk kelas yang diprediksi."
                )

        with result_right:
            with st.container(border=True):
                st.markdown("**HOG + Support Vector Machine**")
                st.markdown(
                    f"<div style='font-size:1.6rem;font-weight:800;"
                    f"color:#17365D'>{display_class(result['svm_class'])}</div>",
                    unsafe_allow_html=True,
                )
                svm_score = result.get("svm_decision_score")
                if svm_score is not None:
                    st.metric(
                        "Decision score kelas terpilih",
                        f"{float(svm_score):+.4f}",
                    )
                    st.caption(
                        "Skor keputusan mentah LinearSVC, bukan probabilitas. "
                        "Skor yang lebih tinggi menunjukkan dukungan relatif "
                        "lebih kuat terhadap kelas tersebut."
                    )
                else:
                    st.metric("Decision score kelas terpilih", "Belum tersedia")
                    st.caption(
                        "Jalankan ulang klasifikasi untuk menghitung decision "
                        "score HOG-SVM."
                    )

        if result["mobile_class"] == result["svm_class"]:
            st.success("Kedua model menghasilkan kelas prediksi yang sama.")
        else:
            st.warning(
                "Kedua model menghasilkan kelas yang berbeda. "
                "Perbedaan ini perlu ditinjau dalam evaluasi penelitian."
            )

        chart_left, chart_right = st.columns(2, gap="large")

        prob_frame = pd.DataFrame(
            {
                "Skor softmax": [
                    float(value) for value in result["mobile_probs"]
                ],
            },
            index=[display_class(c) for c in classes],
        )

        with chart_left:
            with st.container(border=True):
                st.markdown("**Distribusi output MobileNetV2**")
                st.bar_chart(prob_frame)
                st.caption(
                    "Skala 0–1 (ditampilkan sebagai skor softmax, bukan "
                    "jaminan kalibrasi probabilitas)."
                )

        with chart_right:
            with st.container(border=True):
                st.markdown("**Decision score HOG-SVM per kelas**")
                svm_scores = result.get("svm_decision_scores")
                if svm_scores is not None:
                    svm_frame = pd.DataFrame(
                        {
                            "Decision score": [
                                float(value) for value in svm_scores
                            ],
                        },
                        index=[display_class(c) for c in classes],
                    )
                    st.bar_chart(svm_frame)
                    st.caption(
                        "Skor LinearSVC dapat bernilai negatif atau positif; "
                        "bukan probabilitas dan tidak dibaca sebagai persen."
                    )
                else:
                    st.info(
                        "Jalankan ulang klasifikasi untuk menampilkan "
                        "decision score setiap kelas."
                    )

        if st.button(
            "Simpan hasil inspeksi dan lokasi",
            type="primary",
            use_container_width=True,
        ):
            record_id = save_record(
                st.session_state["prediction_filename"],
                st.session_state["prediction_lat"],
                st.session_state["prediction_lon"],
                result,
                st.session_state["prediction_notes"],
            )
            st.success(
                f"Hasil inspeksi berhasil disimpan dengan ID #{record_id}. "
                "Buka menu Peta Kerusakan untuk melihat lokasinya."
            )


# ---------------------------------------------------------------------
# DAMAGE MAP
# ---------------------------------------------------------------------
elif page == "Peta Kerusakan":
    hero(
        "GEOSPATIAL MONITORING",
        "Peta lokasi kerusakan",
        "Visualisasikan koordinat inspeksi yang telah disimpan dari "
        "hasil klasifikasi gambar.",
    )

    if records_df.empty:
        st.info(
            "Belum ada titik inspeksi. Simpan hasil klasifikasi beserta "
            "koordinat GPS melalui menu AI Detection."
        )
    else:
        class_options = sorted(records_df["mobile_class"].dropna().unique())
        selected_classes = st.multiselect(
            "Filter kelas kerusakan",
            options=class_options,
            default=class_options,
            format_func=display_class,
        )
        map_df = records_df[
            records_df["mobile_class"].isin(selected_classes)
        ].copy()

        m1, m2, m3 = st.columns(3)
        m1.metric("Titik ditampilkan", len(map_df))
        m2.metric("Jumlah kelas", map_df["mobile_class"].nunique())
        m3.metric(
            "Rata-rata skor output",
            f"{map_df['mobile_confidence'].mean():.1%}"
            if not map_df.empty else "—",
        )

        if map_df.empty:
            st.warning("Tidak ada data untuk filter yang dipilih.")
        else:
            with st.container(border=True):
                st_folium(
                    make_map(map_df),
                    use_container_width=True,
                    height=590,
                    key="damage_map",
                )
            st.caption(
                "Setiap titik menunjukkan koordinat yang dimasukkan pengguna. "
                "Ketepatan peta bergantung pada ketepatan GPS lapangan."
            )


# ---------------------------------------------------------------------
# A-STAR ROUTE OPTIMIZATION
# ---------------------------------------------------------------------
elif page == "Optimasi Rute A-Star":
    hero(
        "ROUTE PLANNING",
        "Optimasi rute inspeksi",
        "Hitung lintasan antartitik inspeksi pada jaringan jalan Kendari "
        "menggunakan algoritma A-Star.",
    )

    if records_df.empty:
        st.info(
            "Simpan minimal dua titik inspeksi terlebih dahulu: "
            "satu titik awal dan setidaknya satu titik tujuan."
        )
        st.stop()

    if not GRAPH_PATH.exists():
        st.warning(
            "File jaringan jalan belum tersedia. Letakkan file "
            "`kendari_road_network.graphml` di folder `astar/`."
        )
        st.markdown(
            """
            **Struktur folder yang diperlukan**
            ```text
            project/
            ├── app.py
            └── astar/
                └── kendari_road_network.graphml
            ```
            """
        )
        st.stop()

    import networkx as nx
    import osmnx as ox

    @st.cache_resource
    def load_road_graph(path_string: str):
        return ox.load_graphml(path_string)

    try:
        graph = load_road_graph(str(GRAPH_PATH))
    except Exception as error:
        st.error(f"Jaringan jalan gagal dimuat: {error}")
        st.stop()

    # The road graph only covers the mapped Kendari area. Keep records
    # outside its geographic extent out of routing rather than snapping
    # distant coordinates to an unrelated road node.
    graph_lats = np.fromiter(
        (float(data["y"]) for _, data in graph.nodes(data=True)),
        dtype=float,
    )
    graph_lons = np.fromiter(
        (float(data["x"]) for _, data in graph.nodes(data=True)),
        dtype=float,
    )
    bounds_margin = 0.002
    min_lat, max_lat = float(graph_lats.min()), float(graph_lats.max())
    min_lon, max_lon = float(graph_lons.min()), float(graph_lons.max())

    in_graph_mask = (
        records_df["latitude"].between(min_lat - bounds_margin, max_lat + bounds_margin)
        & records_df["longitude"].between(min_lon - bounds_margin, max_lon + bounds_margin)
    )
    route_records_df = records_df.loc[in_graph_mask].copy()
    excluded_count = int((~in_graph_mask).sum())

    st.caption(
        "Cakupan jaringan jalan: Kendari, Sulawesi Tenggara. "
        "Titik di luar cakupan tidak digunakan dalam perhitungan rute."
    )
    if excluded_count:
        st.warning(
            f"{excluded_count} catatan inspeksi berada di luar cakupan "
            "jaringan jalan Kendari dan dikecualikan dari pilihan rute."
        )
    if len(route_records_df) < 2:
        st.info(
            "Diperlukan minimal dua catatan inspeksi dengan koordinat "
            "di dalam cakupan jaringan jalan Kendari."
        )
        st.stop()

    st.markdown("#### Pilih sumber hasil klasifikasi")
    route_model = st.radio(
        "Kelas prediksi yang digunakan untuk memilih titik tujuan",
        ["MobileNetV2", "HOG-SVM"],
        horizontal=True,
    )
    route_class_column = (
        "mobile_class" if route_model == "MobileNetV2" else "svm_class"
    )
    class_options = sorted(
        route_records_df[route_class_column].dropna().unique().tolist()
    )
    selected_route_classes = st.multiselect(
        "Filter kelas kerusakan yang akan diinspeksi",
        options=class_options,
        default=class_options,
        format_func=display_class,
        help=(
            "Filter ini menggunakan label prediksi dari model yang dipilih. "
            "Filter kelas bukan penilaian tingkat keparahan kerusakan."
        ),
    )
    candidate_records_df = route_records_df[
        route_records_df[route_class_column].isin(selected_route_classes)
    ].copy()

    options = {
        (
            f"#{int(row.id)} · {row.filename} · "
            f"{display_class(row[route_class_column])}"
        ): int(row.id)
        for _, row in route_records_df.iterrows()
    }

    st.markdown("#### Tentukan titik perjalanan")
    start_label = st.selectbox("Titik awal", list(options.keys()))
    start_record_id = options[start_label]
    candidate_ids = set(candidate_records_df["id"].astype(int).tolist())
    destination_labels = [
        label for label, record_id in options.items()
        if record_id != start_record_id and record_id in candidate_ids
    ]
    selected_labels = st.multiselect(
        "Titik inspeksi tujuan",
        destination_labels,
        help=(
            "Daftar tujuan mengikuti kelas prediksi yang dipilih di atas. "
            "A-Star menghitung lintasan pada jaringan jalan untuk titik-titik ini."
        ),
    )
    if not selected_route_classes:
        st.info("Pilih minimal satu kelas prediksi untuk menampilkan titik tujuan.")
    elif not destination_labels:
        st.info(
            "Belum ada titik tujuan yang cocok dengan filter kelas. "
            "Simpan hasil klasifikasi tambahan atau ubah filter."
        )
    speed_kmh = st.number_input(
        "Kecepatan asumsi kendaraan (km/jam)",
        min_value=5.0,
        max_value=100.0,
        value=30.0,
        step=5.0,
    )

    selected_destination_ids = [options[label] for label in selected_labels]
    current_route_signature = {
        "start_id": int(start_record_id),
        "destination_ids": tuple(sorted(int(x) for x in selected_destination_ids)),
        "model_source": route_model,
        "target_classes": tuple(sorted(selected_route_classes)),
        "speed_kmh": float(speed_kmh),
    }

    if st.button(
        "Hitung rute A-Star",
        type="primary",
        use_container_width=True,
    ):
        if not selected_labels:
            st.warning("Pilih minimal satu titik inspeksi tujuan.")
            st.stop()

        start_row = route_records_df[
            route_records_df["id"] == start_record_id
        ].iloc[0]
        remaining_rows = [
            candidate_records_df[
                candidate_records_df["id"] == record_id
            ].iloc[0]
            for record_id in selected_destination_ids
        ]

        try:
            current_node = ox.distance.nearest_nodes(
                graph,
                X=float(start_row["longitude"]),
                Y=float(start_row["latitude"]),
            )

            all_nodes = []
            total_distance = 0.0
            visit_order = [int(start_row["id"])]
            leg_rows = []

            def astar_leg(origin, destination):
                path = nx.astar_path(
                    graph,
                    origin,
                    destination,
                    heuristic=lambda a, b: ox.distance.great_circle(
                        graph.nodes[a]["y"],
                        graph.nodes[a]["x"],
                        graph.nodes[b]["y"],
                        graph.nodes[b]["x"],
                    ),
                    weight="length",
                )
                distance = 0.0
                for node_a, node_b in zip(path[:-1], path[1:]):
                    edge_data = graph.get_edge_data(node_a, node_b)
                    distance += min(
                        float(edge["length"])
                        for edge in edge_data.values()
                    )
                return path, distance

            while remaining_rows:
                candidates = []
                for row in remaining_rows:
                    target_node = ox.distance.nearest_nodes(
                        graph,
                        X=float(row["longitude"]),
                        Y=float(row["latitude"]),
                    )
                    path, distance = astar_leg(
                        current_node, target_node
                    )
                    candidates.append(
                        (distance, row, target_node, path)
                    )

                distance, chosen_row, target_node, path = min(
                    candidates, key=lambda item: item[0]
                )
                all_nodes.extend(
                    path if not all_nodes else path[1:]
                )
                total_distance += distance
                leg_rows.append(
                    {
                        "Dari ID": visit_order[-1],
                        "Ke ID": int(chosen_row["id"]),
                        "Jarak (km)": distance / 1000.0,
                    }
                )
                visit_order.append(int(chosen_row["id"]))
                current_node = target_node
                remaining_rows = [
                    row for row in remaining_rows
                    if int(row["id"]) != int(chosen_row["id"])
                ]

            route_coordinates = [
                (graph.nodes[node]["y"], graph.nodes[node]["x"])
                for node in all_nodes
            ]
            visited_df = records_df[
                records_df["id"].isin(visit_order)
            ].copy()

            st.session_state["astar_result"] = {
                "distance": total_distance,
                "speed": speed_kmh,
                "order": visit_order,
                "legs": leg_rows,
                "coords": route_coordinates,
                "records": visited_df,
                "nodes": len(all_nodes),
                "model_source": route_model,
                "class_column": route_class_column,
                "target_classes": list(selected_route_classes),
                "signature": current_route_signature,
            }

        except nx.NetworkXNoPath:
            st.error(
                "Tidak ditemukan jalur yang menghubungkan salah satu "
                "pasangan titik. Periksa jaringan jalan dan koordinat."
            )
        except Exception as error:
            st.error(f"Perhitungan rute gagal: {error}")

    if "astar_result" in st.session_state:
        route_result = st.session_state["astar_result"]
        if route_result.get("signature") != current_route_signature:
            st.info(
                "Pengaturan rute berubah sejak perhitungan terakhir. "
                "Klik **Hitung rute A-Star** untuk memperbarui hasil."
            )
        else:
            distance_km = route_result["distance"] / 1000.0
            estimated_minutes = (
                distance_km / route_result["speed"] * 60.0
            )
            r1, r2, r3 = st.columns(3)
            r1.metric("Total jarak", f"{distance_km:.3f} km")
            r2.metric("Estimasi waktu", f"{estimated_minutes:.1f} menit")
            r3.metric("Node jaringan", f"{route_result['nodes']:,}")

            st.markdown("#### Hasil integrasi klasifikasi dan A-Star")
            st.write(
                f"Sumber kelas prediksi: **{route_result['model_source']}**"
            )
            st.write(
                "Kelas tujuan: "
                + ", ".join(display_class(c) for c in route_result["target_classes"])
            )
            st.markdown("#### Urutan kunjungan")
            st.write(
                " → ".join(f"#{item}" for item in route_result["order"])
            )
            st.dataframe(
                pd.DataFrame(route_result["legs"]),
                use_container_width=True,
                hide_index=True,
            )
            with st.container(border=True):
                st_folium(
                    make_map(
                        route_result["records"],
                        route_result["coords"],
                        class_column=route_result["class_column"],
                        model_label=route_result["model_source"],
                    ),
                    use_container_width=True,
                    height=590,
                    key="astar_route_map",
                )
            st.caption(
                "Catatan metodologis: urutan kunjungan multi-titik menggunakan "
                "nearest-neighbor greedy dengan setiap ruas dihitung melalui "
                "A-Star. Metode ini bukan jaminan optimum global TSP. "
                "Estimasi waktu menggunakan kecepatan asumsi, bukan lalu lintas "
                "real-time."
            )


# ---------------------------------------------------------------------
# INSPECTION DATABASE
# ---------------------------------------------------------------------
elif page == "Database Inspeksi":
    hero(
        "INSPECTION RECORDS",
        "Database inspeksi jalan",
        "Kelola dan unduh catatan hasil klasifikasi yang tersimpan "
        "secara lokal pada database SQLite.",
    )

    if records_df.empty:
        st.info("Database masih kosong. Belum ada hasil inspeksi tersimpan.")
    else:
        filter_classes = sorted(
            records_df["mobile_class"].dropna().unique()
        )
        selected = st.multiselect(
            "Filter kelas MobileNetV2",
            filter_classes,
            default=filter_classes,
            format_func=display_class,
        )
        filtered_df = records_df[
            records_df["mobile_class"].isin(selected)
        ].copy()

        st.metric("Jumlah catatan", len(filtered_df))
        display_df = filtered_df.copy()
        display_df["mobile_class"] = display_df["mobile_class"].map(
            display_class
        )
        display_df["svm_class"] = display_df["svm_class"].map(
            display_class
        )
        display_df["mobile_confidence"] = display_df[
            "mobile_confidence"
        ].map(lambda value: f"{value:.2%}")

        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True,
        )
        st.download_button(
            "Unduh data sebagai CSV",
            data=filtered_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="data_inspeksi_kerusakan_jalan.csv",
            mime="text/csv",
            use_container_width=True,
        )


# ---------------------------------------------------------------------
# ETHICS AND SUSTAINABILITY
# ---------------------------------------------------------------------
elif page == "Etika & SDGs":
    hero(
        "RESPONSIBLE AI",
        "Etika dan keberlanjutan",
        "Batas penggunaan, risiko, dan mitigasi sistem klasifikasi "
        "kerusakan jalan serta kontribusinya terhadap SDGs.",
    )

    ethics_left, ethics_right = st.columns(2, gap="large")
    with ethics_left:
        with st.container(border=True):
            st.markdown("### 1. Potensi bias data")
            st.write(
                "Dataset pelatihan belum tentu mewakili seluruh jenis "
                "perkerasan, pencahayaan, cuaca, kualitas kamera, dan "
                "kondisi jalan di semua wilayah Sulawesi Tenggara."
            )
            st.markdown("**Mitigasi**")
            st.write(
                "Uji model menggunakan foto jalan lokal dari kondisi "
                "yang beragam, catat sumber dan kondisi pengambilan gambar, "
                "serta laporkan performa per kelas."
            )

        with st.container(border=True):
            st.markdown("### 2. Privasi dan lokasi")
            st.write(
                "Foto lapangan dapat memuat wajah, pelat kendaraan, atau "
                "lokasi yang sensitif. Koordinat GPS juga dapat mengungkap "
                "lokasi inspeksi secara rinci."
            )
            st.markdown("**Mitigasi**")
            st.write(
                "Ambil gambar seperlunya, samarkan wajah dan pelat kendaraan "
                "sebelum publikasi, batasi akses data, dan hindari menyertakan "
                "informasi pribadi pada catatan."
            )

    with ethics_right:
        with st.container(border=True):
            st.markdown("### 3. Risiko salah prediksi")
            st.write(
                "False positive maupun false negative dapat menyebabkan "
                "kerusakan terlewat atau inspeksi diarahkan ke lokasi yang "
                "kurang tepat."
            )
            st.markdown("**Mitigasi**")
            st.write(
                "Gunakan prediksi sebagai alat bantu penyaringan, bukan "
                "keputusan teknis akhir. Petugas tetap perlu memverifikasi "
                "kondisi jalan secara langsung sebelum menentukan tindakan."
            )

        with st.container(border=True):
            st.markdown("### 4. Transparansi penggunaan")
            st.write(
                "Sistem membandingkan MobileNetV2 dan HOG-SVM. Skor softmax "
                "MobileNetV2 dan decision score LinearSVC memiliki makna "
                "berbeda sehingga tidak boleh dibandingkan langsung."
            )
            st.write(
                "Rute A-Star bergantung pada koordinat yang dimasukkan "
                "pengguna dan jaringan jalan Kendari yang tersedia. "
                "Estimasi waktu memakai kecepatan asumsi, bukan lalu lintas "
                "real-time."
            )

    st.markdown("---")
    section_heading(
        "SUSTAINABLE DEVELOPMENT GOALS",
        "Keterkaitan dengan SDGs",
        "Kontribusi potensial sistem terhadap infrastruktur dan keselamatan "
        "lingkungan perkotaan.",
    )
    sdg_left, sdg_right = st.columns(2, gap="large")
    with sdg_left:
        with st.container(border=True):
            st.markdown("### SDG 9 — Industry, Innovation and Infrastructure")
            st.write(
                "Mendukung pemantauan kondisi infrastruktur jalan melalui "
                "penerapan klasifikasi citra dan perencanaan rute inspeksi "
                "berbasis teknologi."
            )
    with sdg_right:
        with st.container(border=True):
            st.markdown("### SDG 11 — Sustainable Cities and Communities")
            st.write(
                "Mendukung identifikasi lokasi kerusakan jalan agar "
                "pemeriksaan infrastruktur dapat direncanakan secara lebih "
                "terarah untuk membantu mewujudkan lingkungan perkotaan "
                "yang aman dan berkelanjutan."
            )

    st.info(
        "Privasi aplikasi: database menyimpan nama file, koordinat, hasil "
        "prediksi, skor output MobileNetV2, dan catatan inspeksi. File foto "
        "yang diunggah tidak disimpan sebagai berkas oleh fungsi database "
        "aplikasi ini. Tetap hindari mengunggah foto yang memuat informasi "
        "pribadi atau sensitif."
    )


# ---------------------------------------------------------------------
# MODEL INFORMATION
# ---------------------------------------------------------------------
elif page == "Informasi Model":
    hero(
        "MODEL DOCUMENTATION",
        "Informasi model penelitian",
        "Ringkasan artefak, ukuran input, preprocessing, dan kelas "
        "yang digunakan pada sistem klasifikasi.",
    )

    config = {}
    if EXPERIMENT_CONFIG_PATH.exists():
        config = json.loads(
            EXPERIMENT_CONFIG_PATH.read_text(encoding="utf-8")
        )

    info1, info2 = st.columns(2, gap="large")
    with info1:
        with st.container(border=True):
            st.markdown("### MobileNetV2")
            st.markdown(
                '<span class="status-pill">DEEP LEARNING</span>',
                unsafe_allow_html=True,
            )
            st.write("Input: RGB 224 × 224 piksel")
            st.write("Preprocessing: `mobilenet_v2.preprocess_input`")
            st.write("Output: skor untuk empat kelas")
            st.caption(
                "Model digunakan untuk ekstraksi dan klasifikasi citra "
                "berbasis arsitektur MobileNetV2."
            )
    with info2:
        with st.container(border=True):
            st.markdown("### HOG + Support Vector Machine")
            st.markdown(
                '<span class="status-pill">MACHINE LEARNING</span>',
                unsafe_allow_html=True,
            )
            st.write("Input: grayscale 128 × 128 piksel")
            st.write("HOG: 9 orientasi")
            st.write("Cell: 8 × 8 · Block: 2 × 2")
            st.write("Classifier: LinearSVC dalam pipeline")
            st.caption(
                "Pipeline menggunakan fitur Histogram of Oriented "
                "Gradients dan tidak menyediakan probabilitas kelas."
            )

    section_heading("LABEL KLASIFIKASI", "Kelas yang dikenali")
    for class_name in [
        "alligator cracking",
        "lateral cracking",
        "longitudinal cracking",
        "pothole",
    ]:
        with st.container(border=True):
            color = CLASS_COLORS[class_name]
            st.markdown(
                f"""
                <div style="display:flex;gap:12px;align-items:center">
                    <div style="width:12px;height:12px;border-radius:50%;
                                background:{color}"></div>
                    <div>
                        <b style="color:#17365D">{display_class(class_name)}</b>
                        <div style="font-size:0.82rem;color:#718198">
                            {CLASS_DESCRIPTIONS[class_name]}
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    cv_config = config.get("cross_validation", {})
    if cv_config.get("status") == "completed":
        st.success(
            f"Metadata validasi silang tersedia: "
            f"{cv_config.get('method', 'Cross-validation')} · "
            f"{cv_config.get('n_splits', '—')} fold."
        )
    else:
        st.warning(
            "Artefak model yang disertakan dalam paket dashboard ini "
            "dibuat sebelum eksperimen cross-validation dijalankan. "
            "Jalankan notebook revisi, evaluasi test set, lalu ganti "
            "kedua file model dan experiment_config.json dengan artefak "
            "hasil eksperimen terbaru sebelum menyatakan aplikasi "
            "menggunakan model final hasil cross-validation."
        )

    if config:
        with st.expander("Lihat konfigurasi eksperimen"):
            st.json(config)

    st.caption(
        "Pastikan versi scikit-learn saat menjalankan aplikasi sama dengan "
        "versi yang digunakan untuk menyimpan artefak HOG-SVM."
    )

# ---------------------------------------------------------------------
# FOOTER
# ---------------------------------------------------------------------
st.markdown("---")
st.markdown(
    """
    <div style="text-align:center;color:#8292A8;font-size:0.76rem;
                padding:8px 0 0 0">
        Road Damage Intelligence · Research Demonstration Interface<br>
        Klasifikasi Kerusakan Jalan Sulawesi Tenggara
    </div>
    """,
    unsafe_allow_html=True,
)
