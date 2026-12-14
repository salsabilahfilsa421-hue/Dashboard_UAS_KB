from __future__ import annotations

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

import integrasi as ig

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
# Satu warna untuk tiap jenis kerusakan (lihat integrasi.py):
# merah = lubang, kuning = retak kulit buaya, hijau = retak memanjang,
# ungu = retak melintang.
CLASS_COLORS = {name: ig.class_color(name) for name in ig.CLASS_SEVERITY}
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

    # MobileNetV2: RGB 224x224 and Keras preprocess_input.
    mobile_image = cv2.resize(
        rgb_image, (224, 224), interpolation=cv2.INTER_AREA
    )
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


def severity_pill(class_name: str, with_class: bool = False) -> str:
    """Pil berwarna kelas, berisi tingkat keparahan kelas tersebut."""
    style = ig.class_style(class_name)
    label = ig.severity_info(class_name)["label"]
    text = f"{display_class(class_name)} · {label}" if with_class else label
    return (
        f'<span style="background:{style["color"]};color:{style["text"]};'
        f'border-radius:999px;padding:3px 11px;font-size:0.76rem;'
        f'font-weight:800">{text}</span>'
    )


def damage_legend_html() -> str:
    return "".join(
        f'<div style="display:flex;align-items:center;gap:8px;margin:3px 0">'
        f'<span style="flex:none;width:13px;height:13px;border-radius:50%;'
        f'background:{ig.class_color(name)};border:2px solid #fff;'
        f'box-shadow:0 0 0 1px #9AA7B8;display:inline-block"></span>'
        f'<span><b>{ig.class_style(name)["name"]} · {display_class(name)}</b>'
        f' — {ig.severity_info(name)["label"]}</span></div>'
        for name in ig.CLASS_SEVERITY
    )


def make_map(frame: pd.DataFrame, route_coords=None, visit_order=None):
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
            opacity=0.85,
            tooltip="Rute inspeksi A-Star",
        ).add_to(map_object)

    order_index = (
        {int(record_id): index for index, record_id in enumerate(visit_order)}
        if visit_order else {}
    )

    for _, row in frame.iterrows():
        category = str(row["acuan_class"])
        info = ig.severity_info(category)
        style = ig.class_style(category)
        color = style["color"]
        record_id = int(row["id"])
        visit_line = ""
        if record_id in order_index:
            position = order_index[record_id]
            visit_line = (
                "<br>Titik awal" if position == 0
                else f"<br>Urutan kunjungan: {position}"
            )
        popup_html = f"""
        <div style="font-family:Arial;min-width:190px">
            <b>Inspeksi #{record_id}</b><br>
            {row['filename']}<hr>
            <span style="background:{color};color:{style['text']};
                  border-radius:10px;padding:2px 8px;font-weight:700">
                {display_class(category)} · {info['label']}</span>{visit_line}<hr>
            MobileNetV2: {display_class(str(row['mobile_class']))}
            ({float(row['mobile_confidence']):.1%})<br>
            HOG-SVM: {display_class(str(row['svm_class']))}
        </div>
        """
        tooltip = (
            f"#{record_id} · {display_class(category)} · {info['label']}"
        )
        location = [float(row["latitude"]), float(row["longitude"])]

        if order_index:
            position = order_index.get(record_id, 0)
            badge = "S" if position == 0 else str(position)
            folium.Marker(
                location=location,
                tooltip=tooltip,
                popup=folium.Popup(popup_html, max_width=280),
                icon=folium.DivIcon(
                    icon_size=(30, 30),
                    icon_anchor=(15, 15),
                    html=(
                        f'<div style="width:30px;height:30px;'
                        f'border-radius:50%;background:{color};'
                        f'color:{style["text"]};border:3px solid #fff;'
                        f'box-shadow:0 1px 5px rgba(0,0,0,.5);'
                        f'font:700 13px Arial;display:flex;'
                        f'align-items:center;justify-content:center">'
                        f'{badge}</div>'
                    ),
                ),
            ).add_to(map_object)
        else:
            folium.CircleMarker(
                location=location,
                radius=9,
                color="#FFFFFF",
                weight=2,
                fill=True,
                fill_color=color,
                fill_opacity=0.95,
                tooltip=tooltip,
                popup=folium.Popup(popup_html, max_width=280),
            ).add_to(map_object)

    route_note = (
        '<div style="margin-top:6px;padding-top:6px;border-top:1px solid #DDE3EC">'
        'S = titik awal · angka = urutan kunjungan<br>'
        'Garis biru = rute A-Star</div>'
        if order_index else ""
    )
    legend = (
        '<div style="position:fixed;bottom:26px;left:12px;z-index:9999;'
        'background:rgba(255,255,255,0.95);padding:10px 12px;'
        'border-radius:10px;box-shadow:0 2px 10px rgba(0,0,0,.25);'
        'font:12px Arial;color:#1F2D3D;max-width:290px">'
        '<div style="font-weight:800;margin-bottom:4px">'
        'Jenis kerusakan · keparahan</div>'
        f'{damage_legend_html()}{route_note}</div>'
    )
    map_object.get_root().html.add_child(folium.Element(legend))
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
    st.markdown("**MODEL ACUAN PETA & RUTE**")
    reference_label = st.radio(
        "Hasil klasifikasi yang dipakai",
        ["MobileNetV2", "HOG-SVM"],
        label_visibility="collapsed",
        key="reference_model",
    )
    st.caption(
        "Menentukan warna titik, bobot keparahan, dan prioritas pada "
        "rute A-Star."
    )
    st.markdown("---")
    st.markdown(
        '<div class="sidebar-sub">Wilayah penelitian<br><b>Kendari, Sulawesi Tenggara</b></div>',
        unsafe_allow_html=True,
    )

reference_key = "svm" if reference_label == "HOG-SVM" else "mobile"
records_df = ig.add_severity(get_records(), reference_key)

# ---------------------------------------------------------------------
# OVERVIEW
# ---------------------------------------------------------------------
if page == "Overview":
    hero(
        "AI · COMPUTER VISION · GIS",
        "Road Damage Intelligence",
        "Platform demonstrasi klasifikasi kerusakan permukaan jalan "
        "menggunakan komparasi MobileNetV2 dan HOG-SVM. Hasil klasifikasi "
        "menentukan warna titik pada peta dan menjadi bobot pada "
        "perencanaan rute inspeksi A-Star.",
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
                ("04", "Lihat peta", "Setiap jenis kerusakan punya warna sendiri pada peta."),
                ("05", "Optimasi rute", "A-Star memakai keparahan hasil ML sebagai bobot dan prioritas."),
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
                        <span style="margin-left:auto">
                            {severity_pill(class_name)}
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
        "Sesuaikan kotak crop agar mencakup area kerusakan. "
        "Model akan menganalisis area yang dipilih."
    )
    crop_image = st_cropper(
        original_image,
        realtime_update=True,
        box_color="#2878E5",
        return_type="image",
        aspect_ratio=None,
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

        severity_cols = st.columns(2, gap="large")
        for column, (model_name, class_key) in zip(
            severity_cols,
            (("MobileNetV2", "mobile_class"), ("HOG-SVM", "svm_class")),
        ):
            with column:
                with st.container(border=True):
                    st.markdown(f"**Tingkat keparahan · {model_name}**")
                    st.markdown(
                        severity_pill(result[class_key], with_class=True),
                        unsafe_allow_html=True,
                    )
        st.caption(
            "Kelas menentukan warna titik pada peta, sedangkan tingkat "
            "keparahan menentukan bobot prioritas dan penalti ruas pada rute "
            "A-Star. Model acuan yang "
            f"sedang dipakai: **{reference_label}** (ubah di sidebar)."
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
                "Buka menu Peta Kerusakan untuk melihat titiknya, atau "
                "Optimasi Rute A-Star untuk memasukkannya ke rute inspeksi."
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
        class_options = [
            name for name in ig.CLASS_SEVERITY
            if name in set(records_df["acuan_class"])
        ] + sorted(
            set(records_df["acuan_class"]) - set(ig.CLASS_SEVERITY)
        )
        selected_classes = st.multiselect(
            "Filter jenis kerusakan",
            options=class_options,
            default=class_options,
            format_func=lambda name: (
                f"{ig.class_style(name)['name']} · {display_class(name)}"
            ),
        )
        map_df = records_df[
            records_df["acuan_class"].isin(selected_classes)
        ].copy()

        metric_cols = st.columns(len(ig.CLASS_SEVERITY) + 1)
        metric_cols[0].metric("Titik ditampilkan", len(map_df))
        for column, name in zip(metric_cols[1:], ig.CLASS_SEVERITY):
            column.metric(
                f"{ig.class_style(name)['name']} · {display_class(name)}",
                int((map_df["acuan_class"] == name).sum()),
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
                f"Warna titik mengikuti hasil **{reference_label}**: "
                "merah untuk lubang, kuning untuk retak kulit buaya, hijau "
                "untuk retak memanjang, ungu untuk retak melintang. "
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
        "menggunakan algoritma A-Star yang memakai keparahan hasil "
        "klasifikasi sebagai bobot dan prioritas.",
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

    severity_options = list(ig.SEVERITY.keys())
    label_of = {
        int(row.id): (
            f"#{int(row.id)} · {row.filename} · "
            f"{display_class(row.acuan_class)} · {row.severity_label}"
        )
        for row in records_df.itertuples()
    }

    st.markdown(
        f"""
        <div class="soft-card" style="margin-bottom:18px">
            <div class="soft-card-title">BAGAIMANA ML DAN A-STAR BEKERJA BERSAMA</div>
            <div style="color:#40536D;font-size:0.9rem;line-height:1.65">
                <b>1.</b> Model <b>{reference_label}</b> mengklasifikasikan setiap titik,
                lalu kelasnya diubah menjadi tingkat keparahan.<br>
                <b>2.</b> Setiap titik rusak dipetakan ke ruas jalan terdekat pada graf.
                Biaya ruas itu dikali <code>1 + k × bobot keparahan</code>, sehingga
                A-Star cenderung menghindari lubang dan retak parah yang bukan tujuan.<br>
                <b>3.</b> Urutan kunjungan bisa memprioritaskan kerusakan yang lebih berat.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("#### Tentukan titik perjalanan")
    start_id = st.selectbox(
        "Titik awal",
        list(label_of.keys()),
        format_func=lambda record_id: label_of[record_id],
    )
    level_filter = st.multiselect(
        "Tingkat keparahan yang dikunjungi",
        options=severity_options,
        default=severity_options,
        format_func=lambda key: (
            f"{ig.SEVERITY[key]['label']} · {ig.SEVERITY[key]['short']}"
        ),
        help="Titik tujuan otomatis terisi sesuai tingkat keparahan terpilih.",
    )
    candidate_ids = [
        int(value) for value in records_df[
            records_df["severity"].isin(level_filter)
            & (records_df["id"] != start_id)
        ]["id"]
    ]
    target_ids = st.multiselect(
        "Titik inspeksi yang akan dikunjungi",
        options=candidate_ids,
        default=candidate_ids,
        format_func=lambda record_id: label_of[record_id],
        key=f"targets_{start_id}_{hash(tuple(candidate_ids))}",
    )

    option_left, option_right = st.columns(2, gap="large")
    with option_left:
        order_label = st.radio(
            "Strategi urutan kunjungan",
            [
                "Prioritas keparahan (ML + A-Star)",
                "Terdekat (jarak saja)",
            ],
            help=(
                "Prioritas keparahan memilih titik dengan biaya A-Star "
                "dibagi bobot keparahan terkecil, sehingga lubang lebih "
                "cepat dikunjungi daripada retak ringan pada jarak serupa."
            ),
        )
        speed_kmh = st.number_input(
            "Kecepatan asumsi kendaraan (km/jam)",
            min_value=5.0,
            max_value=100.0,
            value=30.0,
            step=5.0,
        )
    with option_right:
        penalty_factor = st.slider(
            "Penalti ruas rusak (k)",
            min_value=0.0,
            max_value=3.0,
            value=1.0,
            step=0.25,
            help=(
                "0 = A-Star murni berdasarkan jarak. Makin besar k, makin "
                "kuat rute menghindari ruas yang memuat kerusakan. Biaya "
                "ruas = panjang × (1 + k × bobot). Bobot: lubang 3, "
                "retak kulit buaya 2, retak memanjang/melintang 1."
            ),
        )
        st.caption(
            "Contoh pada k = 1: ruas berlubang berbiaya 4×, ruas retak "
            "parah 3×, ruas retak ringan 2× dari panjang aslinya."
        )

    if st.button(
        "Hitung rute A-Star",
        type="primary",
        use_container_width=True,
    ):
        if not target_ids:
            st.warning("Pilih minimal satu titik inspeksi tujuan.")
        else:
            order_mode = (
                ig.ORDER_PRIORITY
                if order_label.startswith("Prioritas")
                else ig.ORDER_NEAREST
            )
            try:
                with st.spinner("A-Star sedang menghitung rute..."):
                    aware = ig.plan_route(
                        graph, records_df, start_id, target_ids,
                        order_mode, penalty_factor,
                    )
                    baseline = (
                        ig.plan_route(
                            graph, records_df, start_id, target_ids,
                            order_mode, 0.0,
                        )
                        if penalty_factor > 0 else aware
                    )
                st.session_state["astar_result"] = {
                    "route": aware,
                    "baseline": baseline,
                    "speed": speed_kmh,
                    "penalty": float(penalty_factor),
                    "order_label": order_label,
                    "reference": reference_label,
                    "records": records_df[
                        records_df["id"].isin(aware["order"])
                    ].copy(),
                }
            except nx.NetworkXNoPath:
                st.error(
                    "Tidak ditemukan jalur yang menghubungkan salah satu "
                    "pasangan titik. Periksa jaringan jalan dan koordinat."
                )
            except Exception as error:
                st.error(f"Perhitungan rute gagal: {error}")

    if "astar_result" in st.session_state:
        saved = st.session_state["astar_result"]
        route = saved["route"]
        baseline = saved["baseline"]
        compare = saved["penalty"] > 0

        distance_km = route["distance_m"] / 1000.0
        estimated_minutes = distance_km / saved["speed"] * 60.0
        severity_of_id = dict(
            zip(saved["records"]["id"].astype(int),
                saved["records"]["acuan_class"])
        )

        st.markdown("---")
        section_heading(
            "HASIL RUTE",
            "Rute inspeksi berbobot keparahan",
            f"Model acuan: {saved['reference']} · {saved['order_label']} "
            f"· k = {saved['penalty']:.2f}",
        )

        r1, r2, r3, r4 = st.columns(4)
        r1.metric(
            "Total jarak",
            f"{distance_km:.3f} km",
            delta=(
                f"{(route['distance_m'] - baseline['distance_m']) / 1000:+.3f}"
                " km vs tanpa penalti" if compare else None
            ),
            delta_color="off",
        )
        r2.metric("Estimasi waktu", f"{estimated_minutes:.1f} menit")
        r3.metric(
            "Titik rusak terlewati",
            len(route["damaged_ids"]),
            delta=(
                f"{len(route['damaged_ids']) - len(baseline['damaged_ids']):+d}"
                " vs tanpa penalti" if compare else None
            ),
            delta_color="inverse",
            help=(
                "Jumlah titik kerusakan lain (bukan titik asal/tujuan "
                "ruas tersebut) yang berada di ruas jalan yang dilalui rute."
            ),
        )
        r4.metric("Node jaringan", f"{route['nodes']:,}")

        st.markdown("#### Urutan kunjungan")
        chips = []
        for position, record_id in enumerate(route["order"]):
            info = ig.class_style(severity_of_id[record_id])
            tag = "S" if position == 0 else str(position)
            chips.append(
                f'<span style="display:inline-block;margin:3px 0;'
                f'background:{info["color"]};color:{info["text"]};'
                f'border-radius:999px;padding:4px 12px;font-weight:800;'
                f'font-size:0.82rem">{tag} · #{record_id}</span>'
            )
        st.markdown(
            ' <span style="color:#8292A8">→</span> '.join(chips),
            unsafe_allow_html=True,
        )

        leg_frame = pd.DataFrame([
            {
                "Dari ID": leg["dari"],
                "Ke ID": leg["ke"],
                "Tingkat keparahan tujuan": ig.severity_info(
                    severity_of_id[leg["ke"]]
                )["label"],
                "Jarak (km)": leg["jarak_m"] / 1000.0,
                "Biaya A-Star (km)": leg["biaya_m"] / 1000.0,
                "Titik rusak terlewati": (
                    ", ".join(f"#{i}" for i in leg["ruas_rusak"]) or "—"
                ),
            }
            for leg in route["legs"]
        ])
        st.dataframe(
            leg_frame,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Jarak (km)": st.column_config.NumberColumn(format="%.3f"),
                "Biaya A-Star (km)": st.column_config.NumberColumn(
                    format="%.3f"
                ),
            },
        )

        if compare:
            with st.expander("Bandingkan dengan A-Star tanpa penalti keparahan"):
                comparison = pd.DataFrame([
                    {
                        "Skenario": "A-Star jarak saja (k = 0)",
                        "Jarak (km)": baseline["distance_m"] / 1000.0,
                        "Titik rusak terlewati": len(baseline["damaged_ids"]),
                        "Urutan": " → ".join(
                            f"#{i}" for i in baseline["order"]
                        ),
                    },
                    {
                        "Skenario": f"A-Star + ML (k = {saved['penalty']:.2f})",
                        "Jarak (km)": route["distance_m"] / 1000.0,
                        "Titik rusak terlewati": len(route["damaged_ids"]),
                        "Urutan": " → ".join(f"#{i}" for i in route["order"]),
                    },
                ])
                st.dataframe(
                    comparison,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Jarak (km)": st.column_config.NumberColumn(
                            format="%.3f"
                        ),
                    },
                )
                st.caption(
                    "Rute berbobot dapat sedikit lebih panjang karena "
                    "memutar untuk menghindari ruas yang memuat kerusakan. "
                    "Jika tidak ada jalur alternatif, rute tetap melewati "
                    "ruas tersebut."
                )

        with st.container(border=True):
            st_folium(
                make_map(
                    saved["records"],
                    route["coords"],
                    visit_order=route["order"],
                ),
                use_container_width=True,
                height=590,
                key="astar_route_map",
            )
        st.caption(
            "Catatan metodologis: urutan kunjungan multi-titik memakai "
            "pemilihan greedy (titik terdekat atau berprioritas) dengan "
            "setiap ruas dihitung melalui A-Star, sehingga bukan jaminan "
            "optimum global TSP. Bobot ruas selalu lebih besar atau sama "
            "dengan panjang aslinya, sehingga heuristik jarak garis lurus "
            "tetap admissible dan setiap ruas optimal terhadap biaya "
            "terbobot. Penalti hanya memakai ruas jalan terdekat dari "
            "koordinat GPS; ruas yang berjauhan dari koordinat tidak "
            "terdeteksi. Estimasi waktu memakai kecepatan asumsi, bukan "
            "lalu lintas real-time."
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
        ].drop(columns=["acuan_class", "severity", "severity_weight"]).rename(
            columns={"severity_label": "tingkat_keparahan"}
        )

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
                    <div style="margin-left:auto">{severity_pill(class_name)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    section_heading(
        "INTEGRASI ML DAN A-STAR",
        "Dari kelas kerusakan menjadi keputusan rute",
        "Hasil klasifikasi tidak berhenti sebagai label: ia dipakai oleh "
        "peta dan algoritma pencarian rute.",
    )
    with st.container(border=True):
        st.markdown(
            """
            | Keluaran ML | Dipakai oleh | Efek |
            |---|---|---|
            | Kelas hasil klasifikasi | Peta | Warna titik: merah, kuning, hijau, ungu (satu warna per kelas) |
            | Kelas → bobot keparahan (3 / 2 / 1) | Graf A-Star | Biaya ruas = panjang × (1 + k × bobot) |
            | Bobot keparahan | Urutan kunjungan | Kerusakan berat diprioritaskan |
            | Model acuan (sidebar) | Seluruh pipeline | Rute dapat dibandingkan antara MobileNetV2 dan HOG-SVM |
            """
        )
        st.markdown(damage_legend_html(), unsafe_allow_html=True)
        st.caption(
            "Pemetaan kelas ke tingkat keparahan didefinisikan pada "
            "`integrasi.py` (CLASS_SEVERITY) dan dapat disesuaikan dengan "
            "kriteria penelitian."
        )

    if config:
        with st.expander("Lihat konfigurasi eksperimen"):
            st.json(config)

    st.warning(
        "Validasi preprocessing aplikasi terhadap notebook training tetap "
        "diperlukan sebelum hasil inferensi digunakan sebagai hasil akhir "
        "penelitian. Pastikan versi scikit-learn sesuai dengan versi saat "
        "artefak HOG-SVM dibuat."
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
