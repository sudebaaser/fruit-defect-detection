import base64
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from image_processor import (
    ALLOWED_EXTENSIONS,
    FRUIT_PRESETS,
    analyze_fruit_image,
    decode_uploaded_image,
)

ASSETS_DIR = Path(__file__).resolve().parent / "ui_assets"

FRUITS = [
    {"key": "apple", "name": "Elma", "image": "apple.jpg"},
    {"key": "pear", "name": "Armut", "image": "pear.jpg"},
    {"key": "banana", "name": "Muz", "image": "banana.jpg"},
    {"key": "tomato", "name": "Domates", "image": "tomato.jpg"},
]

TURKISH_MONTHS = [
    "Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran",
    "Temmuz", "Ağustos", "Eylül", "Ekim", "Kasım", "Aralık",
]

ICON_APPLE_LOGO = (
    '<svg width="34" height="34" viewBox="0 0 36 36" fill="none">'
    '<path d="M18 11c-2.6-2.4-7.5-2.1-9.6 1.5-2.2 3.8-1.5 10.6 2.1 14.5 1.8 2 3.8 2.8 5.4 2.1 1.3-.6 2.9-.6 4.2 0 1.6.7 3.6-.1 5.4-2.1 3.6-3.9 4.3-10.7 2.1-14.5-2.1-3.6-7-3.9-9.6-1.5Z" fill="#63B854"/>'
    '<path d="M18.2 10.4c.2-2.8 2.4-5.4 5.4-5.9-.3 3-2.5 5.4-5.4 5.9Z" fill="#9EE078"/>'
    '<path d="M17.8 10.4c-.3-2.2-1.4-4-2.8-5" stroke="#A6D99A" stroke-width="1.8" stroke-linecap="round"/>'
    "</svg>"
)

ICON_HOME = (
    '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="m3 9 9-7 9 7v11a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/>'
    '<polyline points="9 22 9 12 15 12 15 22"/>'
    "</svg>"
)

ICON_PULSE = (
    '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#2D7A46" '
    'stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">'
    '<polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/>'
    "</svg>"
)

ICON_CALENDAR = (
    '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#6B7A70" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
    '<rect x="3" y="4" width="18" height="18" rx="2"/>'
    '<line x1="16" y1="2" x2="16" y2="6"/>'
    '<line x1="8" y1="2" x2="8" y2="6"/>'
    '<line x1="3" y1="10" x2="21" y2="10"/>'
    "</svg>"
)

ICON_UPLOAD = (
    '<svg width="34" height="34" viewBox="0 0 24 24" fill="none" stroke="#2D6A4F" '
    'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M4 14.899A7 7 0 1 1 15.71 8h1.79a4.5 4.5 0 0 1 2.5 8.242"/>'
    '<path d="M12 12v9"/>'
    '<path d="m16 16-4-4-4 4"/>'
    "</svg>"
)

ICON_LEAF = (
    '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#2D7A46" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M11 20A7 7 0 0 1 9.8 6.1C15.5 5 17 4.48 19 2c1 2 2 4.18 2 8 0 5.5-4.78 10-10 10Z"/>'
    '<path d="M2 21c0-3 1.85-5.36 5.08-6C9.5 14.52 12 13 13 12"/>'
    "</svg>"
)

ICON_WARN = (
    '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#D94336" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/>'
    '<line x1="12" y1="9" x2="12" y2="13"/>'
    '<line x1="12" y1="17" x2="12.01" y2="17"/>'
    "</svg>"
)

ICON_LAYERS = (
    '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#A68B2D" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
    '<polygon points="12 2 2 7 12 12 22 7 12 2"/>'
    '<polyline points="2 17 12 22 22 17"/>'
    '<polyline points="2 12 12 17 22 12"/>'
    "</svg>"
)

ICON_CHECK = (
    '<svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" '
    'stroke-width="3" stroke-linecap="round" stroke-linejoin="round">'
    '<polyline points="20 6 9 17 4 12"/>'
    "</svg>"
)


@st.cache_data(show_spinner=False)
def load_asset_data_uri(filename):
    path = ASSETS_DIR / filename
    if not path.exists():
        return ""
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def array_to_data_uri(image_array, max_size=360, is_rgb=True):
    img = image_array
    h, w = img.shape[:2]
    if max(h, w) > max_size:
        scale = max_size / float(max(h, w))
        img = cv2.resize(
            img,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    if img.ndim == 3 and is_rgb:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        return ""
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def format_percent(value):
    return f"%{value:.1f}".replace(".", ",")


def format_turkish_now():
    now = datetime.now()
    return f"{now.day} {TURKISH_MONTHS[now.month - 1]} {now.year}, {now.strftime('%H:%M')}"


def build_donut_svg(defect_pct):
    clamped = max(0.0, min(100.0, float(defect_pct)))
    radius = 48
    circumference = 2.0 * 3.14159265 * radius
    defect_len = (clamped / 100.0) * circumference
    healthy_len = circumference - defect_len
    label = format_percent(clamped)
    return (
        '<svg viewBox="0 0 124 124" class="fs-donut-svg">'
        f'<circle cx="62" cy="62" r="{radius}" fill="none" stroke="#2D7A46" stroke-width="13" />'
        f'<circle cx="62" cy="62" r="{radius}" fill="none" stroke="#E5483B" stroke-width="13" '
        f'stroke-dasharray="{defect_len:.2f} {healthy_len:.2f}" transform="rotate(-90 62 62)" />'
        f'<text x="62" y="60" text-anchor="middle" font-size="20" font-weight="800" fill="#202C24">{label}</text>'
        '<text x="62" y="75" text-anchor="middle" font-size="9.5" font-weight="600" fill="#5A6B60">Kusurlu Alan</text>'
        "</svg>"
    )


def encode_png(image_rgb):
    ok, encoded = cv2.imencode(".png", cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))
    return encoded.tobytes() if ok else b""


st.set_page_config(
    page_title="FruitScan | Meyve Kalite Analiz Sistemi",
    layout="wide",
    initial_sidebar_state="expanded",
)

if "selected_fruit" not in st.session_state:
    st.session_state["selected_fruit"] = "apple"

sidebar_img_uri = load_asset_data_uri("sidebar_basket.jpg")

CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    color: #202C24;
}
#MainMenu, footer, header[data-testid="stHeader"],
[data-testid="collapsedControl"], [data-testid="stSidebarCollapseButton"] {
    display: none !important;
}
.stApp {
    background-color: #F7F8F2;
}
section[data-testid="stSidebar"] {
    background-color: #173D2B !important;
    min-width: 225px !important;
    max-width: 225px !important;
    border-right: none !important;
}
section[data-testid="stSidebar"] > div:first-child {
    padding: 1.25rem 0.95rem 0 0.95rem !important;
    display: flex;
    flex-direction: column;
    height: 100vh;
    overflow: hidden;
}
.block-container {
    max-width: 100% !important;
    padding: 0.9rem 1.7rem 1.2rem 1.7rem !important;
}
.sb-logo {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    margin-bottom: 1.5rem;
    padding: 0 0.2rem;
}
.sb-brand-name {
    font-size: 1.35rem;
    font-weight: 800;
    color: #FFFFFF;
    line-height: 1.1;
    letter-spacing: -0.3px;
}
.sb-brand-sub {
    font-size: 0.68rem;
    color: #9BB7A3;
    font-weight: 500;
    margin-top: 2px;
}
.sb-nav-item {
    display: flex;
    align-items: center;
    gap: 0.7rem;
    padding: 0.65rem 0.85rem;
    border-radius: 10px;
    font-size: 0.92rem;
    font-weight: 600;
    color: #FFFFFF;
    background: linear-gradient(90deg, rgba(255,255,255,0.18) 0%, rgba(255,255,255,0.08) 100%);
    border: 1px solid rgba(255,255,255,0.12);
    margin-bottom: 0.6rem;
}
.sb-info-box {
    color: #A7C2AE;
    font-size: 0.76rem;
    line-height: 1.5;
    padding: 0.5rem 0.35rem;
}
.sb-bottom-img {
    position: fixed;
    left: 0;
    bottom: 0;
    width: 225px;
    height: 280px;
    object-fit: cover;
    object-position: center bottom;
    pointer-events: none;
    -webkit-mask-image: linear-gradient(to top, rgba(0,0,0,1) 62%, rgba(0,0,0,0) 100%);
    mask-image: linear-gradient(to top, rgba(0,0,0,1) 62%, rgba(0,0,0,0) 100%);
}
.fs-top-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 0.85rem;
}
.fs-top-copy {
    max-width: 100%;
}
.fs-top-title {
    font-size: 1.95rem;
    font-weight: 800;
    color: #18241D !important;
    margin: 0;
    line-height: 1.15;
    letter-spacing: -0.5px;
}
.fs-top-title span {
    color: #2D6A4F !important;
}
.fs-top-sub {
    font-size: 0.9rem;
    color: #48584F;
    margin: 0.35rem 0 0 0;
    line-height: 1.4;
}
.fs-card-head {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    margin-bottom: 0.65rem;
}
.fs-step-dot {
    width: 23px;
    height: 23px;
    border-radius: 50%;
    background-color: #173D2B;
    color: #FFFFFF;
    font-size: 0.78rem;
    font-weight: 700;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}
.fs-card-title {
    font-size: 0.95rem;
    font-weight: 700;
    color: #202C24;
    margin: 0;
}
.fs-fruit-tile {
    background-color: #F7F8F2;
    border: 1.5px solid #E2E7DF;
    border-radius: 12px;
    padding: 0.38rem 0.25rem 0.35rem 0.25rem;
    text-align: center;
    position: relative;
    margin-bottom: 0.25rem;
}
.fs-fruit-tile.active {
    background-color: #EEF5EF;
    border: 2px solid #173D2B;
}
.fs-fruit-check {
    position: absolute;
    top: -6px;
    right: -6px;
    width: 19px;
    height: 19px;
    border-radius: 50%;
    background-color: #173D2B;
    display: inline-flex;
    align-items: center;
    justify-content: center;
}
.fs-fruit-img {
    width: 100%;
    height: 48px;
    object-fit: contain;
    display: block;
    margin: 0 auto;
    border-radius: 7px;
}
.fs-fruit-lbl {
    font-size: 0.73rem;
    font-weight: 700;
    color: #202C24;
    margin-top: 0.22rem;
}
div[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #FFFFFF !important;
    border: 1px solid #E5EAE2 !important;
    border-radius: 16px !important;
    box-shadow: 0 4px 16px rgba(23, 61, 43, 0.04) !important;
}
.stButton button {
    border-radius: 8px !important;
    font-size: 0.72rem !important;
    font-weight: 600 !important;
    padding: 0.2rem 0.3rem !important;
    min-height: 28px !important;
    width: 100%;
    border: 1px solid #D5DDD4 !important;
    background-color: #FFFFFF !important;
    color: #173D2B !important;
}
.stButton button[kind="primary"] {
    background-color: #173D2B !important;
    color: #FFFFFF !important;
    border-color: #173D2B !important;
}
.fs-upload-banner {
    text-align: center;
    padding: 0.45rem 0.5rem 0.25rem 0.5rem;
}
.fs-upload-hint {
    font-size: 0.8rem;
    color: #3F5046;
    margin: 0.25rem 0 0 0;
    line-height: 1.35;
}
div[data-testid="stFileUploader"] {
    background-color: #F7F8F2;
    border: 1.6px dashed #719477;
    border-radius: 13px;
    padding: 0.45rem 0.65rem;
}
div[data-testid="stFileUploader"] section {
    padding: 0.3rem 0.2rem !important;
}
div[data-testid="stFileUploader"] button {
    background-color: #2D6A4F !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 9px !important;
    font-weight: 600 !important;
}
div[data-testid="stExpander"] {
    background-color: #FFFFFF;
    border: 1px solid #E5EAE2;
    border-radius: 14px;
    box-shadow: 0 4px 14px rgba(23, 61, 43, 0.04);
}
.fs-res-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 0.85rem;
}
.fs-res-title-wrap {
    display: flex;
    align-items: center;
    gap: 0.5rem;
}
.fs-res-icon {
    width: 28px;
    height: 28px;
    border-radius: 50%;
    background-color: #EAF3EC;
    display: inline-flex;
    align-items: center;
    justify-content: center;
}
.fs-res-title {
    font-size: 1.05rem;
    font-weight: 800;
    color: #202C24;
}
.fs-res-date {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    font-size: 0.78rem;
    color: #6B7A70;
    font-weight: 500;
}
.fs-main-grid {
    display: grid;
    grid-template-columns: minmax(0, 1fr) minmax(0, 1fr) minmax(0, 1.35fr);
    gap: 0.75rem;
    align-items: center;
    margin-bottom: 0.95rem;
}
.fs-img-box {
    position: relative;
    background-color: #F4F6F1;
    border: 1px solid #E6EBE4;
    border-radius: 13px;
    overflow: hidden;
    height: 210px;
    display: flex;
    align-items: center;
    justify-content: center;
}
.fs-img-box img {
    width: 100%;
    height: 100%;
    object-fit: contain;
    display: block;
}
.fs-img-pill {
    position: absolute;
    top: 8px;
    left: 8px;
    background-color: rgba(255, 255, 255, 0.92);
    color: #202C24;
    font-size: 0.72rem;
    font-weight: 700;
    padding: 0.22rem 0.58rem;
    border-radius: 7px;
    box-shadow: 0 2px 6px rgba(0,0,0,0.06);
}
.fs-donut-box {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 0.65rem;
    padding: 0.2rem;
    min-width: 0;
}
.fs-donut-svg {
    width: 108px;
    height: 108px;
    flex-shrink: 0;
}
.fs-legend-list {
    display: flex;
    flex-direction: column;
    gap: 0.5rem;
    min-width: 0;
}
.fs-legend-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.45rem;
    font-size: 0.76rem;
    color: #202C24;
    white-space: nowrap;
}
.fs-legend-left {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    font-weight: 500;
}
.fs-swatch {
    width: 10px;
    height: 10px;
    border-radius: 3px;
    display: inline-block;
}
.fs-legend-val {
    font-weight: 800;
    color: #202C24;
}
.fs-stats-row {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 0.8rem;
}
.fs-stat-tile {
    border-radius: 13px;
    padding: 0.85rem 1rem;
    display: flex;
    align-items: center;
    gap: 0.75rem;
}
.fs-stat-circle {
    width: 38px;
    height: 38px;
    border-radius: 50%;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}
.fs-stat-k {
    font-size: 0.78rem;
    font-weight: 600;
    color: #45544B;
}
.fs-stat-v {
    font-size: 1.45rem;
    font-weight: 800;
    color: #18241D;
    line-height: 1.15;
}
.fs-stat-px {
    font-size: 0.7rem;
    color: #66776D;
    font-weight: 500;
}
.fs-empty-note {
    font-size: 0.82rem;
    color: #68786E;
    text-align: center;
    padding: 0.5rem;
}
.stDownloadButton button {
    background-color: #173D2B !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 9px !important;
    font-size: 0.78rem !important;
    font-weight: 600 !important;
    padding: 0.38rem 0.9rem !important;
}
</style>"""

st.markdown(CSS, unsafe_allow_html=True)

with st.sidebar:
    sidebar_html = (
        f'<div class="sb-logo">{ICON_APPLE_LOGO}'
        '<div><div class="sb-brand-name">FruitScan</div>'
        '<div class="sb-brand-sub">Meyve Kalite Analiz Sistemi</div></div></div>'
        f'<div class="sb-nav-item">{ICON_HOME}<span>Analiz</span></div>'
        '<div class="sb-info-box">Klasik görüntü işleme yöntemleriyle gerçek piksel tabanlı yüzey kusuru tespiti.</div>'
    )
    if sidebar_img_uri:
        sidebar_html += f'<img src="{sidebar_img_uri}" class="sb-bottom-img" alt="Meyve Sepeti" />'
    st.markdown(sidebar_html, unsafe_allow_html=True)

header_html = (
    '<div class="fs-top-header">'
    '<div class="fs-top-copy">'
    '<h1 class="fs-top-title">Meyvelerde <span>Yüzey Kusuru</span> Tespiti</h1>'
    '<p class="fs-top-sub">Görüntü işleme teknikleriyle meyvelerdeki çürük ve lekeli bölgeleri tespit edin, kusurlu alan yüzdesini öğrenin.</p>'
    "</div>"
    "</div>"
)
st.markdown(header_html, unsafe_allow_html=True)

left_col, right_col = st.columns([0.30, 0.70], gap="medium")

selected_key = st.session_state["selected_fruit"]

with left_col:
    with st.container(border=True):
        st.markdown(
            '<div class="fs-card-head"><span class="fs-step-dot">1</span><span class="fs-card-title">Meyve Türünü Seçin</span></div>',
            unsafe_allow_html=True,
        )
        f_cols = st.columns(4, gap="small")
        for f_col, item in zip(f_cols, FRUITS):
            is_active = item["key"] == selected_key
            img_uri = load_asset_data_uri(item["image"])
            tile_cls = "fs-fruit-tile active" if is_active else "fs-fruit-tile"
            check_badge = f'<span class="fs-fruit-check">{ICON_CHECK}</span>' if is_active else ""
            img_tag = f'<img src="{img_uri}" class="fs-fruit-img" alt="{item["name"]}" />' if img_uri else ""
            card_html = (
                f'<div class="{tile_cls}">{check_badge}{img_tag}'
                f'<div class="fs-fruit-lbl">{item["name"]}</div></div>'
            )
            with f_col:
                st.markdown(card_html, unsafe_allow_html=True)
                if st.button(
                    "Seçili" if is_active else "Seç",
                    key=f"pick_{item['key']}",
                    type="primary" if is_active else "secondary",
                ):
                    st.session_state["selected_fruit"] = item["key"]
                    st.rerun()

    with st.container(border=True):
        st.markdown(
            '<div class="fs-card-head"><span class="fs-step-dot">2</span><span class="fs-card-title">Fotoğraf Yükleyin</span></div>'
            f'<div class="fs-upload-banner">{ICON_UPLOAD}'
            '<p class="fs-upload-hint">Fotoğrafınızı buraya sürükleyin veya dosya seçin</p></div>',
            unsafe_allow_html=True,
        )
        extension_list = sorted(ext.lstrip(".") for ext in ALLOWED_EXTENSIONS)
        uploaded_file = st.file_uploader(
            "Fotoğraf yükle",
            type=extension_list,
            label_visibility="collapsed",
        )
        st.markdown(
            '<div style="text-align:center;font-size:0.72rem;color:#6E7E74;margin-top:0.2rem;">JPG, PNG, BMP, WEBP (Maks. 10 MB)</div>',
            unsafe_allow_html=True,
        )

    preset = FRUIT_PRESETS[selected_key]
    with st.expander("Gelişmiş Ayarlar", expanded=False):
        v_drop = st.slider(
            "Parlaklık sapması",
            min_value=10,
            max_value=150,
            value=preset["v_drop"],
            key=f"v_drop_{selected_key}",
        )
        h_delta = st.slider(
            "Renk (ton) sapması",
            min_value=3,
            max_value=40,
            value=preset["h_delta"],
            key=f"h_delta_{selected_key}",
        )
        min_defect_area = st.slider(
            "Minimum kusur alanı (piksel)",
            min_value=10,
            max_value=1000,
            value=100,
        )
        kernel_size = st.select_slider(
            "Temizleme çekirdeği boyutu",
            options=[3, 5, 7, 9],
            value=5,
        )

result = None
decode_error = None
if uploaded_file is not None:
    try:
        image_bgr = decode_uploaded_image(uploaded_file.getvalue())
        result = analyze_fruit_image(
            image_bgr,
            v_drop=v_drop,
            h_delta=h_delta,
            min_defect_area=min_defect_area,
            morph_kernel_size=kernel_size,
        )
    except ValueError as err:
        decode_error = str(err)

with right_col:
    with st.container(border=True):
        now_label = format_turkish_now()
        res_head_html = (
            '<div class="fs-res-header">'
            f'<div class="fs-res-title-wrap"><span class="fs-res-icon">{ICON_PULSE}</span>'
            '<span class="fs-res-title">Analiz Sonucu</span></div>'
            f'<span class="fs-res-date">{ICON_CALENDAR} {now_label}</span>'
            "</div>"
        )
        st.markdown(res_head_html, unsafe_allow_html=True)

        if decode_error:
            st.error(f"Görsel okunamadı: {decode_error}")
        elif result is not None and result.fruit_pixels == 0:
            st.warning(
                "Fotoğrafta meyve yüzeyi bulunamadı. Meyvenin arka plandan belirgin şekilde ayrıldığı, düz arka planlı bir fotoğraf deneyin."
            )
            st.image(result.original_rgb, caption="Yüklenen fotoğraf", width="stretch")
        elif result is not None:
            healthy_pct = max(0.0, 100.0 - result.defect_percentage)
            healthy_px = max(0, result.fruit_pixels - result.defect_pixels)
            orig_uri = array_to_data_uri(result.original_rgb, max_size=420, is_rgb=True)
            proc_uri = array_to_data_uri(result.annotated_rgb, max_size=420, is_rgb=True)
            donut_svg = build_donut_svg(result.defect_percentage)

            main_grid_html = (
                '<div class="fs-main-grid">'
                f'<div class="fs-img-box"><span class="fs-img-pill">Orijinal Görüntü</span><img src="{orig_uri}" alt="Orijinal Görüntü" /></div>'
                f'<div class="fs-img-box"><span class="fs-img-pill">Tespit Edilen Kusurlar</span><img src="{proc_uri}" alt="Tespit Edilen Kusurlar" /></div>'
                f'<div class="fs-donut-box">{donut_svg}'
                '<div class="fs-legend-list">'
                f'<div class="fs-legend-row"><span class="fs-legend-left"><span class="fs-swatch" style="background:#E5483B;"></span>Kusurlu Alan</span><span class="fs-legend-val">{format_percent(result.defect_percentage)}</span></div>'
                f'<div class="fs-legend-row"><span class="fs-legend-left"><span class="fs-swatch" style="background:#2D7A46;"></span>Sağlam Alan</span><span class="fs-legend-val">{format_percent(healthy_pct)}</span></div>'
                "</div></div>"
                "</div>"
            )
            st.markdown(main_grid_html, unsafe_allow_html=True)

            stats_html = (
                '<div class="fs-stats-row">'
                f'<div class="fs-stat-tile" style="background:#EDF6EE;"><span class="fs-stat-circle" style="background:#D8ECD9;">{ICON_LEAF}</span>'
                f'<div><div class="fs-stat-k">Sağlam Alan</div><div class="fs-stat-v">{format_percent(healthy_pct)}</div><div class="fs-stat-px">{healthy_px:,} piksel</div></div></div>'
                f'<div class="fs-stat-tile" style="background:#FDF0EE;"><span class="fs-stat-circle" style="background:#F9DBD7;">{ICON_WARN}</span>'
                f'<div><div class="fs-stat-k">Kusurlu Alan</div><div class="fs-stat-v">{format_percent(result.defect_percentage)}</div><div class="fs-stat-px">{result.defect_pixels:,} piksel</div></div></div>'
                f'<div class="fs-stat-tile" style="background:#FAF5E8;"><span class="fs-stat-circle" style="background:#F1E6C8;">{ICON_LAYERS}</span>'
                f'<div><div class="fs-stat-k">Tespit Edilen Kusur Sayısı</div><div class="fs-stat-v">{result.defect_count}</div><div class="fs-stat-px">Yüzey: {result.fruit_pixels:,} px</div></div></div>'
                "</div>"
            )
            st.markdown(stats_html, unsafe_allow_html=True)

            png_bytes = encode_png(result.annotated_rgb)
            if png_bytes:
                st.markdown('<div style="height:0.55rem;"></div>', unsafe_allow_html=True)
                st.download_button(
                    label="İşlenmiş Görüntüyü İndir (PNG)",
                    data=png_bytes,
                    file_name=f"fruitscan_{selected_key}_sonuc.png",
                    mime="image/png",
                )
        else:
            empty_grid_html = (
                '<div class="fs-main-grid">'
                '<div class="fs-img-box"><span class="fs-img-pill">Orijinal Görüntü</span><div class="fs-empty-note">Fotoğraf bekleniyor</div></div>'
                '<div class="fs-img-box"><span class="fs-img-pill">Tespit Edilen Kusurlar</span><div class="fs-empty-note">Analiz bekleniyor</div></div>'
                '<div class="fs-donut-box">'
                '<svg viewBox="0 0 124 124" class="fs-donut-svg"><circle cx="62" cy="62" r="48" fill="none" stroke="#E4E9E0" stroke-width="13" />'
                '<text x="62" y="64" text-anchor="middle" font-size="16" font-weight="700" fill="#7C8D82">—</text></svg>'
                '<div class="fs-legend-list">'
                '<div class="fs-legend-row"><span class="fs-legend-left"><span class="fs-swatch" style="background:#E5483B;"></span>Kusurlu Alan</span><span class="fs-legend-val">—</span></div>'
                '<div class="fs-legend-row"><span class="fs-legend-left"><span class="fs-swatch" style="background:#2D7A46;"></span>Sağlam Alan</span><span class="fs-legend-val">—</span></div>'
                "</div></div>"
                "</div>"
                '<div class="fs-stats-row">'
                f'<div class="fs-stat-tile" style="background:#EDF6EE;"><span class="fs-stat-circle" style="background:#D8ECD9;">{ICON_LEAF}</span><div><div class="fs-stat-k">Sağlam Alan</div><div class="fs-stat-v">—</div></div></div>'
                f'<div class="fs-stat-tile" style="background:#FDF0EE;"><span class="fs-stat-circle" style="background:#F9DBD7;">{ICON_WARN}</span><div><div class="fs-stat-k">Kusurlu Alan</div><div class="fs-stat-v">—</div></div></div>'
                f'<div class="fs-stat-tile" style="background:#FAF5E8;"><span class="fs-stat-circle" style="background:#F1E6C8;">{ICON_LAYERS}</span><div><div class="fs-stat-k">Tespit Edilen Kusur Sayısı</div><div class="fs-stat-v">—</div></div></div>'
                "</div>"
            )
            st.markdown(empty_grid_html, unsafe_allow_html=True)
