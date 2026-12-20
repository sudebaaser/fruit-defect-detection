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

TURKISH_MONTHS = [
    "Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran",
    "Temmuz", "Ağustos", "Eylül", "Ekim", "Kasım", "Aralık",
]

ICON_BRAND_APPLE = (
    '<svg width="30" height="30" viewBox="0 0 32 32" fill="none" stroke="#173F2B" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M16 10.2c-2.5-2.1-7-1.7-8.7 1.6-1.9 3.6-1.2 9.8 2 13.3 1.5 1.7 3.3 2.3 4.8 1.6 1.2-.5 2.6-.5 3.8 0 1.5.7 3.3.1 4.8-1.6 3.2-3.5 3.9-9.7 2-13.3-1.7-3.3-6.2-3.7-8.7-1.6Z"/>'
    '<path d="M16.3 9.4c.3-2.5 2.2-4.6 4.8-5.1-.3 2.6-2.2 4.7-4.8 5.1Z" fill="#719477" stroke="#173F2B" stroke-width="1.5"/>'
    '<path d="M15.8 9.6c-.3-1.9-1.2-3.4-2.5-4.3"/>'
    "</svg>"
)

ICON_PLAY = (
    '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round">'
    '<polygon points="6 4 20 12 6 20 6 4"/>'
    "</svg>"
)

ICON_IMAGE_BTN = (
    '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
    '<rect x="3" y="3" width="18" height="18" rx="3"/>'
    '<circle cx="8.5" cy="8.5" r="1.5"/>'
    '<polyline points="21 15 16 10 5 21"/>'
    "</svg>"
)

ICON_ARROW_RIGHT = (
    '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">'
    '<line x1="5" y1="12" x2="19" y2="12"/>'
    '<polyline points="13 6 19 12 13 18"/>'
    "</svg>"
)

ICON_LEAF_SM = (
    '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#173F2B" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M11 20A7 7 0 0 1 9.8 6.1C15.5 5 17 4.48 19 2c1 2 2 4.18 2 8 0 5.5-4.78 10-10 10Z"/>'
    '<path d="M2 21c0-3 1.85-5.36 5.08-6C9.5 14.52 12 13 13 12"/>'
    "</svg>"
)

ICON_TARGET = (
    '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#173F2B" '
    'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
    '<circle cx="12" cy="12" r="8"/>'
    '<circle cx="12" cy="12" r="3"/>'
    '<line x1="12" y1="2" x2="12" y2="5"/>'
    '<line x1="12" y1="19" x2="12" y2="22"/>'
    '<line x1="2" y1="12" x2="5" y2="12"/>'
    '<line x1="19" y1="12" x2="22" y2="12"/>'
    "</svg>"
)

ICON_LAYERS = (
    '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#173F2B" '
    'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
    '<polygon points="12 2 2 7 12 12 22 7 12 2"/>'
    '<polyline points="2 17 12 22 22 17"/>'
    '<polyline points="2 12 12 17 22 12"/>'
    "</svg>"
)

ICON_BOLT = (
    '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#173F2B" '
    'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
    '<polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/>'
    "</svg>"
)

ICON_CHECK_DARK = (
    '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="#173F2B" '
    'stroke-width="3" stroke-linecap="round" stroke-linejoin="round">'
    '<polyline points="20 6 9 17 4 12"/>'
    "</svg>"
)

ICON_UPLOAD = (
    '<svg width="30" height="30" viewBox="0 0 24 24" fill="none" stroke="#173F2B" '
    'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M4 14.899A7 7 0 1 1 15.71 8h1.79a4.5 4.5 0 0 1 2.5 8.242"/>'
    '<path d="M12 12v9"/>'
    '<path d="m16 16-4-4-4 4"/>'
    "</svg>"
)

ICON_WARN = (
    '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#A52D35" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/>'
    '<line x1="12" y1="9" x2="12" y2="13"/>'
    '<line x1="12" y1="17" x2="12.01" y2="17"/>'
    "</svg>"
)

ICON_SHIELD = (
    '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#173F2B" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>'
    '<path d="m9 12 2 2 4-4"/>'
    "</svg>"
)

FRUIT_ICONS = {
    "apple": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" '
        'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M12 8.5c-1.8-1.5-5-1.2-6.2 1.2-1.4 2.7-.8 7.2 1.5 9.8 1.1 1.2 2.4 1.6 3.5 1.1.8-.3 1.6-.3 2.4 0 1.1.5 2.4.1 3.5-1.1 2.3-2.6 2.9-7.1 1.5-9.8-1.2-2.4-4.4-2.7-6.2-1.2Z"/>'
        '<path d="M12 8c.2-1.9 1.5-3.4 3.4-3.8"/>'
        "</svg>"
    ),
    "pear": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" '
        'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M12 6c-1.8 0-3 1.8-3.4 4.2-.4 2.1-2.6 3.6-2.6 6.1 0 2.7 2.5 4.7 6 4.7s6-2 6-4.7c0-2.5-2.2-4-2.6-6.1C15 7.8 13.8 6 12 6Z"/>'
        '<path d="M12 6V3.5"/>'
        "</svg>"
    ),
    "banana": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" '
        'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M4 16c4 4 12 3 15.5-3.5C21 9.5 20.5 6 19 4.5c-.5 3.5-2.5 7-6.5 9-3 1.5-6 1.5-8.5 2.5Z"/>'
        "</svg>"
    ),
    "tomato": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" '
        'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="12" cy="13.5" r="7"/>'
        '<path d="M12 6.5V4"/>'
        '<path d="M9 7.2c1.2.8 2.2.8 3 0 .8.8 1.8.8 3 0"/>'
        "</svg>"
    ),
}

FRUITS = [
    {"key": "apple", "name": "Elma", "image": "card_apple.jpg", "bar": "#7D2028"},
    {"key": "pear", "name": "Armut", "image": "card_pear.jpg", "bar": "#737C35"},
    {"key": "banana", "name": "Muz", "image": "card_banana.jpg", "bar": "#D19D37"},
    {"key": "tomato", "name": "Domates", "image": "card_tomato.jpg", "bar": "#A14228"},
]
FRUIT_NAMES = {item["key"]: item["name"] for item in FRUITS}
VALID_PAGES = {"home", "analyze"}


@st.cache_data(show_spinner=False)
def load_asset_data_uri(filename):
    path = ASSETS_DIR / filename
    if not path.exists():
        return ""
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def array_to_data_uri(image_array, max_size=400, is_rgb=True):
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


def encode_png(image_rgb):
    ok, encoded = cv2.imencode(".png", cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))
    return encoded.tobytes() if ok else b""


def build_donut_svg(defect_pct):
    clamped = max(0.0, min(100.0, float(defect_pct)))
    radius = 50
    circumference = 2.0 * 3.14159265 * radius
    defect_len = (clamped / 100.0) * circumference
    healthy_len = circumference - defect_len
    label = format_percent(clamped)
    return (
        '<svg viewBox="0 0 132 132" class="fs-donut-svg">'
        f'<circle cx="66" cy="66" r="{radius}" fill="none" stroke="#173F2B" stroke-width="13" />'
        f'<circle cx="66" cy="66" r="{radius}" fill="none" stroke="#A52D35" stroke-width="13" '
        f'stroke-dasharray="{defect_len:.2f} {healthy_len:.2f}" transform="rotate(-90 66 66)" />'
        f'<text x="66" y="64" text-anchor="middle" font-size="21" font-weight="700" fill="#292D25">{label}</text>'
        '<text x="66" y="81" text-anchor="middle" font-size="10" font-weight="600" fill="#5D665C">Kusurlu Alan</text>'
        "</svg>"
    )


def render_fruit_cards_html(target_page, selected_fruit, compact=False):
    cards = [f'<div class="fs-fruit-grid {"compact" if compact else ""}">']
    for item in FRUITS:
        key = item["key"]
        is_active = key == selected_fruit
        img_uri = load_asset_data_uri(item["image"])
        active_cls = " active" if is_active else ""
        check_html = f'<span class="fs-card-check">{ICON_CHECK_DARK}</span>' if is_active else ""
        img_html = f'<img src="{img_uri}" alt="{item["name"]}" class="fs-card-img" />' if img_uri else ""
        cards.append(
            f'<a href="?page={target_page}&fruit={key}" target="_self" class="fs-fruit-card{active_cls}">'
            f'{check_html}'
            f'<div class="fs-card-media">{img_html}</div>'
            f'<div class="fs-card-footer" style="background-color:{item["bar"]};">'
            f'{FRUIT_ICONS[key]}<span>{item["name"]}</span>'
            "</div></a>"
        )
    cards.append("</div>")
    return "".join(cards)


def render_bottom_wave():
    wave = (
        '<div class="fs-wave-wrap">'
        '<svg viewBox="0 0 1440 120" preserveAspectRatio="none" class="fs-wave-svg">'
        '<path d="M0,78 C240,120 480,35 760,72 C1040,108 1240,42 1440,58 L1440,120 L0,120 Z" fill="#DDE8CF" opacity="0.65"/>'
        '<path d="M0,92 C280,55 560,115 900,82 C1160,56 1320,84 1440,68 L1440,120 L0,120 Z" fill="#173F2B" opacity="0.88"/>'
        "</svg></div>"
    )
    st.markdown(wave, unsafe_allow_html=True)


st.set_page_config(
    page_title="FruitScan | Meyve Kalite Analiz Sistemi",
    layout="wide",
    initial_sidebar_state="collapsed",
)

qp = st.query_params
page_param = str(qp.get("page", "home")).lower()
current_page = page_param if page_param in VALID_PAGES else "home"

fruit_param = str(qp.get("fruit", "")).lower()
if fruit_param in FRUIT_NAMES:
    st.session_state["selected_fruit"] = fruit_param
elif "selected_fruit" not in st.session_state:
    st.session_state["selected_fruit"] = "apple"

selected_fruit = st.session_state["selected_fruit"]
selected_fruit_name = FRUIT_NAMES[selected_fruit]

CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:ital,wght@0,500;0,600;0,700;1,500;1,600&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');
html, body, .stApp {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    color: #292D25;
}
#MainMenu, footer, header[data-testid="stHeader"],
section[data-testid="stSidebar"], [data-testid="collapsedControl"] {
    display: none !important;
}
.stApp {
    background:
        radial-gradient(circle at 80% 24%, rgba(221, 232, 207, 0.72) 0%, rgba(221, 232, 207, 0) 44%),
        radial-gradient(circle at 18% 72%, rgba(229, 192, 91, 0.16) 0%, rgba(250, 247, 237, 0) 48%),
        linear-gradient(135deg, #FAF7ED 0%, #F7F4E6 52%, #EDF2E4 100%);
    min-height: 100vh;
}
.block-container, [data-testid="stMainBlockContainer"] {
    max-width: 1240px !important;
    padding: 0 2rem 0 2rem !important;
}
@keyframes fsFadeUp {
    from { opacity: 0; transform: translateY(8px); }
    to { opacity: 1; transform: translateY(0); }
}
@keyframes fsScanBeam {
    0% { top: 16%; opacity: 0; }
    15% { opacity: 0.75; }
    85% { opacity: 0.75; }
    100% { top: 82%; opacity: 0; }
}
.fs-topnav {
    display: flex;
    align-items: center;
    justify-content: space-between;
    background-color: #FFFFFF;
    width: 100vw;
    margin-left: calc(50% - 50vw);
    margin-bottom: 1.25rem;
    padding: 0.88rem max(2.2rem, calc(50vw - 600px));
    border-bottom: 1px solid rgba(23, 63, 43, 0.09);
    box-shadow: 0 2px 14px rgba(23, 63, 43, 0.04);
    animation: fsFadeUp 0.4s ease-out;
}
.fs-brand-link {
    display: inline-flex;
    align-items: center;
    gap: 0.6rem;
    text-decoration: none !important;
}
.fs-brand-word {
    font-family: 'Playfair Display', Georgia, serif !important;
    font-size: 1.52rem;
    font-weight: 700;
    color: #173F2B;
    letter-spacing: -0.3px;
}
.fs-brand-divider {
    width: 1px;
    height: 18px;
    background-color: rgba(41, 45, 37, 0.22);
    margin: 0 0.15rem;
}
.fs-brand-tag {
    font-size: 0.8rem;
    font-weight: 500;
    color: #5B6357;
    white-space: nowrap;
}
.fs-nav-links {
    display: flex;
    align-items: center;
    gap: 1.75rem;
}
.fs-nav-link {
    text-decoration: none !important;
    font-size: 0.9rem;
    font-weight: 500;
    color: #464E43 !important;
    padding: 0.3rem 0.05rem;
    border-bottom: 2px solid transparent;
    white-space: nowrap;
    transition: color 0.18s ease, border-color 0.18s ease;
}
.fs-nav-link:hover {
    color: #173F2B !important;
}
.fs-nav-link.active {
    color: #173F2B !important;
    font-weight: 700;
    border-bottom-color: #173F2B;
}
.fs-nav-cta {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    background-color: #173F2B;
    color: #FFFFFF !important;
    text-decoration: none !important;
    font-size: 0.85rem;
    font-weight: 600;
    padding: 0.56rem 1.25rem;
    border-radius: 999px;
    white-space: nowrap;
    box-shadow: 0 6px 16px rgba(23, 63, 43, 0.18);
    transition: background-color 0.2s ease, transform 0.2s ease;
}
.fs-nav-cta:hover {
    background-color: #1F5239;
    transform: translateY(-1px);
}
.fs-hero {
    display: grid;
    grid-template-columns: 1.12fr 0.88fr;
    align-items: center;
    gap: 1.5rem;
    padding: 0.2rem 0 0.6rem 0;
    animation: fsFadeUp 0.5s ease-out;
}
@media (max-width: 1020px) {
    .fs-brand-tag, .fs-brand-divider { display: none; }
}
@media (max-width: 660px) {
    .fs-hero { grid-template-columns: 1fr; }
    .fs-nav-links { gap: 0.9rem; }
}
.fs-eyebrow {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    background-color: rgba(221, 232, 207, 0.62);
    border: 1px solid rgba(23, 63, 43, 0.10);
    color: #173F2B;
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.9px;
    text-transform: uppercase;
    padding: 0.34rem 0.85rem;
    border-radius: 999px;
    margin-bottom: 0.85rem;
}
.stMarkdown h1.fs-hero-title, h1.fs-hero-title {
    font-family: 'Playfair Display', Georgia, serif !important;
    font-size: clamp(2.25rem, 3.6vw, 3.25rem) !important;
    font-weight: 600 !important;
    line-height: 1.12 !important;
    letter-spacing: -0.6px !important;
    color: #292D25 !important;
    margin: 0 0 0.8rem 0 !important;
    padding: 0 !important;
}
.stMarkdown h1.fs-hero-title span, h1.fs-hero-title span {
    font-family: 'Playfair Display', Georgia, serif !important;
}
.fs-hero-green {
    color: #173F2B !important;
}
.fs-hero-italic {
    color: #A52D35 !important;
    font-style: italic !important;
    font-weight: 500 !important;
}
.fs-hero-desc {
    font-size: 0.95rem;
    color: #4D5549;
    line-height: 1.58;
    max-width: 450px;
    margin: 0 0 1.2rem 0;
}
.fs-hero-actions {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.75rem;
    margin-bottom: 1.35rem;
}
.fs-btn-primary {
    display: inline-flex;
    align-items: center;
    gap: 0.55rem;
    background-color: #173F2B;
    color: #FFFFFF !important;
    text-decoration: none !important;
    font-size: 0.88rem;
    font-weight: 600;
    padding: 0.72rem 1.45rem;
    border-radius: 999px;
    box-shadow: 0 8px 20px rgba(23, 63, 43, 0.22);
    transition: transform 0.2s ease, background-color 0.2s ease;
}
.fs-btn-primary:hover {
    background-color: #1F5239;
    transform: translateY(-2px);
}
.fs-features {
    display: flex;
    align-items: center;
    gap: 1rem;
    flex-wrap: wrap;
    padding-top: 0.15rem;
}
.fs-feat-item {
    display: flex;
    align-items: center;
    gap: 0.55rem;
    padding-right: 0.95rem;
    border-right: 1px solid rgba(23, 63, 43, 0.14);
}
.fs-feat-item:last-child {
    border-right: none;
    padding-right: 0;
}
.fs-feat-title {
    font-size: 0.82rem;
    font-weight: 700;
    color: #292D25;
    line-height: 1.2;
}
.fs-feat-sub {
    font-size: 0.72rem;
    color: #61695D;
    margin-top: 2px;
}
.fs-hero-visual {
    position: relative;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
}
.fs-hero-img-stage {
    position: relative;
    width: 100%;
    max-width: 440px;
    overflow: hidden;
}
.stMarkdown img.fs-hero-img, img.fs-hero-img {
    width: 100% !important;
    max-width: none !important;
    height: auto !important;
    display: block;
    -webkit-mask-image: radial-gradient(ellipse 68% 68% at 50% 50%, rgba(0,0,0,1) 46%, rgba(0,0,0,0) 94%);
    mask-image: radial-gradient(ellipse 68% 68% at 50% 50%, rgba(0,0,0,1) 46%, rgba(0,0,0,0) 94%);
}
.fs-scan-beam {
    position: absolute;
    left: 48%;
    width: 34%;
    height: 2px;
    background: linear-gradient(90deg, rgba(255,255,255,0) 0%, rgba(255,255,255,0.85) 50%, rgba(255,255,255,0) 100%);
    box-shadow: 0 0 10px rgba(255, 120, 100, 0.65);
    pointer-events: none;
    animation: fsScanBeam 3.8s ease-in-out infinite;
}
.fs-divider-title {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 1.1rem;
    margin: 0.7rem 0 1rem 0;
}
.fs-divider-line {
    height: 1px;
    flex: 1;
    max-width: 240px;
    background: linear-gradient(90deg, rgba(23, 63, 43, 0) 0%, rgba(23, 63, 43, 0.22) 100%);
}
.fs-divider-line.right {
    background: linear-gradient(90deg, rgba(23, 63, 43, 0.22) 0%, rgba(23, 63, 43, 0) 100%);
}
.stMarkdown h2.fs-serif-heading, h2.fs-serif-heading {
    font-family: 'Playfair Display', Georgia, serif !important;
    font-size: 1.65rem !important;
    font-weight: 600 !important;
    color: #292D25 !important;
    margin: 0 !important;
    padding: 0 !important;
}
.fs-fruit-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 1.1rem;
    max-width: 900px;
    margin: 0 auto;
    animation: fsFadeUp 0.6s ease-out;
}
.fs-fruit-grid.compact {
    max-width: 100%;
    gap: 0.85rem;
    margin: 0 0 1.1rem 0;
}
@media (max-width: 620px) {
    .fs-fruit-grid { grid-template-columns: repeat(2, 1fr); }
}
.fs-fruit-card {
    display: flex;
    flex-direction: column;
    text-decoration: none !important;
    border-radius: 15px;
    overflow: hidden;
    background-color: #FFFFFF;
    border: 2px solid #FFFFFF;
    box-shadow: 0 8px 22px rgba(23, 63, 43, 0.09);
    position: relative;
    transition: transform 0.22s ease, box-shadow 0.22s ease, border-color 0.22s ease;
}
.fs-fruit-card:hover {
    transform: translateY(-4px) scale(1.02);
    box-shadow: 0 14px 28px rgba(23, 63, 43, 0.15);
}
.fs-fruit-card.active {
    border-color: #FFFFFF;
    box-shadow: 0 0 0 2px #173F2B, 0 12px 26px rgba(23, 63, 43, 0.16);
}
.fs-card-check {
    position: absolute;
    top: 8px;
    right: 8px;
    width: 23px;
    height: 23px;
    border-radius: 50%;
    background-color: #FFFFFF;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.18);
    z-index: 3;
}
.fs-card-media {
    width: 100%;
    height: 112px;
    overflow: hidden;
    background-color: #EFECE2;
}
.fs-fruit-grid.compact .fs-card-media {
    height: 86px;
}
.stMarkdown img.fs-card-img, img.fs-card-img {
    width: 100% !important;
    height: 100% !important;
    max-width: none !important;
    object-fit: cover !important;
    display: block !important;
    transition: transform 0.3s ease;
}
.fs-fruit-card:hover .fs-card-img {
    transform: scale(1.05);
}
.fs-card-footer {
    padding: 0.52rem 0.7rem;
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 0.42rem;
    color: #FFFFFF;
    font-size: 0.9rem;
    font-weight: 600;
}
.fs-page-header {
    display: flex;
    align-items: flex-end;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.8rem;
    margin-bottom: 1.15rem;
    animation: fsFadeUp 0.45s ease-out;
}
.stMarkdown h1.fs-page-title, h1.fs-page-title {
    font-family: 'Playfair Display', Georgia, serif !important;
    font-size: 2.05rem !important;
    font-weight: 600 !important;
    color: #292D25 !important;
    margin: 0 !important;
    padding: 0 !important;
}
.fs-page-sub {
    font-size: 0.92rem;
    color: #545D51;
    margin: 0.25rem 0 0 0;
}
div[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: rgba(255, 255, 255, 0.94) !important;
    border: 1px solid rgba(23, 63, 43, 0.10) !important;
    border-radius: 18px !important;
    box-shadow: 0 10px 26px rgba(23, 63, 43, 0.05) !important;
}
div[data-testid="stFileUploader"] {
    background-color: #FAF7ED;
    border: 1.6px dashed #719477;
    border-radius: 14px;
    padding: 0.65rem 0.9rem;
}
div[data-testid="stFileUploader"] section {
    background-color: transparent !important;
    border: none !important;
}
div[data-testid="stFileUploader"] button {
    background-color: #173F2B !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 999px !important;
    padding: 0.38rem 1.1rem !important;
    font-weight: 600 !important;
}
div[data-testid="stExpander"] {
    background-color: #FFFFFF;
    border: 1px solid rgba(23, 63, 43, 0.10);
    border-radius: 14px;
}
.fs-res-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 0.9rem;
}
.stMarkdown h2.fs-res-heading, .stMarkdown h3.fs-res-heading, .fs-res-heading {
    font-family: 'Playfair Display', Georgia, serif !important;
    font-size: 1.3rem !important;
    font-weight: 600 !important;
    color: #173F2B !important;
    margin: 0 !important;
    padding: 0 !important;
}
.fs-res-time {
    font-size: 0.78rem;
    color: #636D60;
    font-weight: 500;
}
.fs-analysis-grid {
    display: grid;
    grid-template-columns: minmax(0, 1fr) minmax(0, 1fr) minmax(0, 1.15fr);
    gap: 0.9rem;
    align-items: center;
    margin-bottom: 1rem;
}
@media (max-width: 640px) {
    .fs-analysis-grid { grid-template-columns: 1fr; }
}
.fs-img-frame {
    position: relative;
    background-color: #FFFFFF;
    border: 1px solid rgba(23, 63, 43, 0.12);
    border-radius: 14px;
    height: 225px;
    overflow: hidden;
    display: flex;
    align-items: center;
    justify-content: center;
}
.fs-img-frame img {
    width: 100% !important;
    height: 100% !important;
    object-fit: contain !important;
    display: block;
}
.fs-img-tag {
    position: absolute;
    top: 8px;
    left: 8px;
    background-color: rgba(250, 247, 237, 0.95);
    border: 1px solid rgba(23, 63, 43, 0.10);
    color: #292D25;
    font-size: 0.72rem;
    font-weight: 700;
    padding: 0.22rem 0.6rem;
    border-radius: 8px;
}
.fs-donut-wrap {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 0.6rem;
    padding: 0.4rem;
}
.fs-donut-svg {
    width: 122px;
    height: 122px;
}
.fs-legend-bar {
    display: flex;
    gap: 0.85rem;
    font-size: 0.78rem;
    font-weight: 600;
    color: #292D25;
    white-space: nowrap;
}
.fs-dot {
    width: 9px;
    height: 9px;
    border-radius: 3px;
    display: inline-block;
    margin-right: 0.3rem;
}
.fs-metrics-row {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.85rem;
    margin-bottom: 1rem;
}
@media (max-width: 640px) {
    .fs-metrics-row { grid-template-columns: 1fr; }
}
.fs-metric-box {
    border-radius: 14px;
    padding: 0.9rem 1.05rem;
    display: flex;
    align-items: center;
    gap: 0.75rem;
    border: 1px solid rgba(23, 63, 43, 0.08);
}
.fs-metric-ico {
    width: 38px;
    height: 38px;
    border-radius: 11px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}
.fs-metric-lbl {
    font-size: 0.76rem;
    font-weight: 600;
    color: #525B4E;
}
.fs-metric-val {
    font-size: 1.42rem;
    font-weight: 700;
    color: #292D25;
    line-height: 1.15;
}
.fs-metric-sub {
    font-size: 0.72rem;
    color: #6B7467;
    margin-top: 2px;
}
.fs-wave-wrap {
    position: relative;
    width: 100vw;
    margin-left: calc(50% - 50vw);
    margin-top: 1.4rem;
    height: 70px;
    pointer-events: none;
    overflow: hidden;
}
.fs-wave-svg {
    width: 100%;
    height: 100%;
    display: block;
}
.stDownloadButton button {
    background-color: #173F2B !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 999px !important;
    padding: 0.48rem 1.25rem !important;
    font-weight: 600 !important;
}
.stDownloadButton button:hover {
    background-color: #1F5239 !important;
}
</style>"""

st.markdown(CSS, unsafe_allow_html=True)

nav_items = [
    ("home", "Ana Sayfa"),
    ("analyze", "Analiz"),
]
nav_links_html = "".join(
    f'<a href="?page={key}&fruit={selected_fruit}" target="_self" '
    f'class="fs-nav-link{" active" if key == current_page else ""}">{label}</a>'
    for key, label in nav_items
)
navbar_html = (
    '<nav class="fs-topnav">'
    f'<a href="?page=home&fruit={selected_fruit}" target="_self" class="fs-brand-link">'
    f'{ICON_BRAND_APPLE}<span class="fs-brand-word">FruitScan</span>'
    '<span class="fs-brand-divider"></span>'
    '<span class="fs-brand-tag">Meyve Kalite Analiz Sistemi</span></a>'
    f'<div class="fs-nav-links">{nav_links_html}</div>'
    f'<a href="?page=analyze&fruit={selected_fruit}" target="_self" class="fs-nav-cta">'
    f'{ICON_PLAY}<span>Analize Başla</span></a>'
    "</nav>"
)
st.markdown(navbar_html, unsafe_allow_html=True)

if current_page == "home":
    hero_uri = load_asset_data_uri("hero_apple_scan.jpg")
    hero_img_tag = f'<img src="{hero_uri}" alt="Temsili meyve tarama görseli" class="fs-hero-img" />' if hero_uri else ""
    hero_html = (
        '<section class="fs-hero">'
        '<div>'
        f'<div class="fs-eyebrow">{ICON_LEAF_SM}<span>GÖRÜNTÜ İŞLEME İLE KALİTE KONTROLÜ</span></div>'
        '<h1 class="fs-hero-title">Meyvelerde<br/><span class="fs-hero-green">Yüzey Kusuru</span> '
        '<span class="fs-hero-italic">Analizi</span></h1>'
        '<p class="fs-hero-desc">Görüntü işleme teknikleriyle meyvelerdeki çürük ve lekeli bölgeleri '
        'tespit edin, kusurlu alan yüzdesini anında öğrenin.</p>'
        '<div class="fs-hero-actions">'
        f'<a href="?page=analyze&fruit={selected_fruit}" target="_self" class="fs-btn-primary">'
        f'{ICON_IMAGE_BTN}<span>Analize Başla</span>{ICON_ARROW_RIGHT}</a>'
        '</div>'
        '<div class="fs-features">'
        f'<div class="fs-feat-item">{ICON_TARGET}<div><div class="fs-feat-title">Kusur Tespiti</div><div class="fs-feat-sub">Çürük ve lekeli bölgeleri bulur</div></div></div>'
        f'<div class="fs-feat-item">{ICON_LAYERS}<div><div class="fs-feat-title">Yüzde Hesaplama</div><div class="fs-feat-sub">Kusurlu alan oranını çıkarır</div></div></div>'
        f'<div class="fs-feat-item">{ICON_BOLT}<div><div class="fs-feat-title">Hızlı Analiz</div><div class="fs-feat-sub">Saniyeler içinde sonuç verir</div></div></div>'
        '</div>'
        '</div>'
        '<div class="fs-hero-visual">'
        f'<div class="fs-hero-img-stage">{hero_img_tag}<div class="fs-scan-beam"></div></div>'
        '</div>'
        '</section>'
    )
    st.markdown(hero_html, unsafe_allow_html=True)

    st.markdown(
        '<div class="fs-divider-title"><span class="fs-divider-line"></span>'
        '<h2 class="fs-serif-heading">Meyve Türünü Seç</h2>'
        '<span class="fs-divider-line right"></span></div>',
        unsafe_allow_html=True,
    )
    st.markdown(render_fruit_cards_html("home", selected_fruit, compact=False), unsafe_allow_html=True)

elif current_page == "analyze":
    st.markdown(
        '<div class="fs-page-header"><div>'
        f'<h1 class="fs-page-title">Yüzey Kusuru Analizi · {selected_fruit_name}</h1>'
        '<p class="fs-page-sub">Meyve profilini seçin, bilgisayarınızdan fotoğraf yükleyin ve gerçek piksel analizini inceleyin.</p>'
        '</div></div>',
        unsafe_allow_html=True,
    )
    st.markdown(render_fruit_cards_html("analyze", selected_fruit, compact=True), unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown(
            f'<div style="display:flex;align-items:center;gap:0.75rem;margin-bottom:0.7rem;">{ICON_UPLOAD}'
            '<div><div style="font-weight:700;font-size:1rem;color:#292D25;">Fotoğraf Yükleyin</div>'
            '<div style="font-size:0.82rem;color:#5D665C;">Düz arka planlı meyve fotoğrafınızı sürükleyip bırakın veya seçin (JPG, PNG, BMP, WEBP · Maks. 10 MB).</div></div></div>',
            unsafe_allow_html=True,
        )
        extension_list = sorted(ext.lstrip(".") for ext in ALLOWED_EXTENSIONS)
        uploaded_file = st.file_uploader(
            "Fotoğraf seçin",
            type=extension_list,
            label_visibility="collapsed",
        )

    preset = FRUIT_PRESETS[selected_fruit]
    with st.expander("Gelişmiş Ayarlar", expanded=False):
        c1, c2 = st.columns(2, gap="large")
        with c1:
            v_drop = st.slider(
                "Parlaklık sapması",
                min_value=10,
                max_value=150,
                value=preset["v_drop"],
                key=f"v_drop_{selected_fruit}",
            )
            min_defect_area = st.slider(
                "Minimum kusur alanı (piksel)",
                min_value=10,
                max_value=1000,
                value=100,
            )
        with c2:
            h_delta = st.slider(
                "Renk (ton) sapması",
                min_value=3,
                max_value=40,
                value=preset["h_delta"],
                key=f"h_delta_{selected_fruit}",
            )
            kernel_size = st.select_slider(
                "Temizleme çekirdeği boyutu",
                options=[3, 5, 7, 9],
                value=5,
            )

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
            st.error(f"Görsel okunamadı: {err}")
            result = None

        if result is not None and result.fruit_pixels == 0:
            st.warning(
                "Fotoğrafta meyve yüzeyi bulunamadı. Meyvenin arka plandan belirgin şekilde ayrıldığı, düz arka planlı bir fotoğraf deneyin."
            )
            st.image(result.original_rgb, caption="Yüklenen fotoğraf", width="stretch")
        elif result is not None:
            healthy_pct = max(0.0, 100.0 - result.defect_percentage)
            healthy_px = max(0, result.fruit_pixels - result.defect_pixels)
            orig_uri = array_to_data_uri(result.original_rgb, max_size=440, is_rgb=True)
            proc_uri = array_to_data_uri(result.annotated_rgb, max_size=440, is_rgb=True)
            donut_svg = build_donut_svg(result.defect_percentage)

            with st.container(border=True):
                st.markdown(
                    '<div class="fs-res-top">'
                    f'<h2 class="fs-res-heading">Analiz Sonucu · {selected_fruit_name}</h2>'
                    f'<span class="fs-res-time">{format_turkish_now()}</span></div>',
                    unsafe_allow_html=True,
                )
                grid_html = (
                    '<div class="fs-analysis-grid">'
                    f'<div class="fs-img-frame"><span class="fs-img-tag">Orijinal Görüntü</span><img src="{orig_uri}" alt="Orijinal Görüntü" /></div>'
                    f'<div class="fs-img-frame"><span class="fs-img-tag">İşlenmiş Görüntü</span><img src="{proc_uri}" alt="İşlenmiş Görüntü" /></div>'
                    f'<div class="fs-donut-wrap">{donut_svg}'
                    '<div class="fs-legend-bar">'
                    f'<span><span class="fs-dot" style="background:#A52D35;"></span>Kusurlu: {format_percent(result.defect_percentage)}</span>'
                    f'<span><span class="fs-dot" style="background:#173F2B;"></span>Sağlam: {format_percent(healthy_pct)}</span>'
                    '</div></div></div>'
                )
                st.markdown(grid_html, unsafe_allow_html=True)

                metrics_html = (
                    '<div class="fs-metrics-row">'
                    f'<div class="fs-metric-box" style="background:#EEF5EC;"><span class="fs-metric-ico" style="background:#DDE8CF;">{ICON_SHIELD}</span>'
                    f'<div><div class="fs-metric-lbl">Sağlam Görünen Alan</div><div class="fs-metric-val">{format_percent(healthy_pct)}</div><div class="fs-metric-sub">{healthy_px:,} piksel</div></div></div>'
                    f'<div class="fs-metric-box" style="background:#FBEFEE;"><span class="fs-metric-ico" style="background:#F5D7D5;">{ICON_WARN}</span>'
                    f'<div><div class="fs-metric-lbl">Kusurlu Alan</div><div class="fs-metric-val" style="color:#A52D35;">{format_percent(result.defect_percentage)}</div><div class="fs-metric-sub">{result.defect_pixels:,} piksel</div></div></div>'
                    f'<div class="fs-metric-box" style="background:#FAF5E4;"><span class="fs-metric-ico" style="background:#EFE2B6;">{ICON_LAYERS}</span>'
                    f'<div><div class="fs-metric-lbl">Tespit Edilen Kusur Sayısı</div><div class="fs-metric-val">{result.defect_count}</div><div class="fs-metric-sub">Toplam yüzey: {result.fruit_pixels:,} px</div></div></div>'
                    '</div>'
                )
                st.markdown(metrics_html, unsafe_allow_html=True)

                png_bytes = encode_png(result.annotated_rgb)
                if png_bytes:
                    st.download_button(
                        label="İşlenmiş Görüntüyü İndir (PNG)",
                        data=png_bytes,
                        file_name=f"fruitscan_{selected_fruit}_analiz.png",
                        mime="image/png",
                    )

render_bottom_wave()
