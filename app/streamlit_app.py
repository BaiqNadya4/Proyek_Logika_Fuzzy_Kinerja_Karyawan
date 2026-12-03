import sys, io, base64
from datetime import date
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from fuzzy_engine import (
    evaluate, OUT_X, OUT_MF, RULES, trapesium, segitiga,
    defuzz_5_methods, compare_all_methods, kategori
)
from evaluation_store import get_evaluations, save_evaluation

DATASET_PATH = Path(__file__).resolve().parents[1] / 'data' / 'dataset_karyawan.csv'
DATASET_KARYAWAN = pd.read_csv(DATASET_PATH)
evaluation_history = get_evaluations()

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title='Sistem Informasi Kinerja Karyawan',
    page_icon='📊', layout='wide',
    initial_sidebar_state='expanded',
)

# ── Session state ─────────────────────────────────────────────────────────────
if 'produktivitas' not in st.session_state: st.session_state.produktivitas = 60
if 'kedisiplinan'  not in st.session_state: st.session_state.kedisiplinan  = 65
if 'last_saved_info' not in st.session_state: st.session_state.last_saved_info = None

# ── Data karyawan ─────────────────────────────────────────────────────────────
latest_evaluation_by_name = {}
for evaluation in evaluation_history:
    latest_evaluation_by_name.setdefault(evaluation["employee_name"], evaluation)

k_init = []
for no, row in enumerate(DATASET_KARYAWAN.itertuples(index=False), start=1):
    latest = latest_evaluation_by_name.get(row.nama)
    productivity = latest["productivity"] if latest else int(row.produktivitas)
    discipline = latest["discipline"] if latest else int(row.kedisiplinan)
    result = evaluate(productivity, discipline)
    k_init.append({
        "No": no,
        "Nama": row.nama,
        "Divisi": row.divisi,
        "Produktivitas": productivity,
        "Kedisiplinan": discipline,
        "Nilai Fuzzy": result['score'],
        "Kategori": result['label'],
        "Tanggal": date.fromisoformat(latest["evaluated_on"]).strftime("%d/%m/%Y") if latest else row.tanggal,
    })
st.session_state.karyawan_list = k_init

KARYAWAN = st.session_state.karyawan_list

total    = len(KARYAWAN)
sb_n     = sum(1 for k in KARYAWAN if k['Kategori'] == 'Sangat Baik')
baik_n   = sum(1 for k in KARYAWAN if k['Kategori'] == 'Baik')
cukup_n  = sum(1 for k in KARYAWAN if k['Kategori'] == 'Cukup')
buruk_n  = sum(1 for k in KARYAWAN if k['Kategori'] == 'Buruk')
sedang_n = cukup_n
rendah_n = buruk_n

# ── Helpers ───────────────────────────────────────────────────────────────────
def fig2b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', dpi=130, facecolor=fig.get_facecolor())
    buf.seek(0); s = base64.b64encode(buf.read()).decode()
    plt.close(fig); return s

def gauge_fig(score):
    fig, ax = plt.subplots(figsize=(2.5, 2.5))
    fig.patch.set_facecolor('#1b2d4f'); ax.set_facecolor('#1b2d4f')
    pct = max(0.0, min(1.0, score / 100))
    ax.pie([pct, 1-pct], colors=['#4a7cf7','#243554'],
           startangle=90, counterclock=False,
           wedgeprops=dict(width=0.30, edgecolor='#1b2d4f', linewidth=1.5))
    ax.text(0,  0.08, f"{score:.2f}", ha='center', va='center',
            fontsize=13, fontweight='bold', color='white')
    ax.text(0, -0.22, "/100", ha='center', va='center', fontsize=8.5, color='#94a3b8')
    fig.tight_layout(pad=0); return fig

def line_fig():
    months = ['Mei','Jun','Jul','Agu','Sep','Okt']
    baik   = [13,14,13,16,14,15]
    sedang = [5, 6, 7, 6, 8, 7]
    rendah = [3, 2, 3, 2, 3, 3]
    fig, ax = plt.subplots(figsize=(7.5, 3.0))
    fig.patch.set_facecolor('white'); ax.set_facecolor('white')
    ax.plot(months, baik,   'o-', color='#22c55e', lw=2.5, ms=5.5, label='Baik')
    ax.plot(months, sedang, 'o-', color='#f59e0b', lw=2.5, ms=5.5, label='Cukup')
    ax.plot(months, rendah, 'o-', color='#ef4444', lw=2.5, ms=5.5, label='Buruk')
    ax.set_ylim(0,20); ax.set_yticks(range(0,21,5))
    ax.grid(axis='y', alpha=0.2, ls='--')
    for sp in ['top','right']: ax.spines[sp].set_visible(False)
    ax.spines['left'].set_alpha(0.2); ax.spines['bottom'].set_alpha(0.3)
    ax.tick_params(labelsize=9, colors='#555')
    ax.legend(loc='upper right', framealpha=0, fontsize=8.5)
    fig.tight_layout(pad=0.5); return fig

def agg_fig(result):
    fig, ax = plt.subplots(figsize=(8, 2.8))
    fig.patch.set_facecolor('white'); ax.set_facecolor('white')
    warna_mf = {"Buruk": "#ef4444", "Cukup": "#f59e0b", "Baik": "#22c55e", "Sangat Baik": "#3b82f6"}
    for lbl, mf in OUT_MF.items():
        ax.plot(OUT_X, mf, "--", color=warna_mf[lbl], alpha=0.35, label=f"MF {lbl}")
    ax.fill_between(result['output_x'], result['aggregated'], alpha=0.35, color='#9333ea', label='Daerah Agregasi')
    ax.plot(result['output_x'], result['aggregated'], color='#9333ea', lw=2.2)
    ax.axvline(result['score'], color='#0f172a', ls='-', lw=2.0,
               label=f"Centroid = {result['score']:.2f}")
    ax.set(xlabel='Kinerja Karyawan', ylabel='Derajat Keanggotaan', ylim=(-0.05, 1.05))
    ax.legend(fontsize=8, loc='upper left'); ax.grid(alpha=0.2)
    for sp in ['top','right']: ax.spines[sp].set_visible(False)
    fig.tight_layout(); return fig

def mf_input_fig():
    x = np.linspace(0, 100, 1001)
    fig, ax = plt.subplots(figsize=(8.5, 3.2))
    fig.patch.set_facecolor('white')
    for lbl, mf, c in [
        ('Rendah', trapesium(x, 0, 0, 30, 50),     '#ef4444'),
        ('Sedang', segitiga(x, 30, 50, 70),        '#f59e0b'),
        ('Tinggi', trapesium(x, 50, 70, 100, 100), '#22c55e'),
    ]:
        ax.plot(x, mf, color=c, lw=2.5, label=lbl)
        ax.fill_between(x, mf, alpha=0.1, color=c)
    ax.set(xlabel='Nilai Input (0–100)', ylabel='Derajat Keanggotaan', ylim=(-0.05, 1.05),
           title='Fungsi Keanggotaan Input: Produktivitas & Kedisiplinan')
    ax.legend(fontsize=9); ax.grid(alpha=0.2)
    for sp in ['top','right']: ax.spines[sp].set_visible(False)
    fig.tight_layout(); return fig

def mf_output_fig():
    fig, ax = plt.subplots(figsize=(8.5, 3.2))
    fig.patch.set_facecolor('white')
    out_c = {'Buruk':'#ef4444','Cukup':'#f59e0b','Baik':'#22c55e','Sangat Baik':'#3b82f6'}
    for lbl, mf in OUT_MF.items():
        ax.plot(OUT_X, mf, color=out_c[lbl], lw=2.5, label=lbl)
        ax.fill_between(OUT_X, mf, alpha=0.1, color=out_c[lbl])
    ax.set(xlabel='Nilai Kinerja (0–100)', ylabel='Derajat Keanggotaan', ylim=(-0.05, 1.05),
           title='Fungsi Keanggotaan Output: Kinerja Karyawan')
    ax.legend(fontsize=9); ax.grid(alpha=0.2)
    for sp in ['top','right']: ax.spines[sp].set_visible(False)
    fig.tight_layout(); return fig

def surface_fig():
    x1 = np.linspace(0, 100, 25)
    x2 = np.linspace(0, 100, 25)
    X1, X2 = np.meshgrid(x1, x2)
    Z_out = np.zeros_like(X1)
    for i in range(X1.shape[0]):
        for j in range(X1.shape[1]):
            Z_out[i, j] = evaluate(X1[i, j], X2[i, j])['score']
    fig = plt.figure(figsize=(8, 5.2))
    fig.patch.set_facecolor('white')
    ax = fig.add_subplot(111, projection='3d')
    surf = ax.plot_surface(X1, X2, Z_out, cmap='viridis', edgecolor='none', alpha=0.92)
    ax.set_xlabel('Produktivitas', labelpad=7, fontsize=8.5)
    ax.set_ylabel('Kedisiplinan', labelpad=7, fontsize=8.5)
    ax.set_zlabel('Kinerja Karyawan', labelpad=7, fontsize=8.5)
    ax.set_title('Decision Surface Sistem Fuzzy Kinerja Karyawan', fontweight='bold', fontsize=10)
    ax.view_init(elev=28, azim=-125)
    fig.colorbar(surf, shrink=0.5, aspect=8)
    fig.tight_layout()
    return fig

BADGE_CFG = {
    'Sangat Baik': ('#dbeafe','#2563eb','Sangat Baik'),
    'Baik':        ('#dcfce7','#16a34a','Baik'),
    'Cukup':       ('#fef3c7','#d97706','Cukup'),
    'Buruk':       ('#fee2e2','#dc2626','Buruk'),
}

def badge(k):
    bg, fg, lbl = BADGE_CFG.get(k, ('#fef3c7','#d97706', k))
    return f'<span style="background:{bg};color:{fg};padding:3px 12px;border-radius:20px;font-size:.75rem;font-weight:600">{lbl}</span>'

def cat_color(k):
    return {'Sangat Baik':'#2563eb','Baik':'#22c55e','Cukup':'#f59e0b','Buruk':'#ef4444'}.get(k,'#64748b')

def mf_bars(mf_dict):
    html = ""
    for k, v in mf_dict.items():
        bar = int(v * 100)
        html += f'''<div style="display:flex;align-items:center;justify-content:space-between;padding:5px 0;border-bottom:1px solid #f8fafc">
            <span style="color:#64748b;font-size:.82rem;width:55px">{k}</span>
            <div style="flex:1;margin:0 10px;background:#f1f5f9;border-radius:4px;height:7px">
                <div style="width:{bar}%;background:#4a7cf7;height:7px;border-radius:4px"></div>
            </div>
            <span style="font-weight:600;color:#1b2d4f;font-size:.82rem;width:48px;text-align:right">{v:.4f}</span>
        </div>'''
    return html
    for k, v in mf_dict.items():
        bar = int(v * 100)
        html += f'''<div style="display:flex;align-items:center;justify-content:space-between;padding:5px 0;border-bottom:1px solid #f8fafc">
            <span style="color:#64748b;font-size:.82rem;width:55px">{k}</span>
            <div style="flex:1;margin:0 10px;background:#f1f5f9;border-radius:4px;height:7px">
                <div style="width:{bar}%;background:#4a7cf7;height:7px;border-radius:4px"></div>
            </div>
            <span style="font-weight:600;color:#1b2d4f;font-size:.82rem;width:48px;text-align:right">{v:.4f}</span>
        </div>'''
    return html

# ── Global CSS ────────────────────────────────────────────────────────────────
st.markdown("""<style>
#MainMenu,footer,header{visibility:hidden}
.main .block-container{background:#f0f4fa;padding:1rem 1.5rem 2rem;max-width:100%}

/* ─ Sidebar ─ */
[data-testid="stSidebar"]{background:#1b2d4f!important;min-width:245px!important}
[data-testid="stSidebarContent"]{background:#1b2d4f!important;padding:0 10px!important}
[data-testid="stSidebar"] hr{border-color:rgba(255,255,255,.08)!important;margin:.6rem 0!important}

/* ─ Sidebar Navigation Buttons ─ */
[data-testid="stSidebar"] .stButton {
    margin-bottom: 2px !important;
}
[data-testid="stSidebar"] .stButton button {
    display: flex !important;
    align-items: center !important;
    justify-content: flex-start !important;
    text-align: left !important;
    width: 100% !important;
    padding: 11px 16px !important;
    border-radius: 12px !important;
    margin: 2px 0 !important;
    font-size: 0.90rem !important;
    font-weight: 500 !important;
    cursor: pointer !important;
    transition: all 0.2s ease !important;
    min-height: 44px !important;
    border: none !important;
}

/* Inactive button (secondary) */
[data-testid="stSidebar"] .stButton button[kind="secondary"] {
    background: transparent !important;
    color: #94a3b8 !important;
    box-shadow: none !important;
}
[data-testid="stSidebar"] .stButton button[kind="secondary"]:hover {
    background: rgba(255, 255, 255, 0.08) !important;
    color: #ffffff !important;
    transform: translateX(4px) !important;
}

/* Active button (primary) - warna cyan pill sesuai gambar mockup */
[data-testid="stSidebar"] .stButton button[kind="primary"] {
    background: #0ea5e9 !important;
    color: #ffffff !important;
    font-weight: 700 !important;
    box-shadow: 0 4px 14px rgba(14, 165, 233, 0.45) !important;
}
[data-testid="stSidebar"] .stButton button[kind="primary"]:hover {
    background: #0284c7 !important;
}

/* Teks tombol menu */
[data-testid="stSidebar"] .stButton button p,
[data-testid="stSidebar"] .stButton button div,
[data-testid="stSidebar"] .stButton button span {
    color: inherit !important;
    font-size: 0.90rem !important;
    font-weight: inherit !important;
    margin: 0 !important;
    text-align: left !important;
}

/* ─ Primary button ─ */
.stButton>button, div[data-testid="stFormSubmitButton"]>button {
    cursor: pointer !important;
    transition: all 0.2s ease !important;
}
.stButton>button[kind="primary"], div[data-testid="stFormSubmitButton"]>button {
    background: #4a7cf7 !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    font-size: 0.92rem !important;
    padding: 10px 20px !important;
}
.stButton>button[kind="primary"]:hover, div[data-testid="stFormSubmitButton"]>button:hover {
    background: #3b6cd4 !important;
    box-shadow: 0 4px 12px rgba(74, 124, 247, 0.35) !important;
}
.stButton>button[kind="primary"]:active, div[data-testid="stFormSubmitButton"]>button:active {
    transform: scale(0.98) !important;
}
/* ─ Inputs ─ */
.stTextInput input,.stSelectbox select{border-radius:10px!important}
.stNumberInput input{
    border-radius:10px!important;
    text-align:center!important;
    font-weight:700!important;
    color:#1b2d4f!important;
}
/* ─ Search pill input ─ */
div[data-testid="stTextInput"]:has(input[placeholder*="Cari nama karyawan"]) {
    margin-bottom: 0px !important;
}
div[data-testid="stTextInput"]:has(input[placeholder*="Cari nama karyawan"]) input {
    border-radius: 25px !important;
    background-color: white !important;
    border: 1px solid #e2e8f0 !important;
    box-shadow: 0 1px 4px rgba(0,0,0,0.06) !important;
    padding: 8px 18px !important;
    font-size: 0.88rem !important;
    color: #1b2d4f !important;
    height: 42px !important;
}
div[data-testid="stTextInput"]:has(input[placeholder*="Cari nama karyawan"]) input:focus {
    border-color: #4a7cf7 !important;
    box-shadow: 0 0 0 2px rgba(74, 124, 247, 0.2) !important;
}
/* ─ Popover Notification & Profile Styling ─ */
div[data-testid="stPopover"]>button {
    border-radius: 25px !important;
    background: white !important;
    border: 1px solid #e2e8f0 !important;
    color: #1b2d4f !important;
    font-weight: 600 !important;
    font-size: 0.86rem !important;
    box-shadow: 0 1px 4px rgba(0,0,0,0.06) !important;
    padding: 7px 14px !important;
    height: 42px !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    transition: all 0.2s ease !important;
}
div[data-testid="stPopover"]>button:hover {
    border-color: #4a7cf7 !important;
    color: #4a7cf7 !important;
    box-shadow: 0 2px 8px rgba(74,124,247,0.18) !important;
}
/* ─ Slider ─ */
input[type="range"]{accent-color:#4a7cf7}
/* ─ File uploader ─ */
[data-testid="stFileUploader"]{background:white;border-radius:14px;padding:1rem}
/* ─ Metric ─ */
[data-testid="stMetric"]{background:white;border-radius:16px;padding:1rem 1.2rem;
    box-shadow:0 2px 8px rgba(0,0,0,.05)}
</style>""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
MENU = [
    "👥  Data Karyawan",
    "📋  Penilaian Kinerja",
    "⚙️  Perhitungan Fuzzy Logic",
]

NAV_MAP = {
    "data_karyawan": MENU[0],
    "penilaian": MENU[1],
    "fuzzy": MENU[2],
}

if "nav" in st.query_params:
    nav_val = st.query_params.get("nav")
    if nav_val in NAV_MAP:
        st.session_state.current_page = NAV_MAP[nav_val]
        del st.query_params["nav"]

if "current_page" not in st.session_state or st.session_state.current_page not in MENU:
    st.session_state.current_page = MENU[1]

cur_idx = MENU.index(st.session_state.current_page)

with st.sidebar:
    st.markdown("""
    <div style="padding:1.4rem 1.2rem 1.1rem;border-bottom:1px solid rgba(255,255,255,.08);margin-bottom:.8rem">
        <div style="display:flex;align-items:center;gap:12px">
            <div style="width:42px;height:42px;border-radius:12px;background:linear-gradient(135deg,#0284c7,#38bdf8);display:flex;align-items:center;justify-content:center;font-size:1.3rem;box-shadow:0 4px 12px rgba(2,132,199,0.35);flex-shrink:0">
                📊
            </div>
            <div>
                <div style="color:white;font-weight:800;font-size:0.92rem;line-height:1.25">
                    Sistem Informasi<br>Kinerja Karyawan
                </div>
                <div style="color:#64748b;font-size:0.72rem;margin-top:2px">Evaluasi • Analisis • Peningkatan</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    for m in MENU:
        is_active = (st.session_state.current_page == m)
        if st.button(m, key=f"nav_btn_{m}", use_container_width=True, type="primary" if is_active else "secondary"):
            if st.session_state.current_page != m:
                st.session_state.current_page = m
                st.rerun()

    page = st.session_state.current_page

# ── Top bar ───────────────────────────────────────────────────────────────────
def topbar():
    c_search, c_space, c_user = st.columns([5, 3.5, 2.5])
    with c_search:
        search_query = st.text_input(
            "Cari karyawan",
            placeholder="🔍  Cari nama karyawan...",
            label_visibility="collapsed",
            key="global_search_input",
        )

    with c_user:
        with st.popover("👤 Admin ▾", use_container_width=True):
            st.markdown("""
            <div style="display:flex;align-items:center;gap:10px;margin-bottom:10px">
                <div style="width:38px;height:38px;border-radius:50%;background:#4a7cf7;color:white;
                     display:flex;align-items:center;justify-content:center;font-weight:700;font-size:.95rem">A</div>
                <div>
                    <div style="font-weight:700;color:#1b2d4f;font-size:.92rem">Administrator</div>
                    <div style="color:#64748b;font-size:.76rem">admin@perusahaan.com</div>
                </div>
            </div>
            """, unsafe_allow_html=True)
            st.caption("Jabatan: **HRD Manager** • Akses: **Super Admin**")
            st.divider()
            if st.button("⚙️ Pengaturan Profil", use_container_width=True, key="pop_btn_pengaturan"):
                st.session_state.current_page = MENU[6]
                st.rerun()

    if search_query and search_query.strip():
        q = search_query.strip().lower()
        results = [k for k in KARYAWAN if q in k['Nama'].lower() or q in k['Divisi'].lower()]
        if results:
            res_rows = ""
            for r in results:
                res_rows += f"""<div style="display:flex;justify-content:space-between;align-items:center;padding:8px 12px;border-bottom:1px solid #f1f5f9;font-size:.85rem">
                    <div>
                        <span style="font-weight:600;color:#1b2d4f">{r['Nama']}</span>
                        <span style="color:#64748b;font-size:.78rem;margin-left:6px">({r['Divisi']})</span>
                    </div>
                </div>"""
            st.markdown(f"""
            <div style="background:white;border-radius:14px;box-shadow:0 4px 16px rgba(0,0,0,.08);padding:.6rem .8rem;margin-bottom:1rem;border:1px solid #e2e8f0">
                <div style="padding:4px 8px 8px;font-weight:700;color:#1b2d4f;font-size:.82rem;border-bottom:1px solid #f1f5f9;display:flex;justify-content:space-between">
                    <span>🔍 Hasil Pencarian: "{search_query}"</span>
                    <span style="color:#4a7cf7;font-weight:600">{len(results)} ditemukan</span>
                </div>
                {res_rows}
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div style="background:white;border-radius:14px;box-shadow:0 2px 8px rgba(0,0,0,.05);padding:10px 16px;margin-bottom:1rem;border:1px solid #fee2e2;color:#dc2626;font-size:.85rem">
                ⚠️ Tidak ditemukan karyawan dengan nama atau divisi matching "<strong>{search_query}</strong>"
            </div>
            """, unsafe_allow_html=True)

    return search_query.strip() if search_query else ""

def page_heading(title, subtitle):
    st.markdown(f"""
    <div style="margin-bottom:1.2rem">
        <div style="font-size:1.3rem;font-weight:800;color:#1b2d4f">{title}</div>
        <div style="color:#64748b;font-size:.88rem">{subtitle}</div>
    </div>""", unsafe_allow_html=True)

def card_wrap(content, padding="1.3rem"):
    return f'<div style="background:white;border-radius:16px;padding:{padding};box-shadow:0 2px 10px rgba(0,0,0,.05);margin-bottom:1rem">{content}</div>'

def dark_card(content):
    return f'<div style="background:#1b2d4f;border-radius:16px;padding:1.4rem;color:white;margin-bottom:1rem">{content}</div>'

def card_header(icon, title, btn_text="", btn_dark=False):
    btn = ""
    if btn_text:
        bg = "#4a7cf7"
        btn = f'<div style="background:{bg};color:white;padding:4px 14px;border-radius:20px;font-size:.77rem;cursor:pointer">{btn_text}</div>'
    return f'''<div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:.9rem">
        <div style="font-size:.95rem;font-weight:700;color:#1b2d4f;display:flex;align-items:center;gap:6px">{icon} {title}</div>
        {btn}
    </div>'''

def dark_table_wrap(header_html, table_body):
    return f'''<div style="background:white;border-radius:16px;overflow:hidden;box-shadow:0 2px 10px rgba(0,0,0,.05);margin-bottom:1rem">
        <div style="background:#1b2d4f;color:white;padding:.85rem 1.3rem;display:flex;align-items:center;justify-content:space-between">
            {header_html}
        </div>
        <table style="width:100%;border-collapse:collapse;font-size:.84rem">{table_body}</table>
    </div>'''

TH = "padding:8px 14px;text-align:left;color:#94a3b8;font-weight:600;font-size:.77rem"
TD = "padding:9px 14px"

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════
if page == "__nonexistent_page__":
    topbar()

    # Welcome banner
    st.markdown("""
    <div style="background:linear-gradient(120deg,#dbeafe,#e0f2fe 55%,#f0f9ff);border-radius:20px;
                padding:1.5rem 2rem;margin-bottom:1.3rem;min-height:92px;display:flex;align-items:center;">
        <div>
            <div style="font-size:1.5rem;font-weight:800;color:#1b2d4f;margin-bottom:.3rem">
                🎉 Selamat Datang, Admin!</div>
            <div style="color:#4a6080;font-size:.93rem">
                Kelola dan pantau kinerja karyawan dengan mudah dan efisien.</div>
        </div>
        <div style="margin-left:auto;font-size:4rem;opacity:.5">👩‍💼</div>
    </div>
    """, unsafe_allow_html=True)

    # Metric cards
    for col, icon, label, num, sub, sub_c, bg in zip(
        st.columns(4),
        ['👥','✅','➖','⚠️'],
        ['Total Karyawan','Kinerja Baik','Kinerja Cukup','Kinerja Buruk'],
        [total, baik_n, cukup_n, buruk_n],
        ['5 Data Uji Laporan',
         f'{baik_n*100//total}% dari total',
         f'{cukup_n*100//total}% dari total',
         f'{buruk_n*100//total}% dari total'],
        ['#22c55e','#22c55e','#f59e0b','#ef4444'],
        ['#dbeafe','#dcfce7','#fef3c7','#fee2e2'],
    ):
        with col:
            st.markdown(f"""
            <div style="background:white;border-radius:16px;padding:1.1rem 1.3rem;
                        box-shadow:0 2px 10px rgba(0,0,0,.05);display:flex;align-items:center;gap:.9rem;margin-bottom:.5rem">
                <div style="width:52px;height:52px;border-radius:50%;background:{bg};
                     display:flex;align-items:center;justify-content:center;font-size:1.4rem;flex-shrink:0">{icon}</div>
                <div>
                    <div style="font-size:.82rem;color:#64748b;margin-bottom:.1rem">{label}</div>
                    <div style="font-size:1.9rem;font-weight:800;color:#1b2d4f;line-height:1.1">{num}</div>
                    <div style="font-size:.75rem;color:{sub_c};margin-top:2px">{sub}</div>
                </div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<div style='margin-top:.5rem'></div>", unsafe_allow_html=True)

    # Pre-generate images
    line_b64  = fig2b64(line_fig())
    fuzzy_res = evaluate(st.session_state.produktivitas, st.session_state.kedisiplinan)
    gauge_b64 = fig2b64(gauge_fig(fuzzy_res['score']))
    fl        = fuzzy_res['label']
    fl_c      = cat_color(fl)

    # Recent table rows
    trows = ""
    for k in KARYAWAN[:5]:
        alt = "background:#f8fafc;" if k['No'] % 2 == 0 else ""
        trows += f"""<tr style="{alt}border-bottom:1px solid #f1f5f9">
            <td style="{TD};color:#94a3b8">{k['No']}</td>
            <td style="{TD};font-weight:500;color:#1b2d4f">{k['Nama']}</td>
            <td style="{TD}">{badge(k['Kategori'])}</td>
            <td style="{TD};color:#94a3b8;font-size:.8rem">{k['Tanggal']}</td>
        </tr>"""

    col_chart, col_tbl = st.columns([6, 5])

    with col_chart:
        st.markdown(f"""
        <div style="background:white;border-radius:16px;padding:1.2rem 1.4rem;box-shadow:0 2px 10px rgba(0,0,0,.05);margin-bottom:1rem">
            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:.8rem">
                <div style="font-size:.95rem;font-weight:700;color:#1b2d4f">📈 Grafik Kinerja Karyawan</div>
                <div style="background:#f1f5f9;border-radius:20px;padding:4px 12px;font-size:.77rem;color:#64748b;cursor:pointer">
                    6 Bulan Terakhir ▾</div>
            </div>
            <img src="data:image/png;base64,{line_b64}" style="width:100%;border-radius:8px"/>
        </div>""", unsafe_allow_html=True)

    with col_tbl:
        thead = f"""<div style="font-weight:700;font-size:.93rem">🏆 Penilaian Terbaru</div>
            <a href="?nav=data_karyawan" target="_self" style="background:#4a7cf7;color:white;padding:4px 14px;border-radius:20px;font-size:.77rem;text-decoration:none;font-weight:600;display:inline-block;transition:all 0.2s;cursor:pointer" onmouseover="this.style.background='#3b6cd4';this.style.boxShadow='0 2px 8px rgba(74,124,247,0.4)'" onmouseout="this.style.background='#4a7cf7';this.style.boxShadow='none'">Lihat Semua →</a>"""
        tbody = f"""<thead><tr style="border-bottom:1px solid #f1f5f9">
            <th style="{TH}">No</th><th style="{TH}">Nama Karyawan</th>
            <th style="{TH}">Kategori</th><th style="{TH}">Tanggal</th>
        </tr></thead><tbody>{trows}</tbody>"""
        st.markdown(dark_table_wrap(thead, tbody), unsafe_allow_html=True)

    # Bottom row
    col_f, col_c = st.columns(2)

    with col_f:
        st.markdown(f"""
        <div style="background:#1b2d4f;border-radius:16px;padding:1.4rem;color:white">
            <div style="display:flex;align-items:center;gap:8px;margin-bottom:1.1rem">
                <span style="font-size:1rem">📊</span>
                <span style="font-weight:700;font-size:.93rem">Hasil Evaluasi Fuzzy Logic</span>
            </div>
            <div style="display:flex;align-items:center;gap:1.5rem">
                <img src="data:image/png;base64,{gauge_b64}" style="width:110px;height:110px;flex-shrink:0"/>
                <div>
                    <div style="color:#94a3b8;font-size:.78rem;margin-bottom:.25rem">Kategori</div>
                    <div style="display:flex;align-items:center;gap:6px;margin-bottom:.9rem">
                        <span style="color:{fl_c};font-size:1.2rem">✅</span>
                        <span style="font-size:1.2rem;font-weight:800">{fl}</span>
                    </div>
                    <div style="color:#94a3b8;font-size:.78rem;margin-bottom:.25rem">Aturan Aktif</div>
                    <div style="font-weight:600;font-size:.95rem">📋 {len(fuzzy_res['active_rules'])} Aturan</div>
                </div>
            </div>
        </div>""", unsafe_allow_html=True)

    with col_c:
        st.markdown(f"""
        <div style="background:white;border-radius:16px;padding:1.4rem;box-shadow:0 2px 10px rgba(0,0,0,.05);height:100%">
            <div style="display:flex;align-items:center;gap:8px;margin-bottom:.8rem">
                <span style="font-size:1.3rem">💡</span>
                <span style="font-weight:700;font-size:.93rem;color:#1b2d4f">Kesimpulan</span>
            </div>
            <p style="color:#374151;font-size:.87rem;line-height:1.65;margin:0 0 .8rem">
                Karyawan dengan nilai <strong>{fuzzy_res['score']:.2f}</strong> masuk dalam kategori
                {badge(fl)}, karena memiliki kinerja yang optimal sesuai hasil perhitungan metode Fuzzy Logic.
            </p>
            <div style="text-align:right;font-size:3.5rem;opacity:.55">🏆</div>
        </div>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: DATA KARYAWAN
# ══════════════════════════════════════════════════════════════════════════════
elif page == MENU[0]:
    search_q = topbar()
    page_heading("👥 Data Karyawan", "Daftar nama dan divisi karyawan")

    filtered_karyawan = KARYAWAN
    if search_q:
        sq = search_q.lower()
        filtered_karyawan = [k for k in KARYAWAN if sq in k['Nama'].lower() or sq in k['Divisi'].lower()]

    trows = ""
    for k in filtered_karyawan:
        alt = "background:#f8fafc;" if k['No'] % 2 == 0 else ""
        trows += f"""<tr style="{alt}border-bottom:1px solid #f1f5f9">
            <td style="{TD};color:#94a3b8">{k['No']}</td>
            <td style="{TD};font-weight:500;color:#1b2d4f">{k['Nama']}</td>
            <td style="{TD};color:#374151">{k['Divisi']}</td>
            <td style="{TD};text-align:center;color:#374151">{k['Produktivitas']}</td>
            <td style="{TD};text-align:center;color:#374151">{k['Kedisiplinan']}</td>
        </tr>"""

    thead = f'<div style="font-weight:700;font-size:.93rem">📋 Daftar Karyawan ({len(filtered_karyawan)} data)</div>'
    tbody = f"""<thead><tr style="border-bottom:1px solid #f1f5f9">
        <th style="{TH}">No</th><th style="{TH}">Nama</th><th style="{TH}">Divisi</th>
        <th style="{TH};text-align:center">Produktivitas</th>
        <th style="{TH};text-align:center">Kedisiplinan</th>
    </tr></thead><tbody>{trows}</tbody>"""
    st.markdown(dark_table_wrap(thead, tbody), unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: PENILAIAN KINERJA
# ══════════════════════════════════════════════════════════════════════════════
elif page == MENU[1]:
    topbar()
    page_heading("📋 Penilaian Kinerja", "Masukkan nilai karyawan untuk perhitungan fuzzy logic")

    col_inp, col_res = st.columns([4, 6])

    with col_inp:
        nama_options = [k["Nama"] for k in KARYAWAN]
        nama = st.selectbox(
            "👤 Nama Karyawan",
            nama_options,
            key="input_nama_karyawan",
        )

        nama_data = next(k for k in KARYAWAN if k["Nama"] == nama)

        if st.session_state.get("selected_dataset_name") != nama:
            st.session_state.selected_dataset_name = nama
            st.session_state.produktivitas = int(nama_data["Produktivitas"])
            st.session_state.kedisiplinan = int(nama_data["Kedisiplinan"])
            st.session_state.slider_prod = int(nama_data["Produktivitas"])
            st.session_state.slider_disc = int(nama_data["Kedisiplinan"])
            st.session_state.input_divisi_karyawan = nama_data["Divisi"]
            st.rerun()

        divisi_options = list(dict.fromkeys(k["Divisi"] for k in KARYAWAN))
        divisi = st.selectbox(
            "🏢 Divisi",
            divisi_options,
            index=divisi_options.index(nama_data["Divisi"]),
            key="input_divisi_karyawan",
        )
        tanggal_penilaian = st.date_input(
            "Tanggal penilaian",
            value=date.today(),
            key="tanggal_penilaian",
        )
        st.caption("Setiap penilaian ditambahkan ke riwayat, termasuk penilaian ulang pada bulan yang sama.")
        st.markdown('<div style="color:#1b2d4f;font-size:.88rem;font-weight:600;margin:.7rem 0 .35rem">📈 Produktivitas</div>', unsafe_allow_html=True)
        p_minus, p_value, p_plus = st.columns([1, 2, 1])
        if p_minus.button("−", key="prod_minus", use_container_width=True):
            st.session_state.produktivitas = max(0, int(st.session_state.produktivitas) - 1)
            st.session_state.slider_prod = st.session_state.produktivitas
            st.rerun()
        p = p_value.number_input(
            "Nilai produktivitas",
            min_value=0,
            max_value=100,
            value=int(st.session_state.produktivitas),
            step=1,
            label_visibility="collapsed",
            key="slider_prod",
        )
        if p_plus.button("+", key="prod_plus", use_container_width=True):
            st.session_state.produktivitas = min(100, int(st.session_state.produktivitas) + 1)
            st.session_state.slider_prod = st.session_state.produktivitas
            st.rerun()
        st.session_state.produktivitas = int(p)

        st.markdown('<div style="color:#1b2d4f;font-size:.88rem;font-weight:600;margin:.7rem 0 .35rem">🕐 Kedisiplinan</div>', unsafe_allow_html=True)
        d_minus, d_value, d_plus = st.columns([1, 2, 1])
        if d_minus.button("−", key="disc_minus", use_container_width=True):
            st.session_state.kedisiplinan = max(0, int(st.session_state.kedisiplinan) - 1)
            st.session_state.slider_disc = st.session_state.kedisiplinan
            st.rerun()
        d = d_value.number_input(
            "Nilai kedisiplinan",
            min_value=0,
            max_value=100,
            value=int(st.session_state.kedisiplinan),
            step=1,
            label_visibility="collapsed",
            key="slider_disc",
        )
        if d_plus.button("+", key="disc_plus", use_container_width=True):
            st.session_state.kedisiplinan = min(100, int(st.session_state.kedisiplinan) + 1)
            st.session_state.slider_disc = st.session_state.kedisiplinan
            st.rerun()
        st.session_state.kedisiplinan = int(d)
        
        btn_hitung = st.button("🔍 Hitung Kinerja", use_container_width=True, type="primary", key="btn_hitung_kinerja")
        if btn_hitung:
            st.session_state.produktivitas = p
            st.session_state.kedisiplinan  = d
            calc = evaluate(p, d)
            nama_val = nama.strip() if nama and nama.strip() else f"Karyawan #{len(st.session_state.karyawan_list)+1}"
            
            tgl_penilaian = tanggal_penilaian.isoformat()
            period_month = tanggal_penilaian.strftime("%Y-%m")
            save_evaluation(
                employee_name=nama_val,
                division=divisi,
                period_month=period_month,
                evaluated_on=tgl_penilaian,
                productivity=p,
                discipline=d,
                score=calc['score'],
                category=calc['label'],
            )
            tgl_display = tanggal_penilaian.strftime("%d %b %Y")
            for karyawan in st.session_state.karyawan_list:
                if karyawan["Nama"] == nama_val:
                    karyawan.update({
                        "Divisi": divisi,
                        "Produktivitas": p,
                        "Kedisiplinan": d,
                        "Nilai Fuzzy": calc['score'],
                        "Kategori": calc['label'],
                        "Tanggal": tgl_display,
                    })
                    break
            st.session_state.last_saved_info = {
                "nama": nama_val,
                "divisi": divisi,
                "p": p,
                "d": d,
                "score": calc['score'],
                "label": calc['label'],
                "period": period_month,
            }
            st.toast(f"✅ Penilaian {nama_val} berhasil dihitung dan disimpan untuk {period_month}.", icon="🎉")

    result    = evaluate(p, d)
    gauge_b64 = fig2b64(gauge_fig(result['score']))
    fl        = result['label']
    fl_c      = cat_color(fl)

    with col_res:
        if st.session_state.get('last_saved_info') and 'period' in st.session_state.last_saved_info:
            info = st.session_state.last_saved_info
            st.success(f"🎉 **Hasil dihitung dan tersimpan untuk periode {info['period']}.**\n\nNama: **{info['nama']}** ({info['divisi']}) | Nilai Fuzzy: **{info['score']:.2f}/100** | Kategori: **{info['label']}**")

        st.markdown(f"""
        <div style="background:#1b2d4f;border-radius:16px;padding:1.4rem;color:white;margin-bottom:1rem">
            <div style="font-weight:700;font-size:.93rem;margin-bottom:1rem">📊 Hasil Evaluasi Fuzzy Logic</div>
            <div style="display:flex;align-items:center;gap:1.5rem">
                <img src="data:image/png;base64,{gauge_b64}" style="width:115px;height:115px;flex-shrink:0"/>
                <div>
                    <div style="color:#94a3b8;font-size:.78rem;margin-bottom:.25rem">Kategori Kinerja</div>
                    <div style="font-size:1.3rem;font-weight:800;color:{fl_c};margin-bottom:.7rem">{fl}</div>
                    <div style="color:#94a3b8;font-size:.78rem;margin-bottom:.25rem">Nilai Crisp</div>
                    <div style="font-size:1rem;font-weight:700;margin-bottom:.7rem">{result['score']:.2f} / 100</div>
                    <div style="color:#94a3b8;font-size:.78rem;margin-bottom:.25rem">Aturan Aktif</div>
                    <div style="font-weight:600">📋 {len(result['active_rules'])} aturan terpenuhi</div>
                </div>
            </div>
        </div>""", unsafe_allow_html=True)

        mp, md_m = result['membership_productivity'], result['membership_discipline']
        st.markdown(f"""
        <div style="background:white;border-radius:16px;padding:1.3rem;box-shadow:0 2px 10px rgba(0,0,0,.05);margin-bottom:1rem">
            <div style="font-weight:700;color:#1b2d4f;margin-bottom:1rem">🔢 Derajat Keanggotaan Input</div>
            <div style="display:grid;grid-template-columns:1fr 1fr;gap:1.5rem">
                <div>
                    <div style="font-size:.82rem;color:#64748b;font-weight:600;margin-bottom:.6rem">📈 Produktivitas (nilai: {p})</div>
                    {mf_bars(mp)}
                </div>
                <div>
                    <div style="font-size:.82rem;color:#64748b;font-weight:600;margin-bottom:.6rem">🕐 Kedisiplinan (nilai: {d})</div>
                    {mf_bars(md_m)}
                </div>
            </div>
        </div>""", unsafe_allow_html=True)

        if result['active_rules']:
            rules_html = ""
            for i, rule in enumerate(result['active_rules']):
                alt = "background:#f8fafc;" if i%2==0 else ""
                rules_html += f"""<tr style="{alt}border-bottom:1px solid #f1f5f9">
                    <td style="{TD};font-weight:700;color:#4a7cf7">{rule['Rule']}</td>
                    <td style="{TD};color:#374151">{rule['Produktivitas']}</td>
                    <td style="{TD};color:#374151">{rule['Kedisiplinan']}</td>
                    <td style="{TD};color:#374151">{rule['Output']}</td>
                    <td style="{TD};font-weight:600;color:#4a7cf7">{rule['Alpha']:.4f}</td>
                </tr>"""
            thead = '<div style="font-weight:700;font-size:.88rem">📋 Aturan yang Aktif</div>'
            tbody = f"""<thead><tr style="border-bottom:1px solid #f1f5f9">
                <th style="{TH}">Kode</th><th style="{TH}">Produktivitas</th><th style="{TH}">Kedisiplinan</th>
                <th style="{TH}">Output</th><th style="{TH}">Alpha (α)</th>
            </tr></thead><tbody>{rules_html}</tbody>"""
            st.markdown(dark_table_wrap(thead, tbody), unsafe_allow_html=True)

        # Penjelasan dari mana nilai Produktivitas & Kedisiplinan diperoleh
        with st.expander("🔍 Rincian Perhitungan: Dari Mana Nilai Input Ini Didapatkan?", expanded=True):
            st.markdown(f"""
            #### 📊 Indikator Penilaian & Contoh Rumus

            Pada versi demo ini, nilai **Produktivitas ({p})** dan **Kedisiplinan ({d})** dimasukkan secara manual pada skala 0–100. Data awal pada aplikasi adalah simulasi. Rumus berikut hanya contoh usulan untuk menghitung skor dari indikator mentah; aplikasi belum menghitungnya secara otomatis.

            ---
            ##### 📈 1. Contoh usulan skor Produktivitas = **{p}**
            Jika diterapkan pada data nyata, skor dapat dirancang dari capaian kerja dan hasil tugas dalam periode yang ditentukan:
            * **Realisasi Target Tugas / KPI (Bobot 50%)**: Persentase keberhasilan pencapaian target volume atau KPI divisi.
            * **Ketepatan Waktu / Deadline (Bobot 30%)**: Rasio penyelesaian tugas tepat waktu tanpa melewati batas deadline.
            * **Kualitas Mutu Kerja (Bobot 20%)**: Akurasi hasil kerja, kerapian, dan minimnya kesalahan / revisi kerja.

            $$\\text{{Skor Produktivitas}} = (50\\% \\times \\text{{Capaian KPI}}) + (30\\% \\times \\text{{Ketepatan Waktu}}) + (20\\% \\times \\text{{Kualitas Mutu}})$$

            ---
            ##### 🕐 2. Contoh usulan skor Kedisiplinan = **{d}**
            Jika diterapkan pada data nyata, skor dapat dirancang dari rekap kehadiran dan kepatuhan jam kerja:
            * **Persentase Kehadiran Kerja (Bobot 50%)**: Rasio hari hadir kerja dibandingkan total hari kerja efektif (mengurangi alpa / mangkir).
            * **Ketepatan Jam Masuk / Tidak Terlambat (Bobot 30%)**: Rasio kehadiran tepat waktu tanpa terlambat (berdasarkan log mesin fingerprint / presensi).
            * **Kepatuhan SOP & Tata Tertib (Bobot 20%)**: Kepatuhan terhadap jam istirahat, kelengkapan atribut, dan regulasi internal kantor.

            $$\\text{{Skor Kedisiplinan}} = (50\\% \\times \\text{{Kehadiran}}) + (30\\% \\times \\text{{Ketepatan Jam Masuk}}) + (20\\% \\times \\text{{Kepatuhan SOP}})$$
            """)

    st.subheader("Riwayat Penilaian")
    saved_evaluations = get_evaluations()
    if saved_evaluations:
        history_df = pd.DataFrame(saved_evaluations).rename(columns={
            "employee_name": "Nama",
            "division": "Divisi",
            "period_month": "Periode",
            "evaluated_on": "Tanggal",
            "productivity": "Produktivitas",
            "discipline": "Kedisiplinan",
            "score": "Nilai Fuzzy",
            "category": "Kategori",
        })
        st.dataframe(
            history_df[[
                "Periode", "Tanggal", "Nama", "Divisi", "Produktivitas",
                "Kedisiplinan", "Nilai Fuzzy", "Kategori",
            ]],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("Belum ada penilaian yang disimpan.")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: HASIL EVALUASI
# ══════════════════════════════════════════════════════════════════════════════
elif False:
    topbar()
    page_heading("📊 Hasil Evaluasi", "Detail hasil perhitungan fuzzy logic dan grafik agregasi")

    result    = evaluate(st.session_state.produktivitas, st.session_state.kedisiplinan)
    gauge_b64 = fig2b64(gauge_fig(result['score']))
    agg_b64   = fig2b64(agg_fig(result))
    fl        = result['label']
    fl_c      = cat_color(fl)

    col_g, col_info = st.columns([4, 6])

    with col_g:
        st.markdown(f"""
        <div style="background:#1b2d4f;border-radius:16px;padding:1.5rem;color:white;text-align:center">
            <div style="font-weight:700;font-size:.93rem;margin-bottom:1.2rem">🎯 Skor Kinerja</div>
            <img src="data:image/png;base64,{gauge_b64}" style="width:150px;height:150px"/>
            <div style="font-size:1.5rem;font-weight:800;color:{fl_c};margin-top:.8rem">{fl}</div>
            <div style="color:#94a3b8;font-size:.82rem;margin-top:.3rem">
                Produktivitas: {st.session_state.produktivitas} &nbsp;|&nbsp; Kedisiplinan: {st.session_state.kedisiplinan}
            </div>
        </div>""", unsafe_allow_html=True)

    with col_info:
        mp, md_m = result['membership_productivity'], result['membership_discipline']
        st.markdown(f"""
        <div style="background:white;border-radius:16px;padding:1.3rem;box-shadow:0 2px 10px rgba(0,0,0,.05);margin-bottom:1rem">
            <div style="font-weight:700;color:#1b2d4f;margin-bottom:1rem">🔢 Derajat Keanggotaan</div>
            <div style="display:grid;grid-template-columns:1fr 1fr;gap:1.5rem">
                <div>
                    <div style="font-size:.82rem;color:#64748b;font-weight:600;margin-bottom:.6rem">📈 Produktivitas</div>
                    {mf_bars(mp)}
                </div>
                <div>
                    <div style="font-size:.82rem;color:#64748b;font-weight:600;margin-bottom:.6rem">🕐 Kedisiplinan</div>
                    {mf_bars(md_m)}
                </div>
            </div>
        </div>""", unsafe_allow_html=True)

        c1, c2, c3 = st.columns(3)
        for col, lbl, val, ic in [
            (c1, "Nilai Fuzzy", f"{result['score']:.2f}/100", "🏆"),
            (c2, "Kategori",    fl,                            "🏷️"),
            (c3, "Aturan Aktif",f"{len(result['active_rules'])} aturan", "📋"),
        ]:
            with col:
                st.markdown(f"""
                <div style="background:#f8fafc;border-radius:12px;padding:1rem;text-align:center;border:1px solid #e2e8f0">
                    <div style="font-size:1.3rem">{ic}</div>
                    <div style="font-size:.8rem;color:#64748b;margin:.3rem 0">{lbl}</div>
                    <div style="font-weight:700;color:#1b2d4f;font-size:.95rem">{val}</div>
                </div>""", unsafe_allow_html=True)

    st.markdown(f"""
    <div style="background:white;border-radius:16px;padding:1.3rem;box-shadow:0 2px 10px rgba(0,0,0,.05);margin-top:1rem">
        <div style="font-weight:700;color:#1b2d4f;margin-bottom:.8rem">📉 Grafik Agregasi & Defuzzifikasi</div>
        <img src="data:image/png;base64,{agg_b64}" style="width:100%;border-radius:8px"/>
    </div>""", unsafe_allow_html=True)

    st.info("💡 Gunakan halaman **Penilaian Kinerja** untuk mengubah nilai input dan melihat hasil evaluasi yang berbeda.")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: PERHITUNGAN FUZZY LOGIC
# ══════════════════════════════════════════════════════════════════════════════
elif page == MENU[2]:
    topbar()
    page_heading("⚙️ Perhitungan Fuzzy Logic", "Fungsi keanggotaan dan basis aturan sistem inferensi Mamdani")

    mf_in_b64  = fig2b64(mf_input_fig())
    mf_out_b64 = fig2b64(mf_output_fig())

    st.markdown(f"""
    <div style="background:white;border-radius:16px;padding:1.3rem;box-shadow:0 2px 10px rgba(0,0,0,.05);margin-bottom:1rem">
        <div style="font-weight:700;color:#1b2d4f;margin-bottom:.8rem">🔵 Fungsi Keanggotaan Input (Produktivitas & Kedisiplinan)</div>
        <img src="data:image/png;base64,{mf_in_b64}" style="width:100%;border-radius:8px"/>
    </div>
    <div style="background:white;border-radius:16px;padding:1.3rem;box-shadow:0 2px 10px rgba(0,0,0,.05);margin-bottom:1rem">
        <div style="font-weight:700;color:#1b2d4f;margin-bottom:.8rem">🟢 Fungsi Keanggotaan Output (Nilai Kinerja)</div>
        <img src="data:image/png;base64,{mf_out_b64}" style="width:100%;border-radius:8px"/>
    </div>""", unsafe_allow_html=True)

    # Rule base
    rules_data = []
    rule_dict  = {(p,d):o for p,d,o in RULES}
    for i,(p_lbl,d_lbl,o_lbl) in enumerate(RULES, 1):
        rules_data.append({
            "No":i,
            "IF Produktivitas":p_lbl, "AND Kedisiplinan":d_lbl,
            "THEN Kinerja":o_lbl,
            "Aturan": f"IF Produktivitas={p_lbl} AND Kedisiplinan={d_lbl} THEN Kinerja={o_lbl}",
        })

    rrows = ""
    for r in rules_data:
        b = badge(r['THEN Kinerja']) if r['THEN Kinerja'] in BADGE_CFG else badge('Baik')
        rrows += f"""<tr style="border-bottom:1px solid #f1f5f9">
            <td style="{TD};color:#94a3b8">{r['No']}</td>
            <td style="{TD};color:#374151">{r['IF Produktivitas']}</td>
            <td style="{TD};color:#374151">{r['AND Kedisiplinan']}</td>
            <td style="{TD}">{b}</td>
            <td style="{TD};color:#64748b;font-size:.82rem">{r['Aturan']}</td>
        </tr>"""

    thead = '<div style="font-weight:700;font-size:.93rem">📜 Basis Aturan Fuzzy (Rule Base)</div>'
    tbody = f"""<thead><tr style="border-bottom:1px solid #f1f5f9">
        <th style="{TH}">No</th><th style="{TH}">Produktivitas</th>
        <th style="{TH}">Kedisiplinan</th><th style="{TH}">Kinerja</th>
        <th style="{TH}">Aturan Lengkap</th>
    </tr></thead><tbody>{rrows}</tbody>"""
    st.markdown(dark_table_wrap(thead, tbody), unsafe_allow_html=True)

    # Decision table
    cats = ['Rendah','Sedang','Tinggi']
    tbl_rows = ""
    for p_cat in cats:
        tbl_rows += f"<tr style='border-bottom:1px solid #f1f5f9'><td style='{TD};font-weight:600;color:#1b2d4f'>{p_cat}</td>"
        for d_cat in cats:
            o = rule_dict.get((p_cat, d_cat), '-')
            tbl_rows += f"<td style='{TD}'>{badge(o) if o in BADGE_CFG else o}</td>"
        tbl_rows += "</tr>"

    thead2 = '<div style="font-weight:700;font-size:.93rem">📊 Tabel Keputusan Fuzzy (Rule Matrix 3x3)</div>'
    tbody2 = f"""<thead><tr style="border-bottom:1px solid #f1f5f9">
        <th style="{TH}">Produktivitas \\ Kedisiplinan</th>
        <th style="{TH}">Rendah</th><th style="{TH}">Sedang</th><th style="{TH}">Tinggi</th>
    </tr></thead><tbody>{tbl_rows}</tbody>"""
    st.markdown(dark_table_wrap(thead2, tbody2), unsafe_allow_html=True)

    # 3D Decision Surface (Praktikum 10)
    st.markdown("<div style='margin-top:1.5rem'></div>", unsafe_allow_html=True)
    surf_b64 = fig2b64(surface_fig())
    st.markdown(f"""
    <div style="background:white;border-radius:16px;padding:1.4rem;box-shadow:0 2px 10px rgba(0,0,0,.05);margin-bottom:1.5rem">
        <div style="font-weight:700;color:#1b2d4f;font-size:1.05rem;margin-bottom:.4rem">🌐 Decision Surface 3D (Praktikum 10)</div>
        <div style="color:#64748b;font-size:.85rem;margin-bottom:1rem">
            Visualisasi respons permukaan kontinu sistem Mamdani dari 0 hingga 100 untuk seluruh kombinasi Produktivitas dan Kedisiplinan.
        </div>
        <img src="data:image/png;base64,{surf_b64}" style="width:100%;border-radius:10px"/>
    </div>
    """, unsafe_allow_html=True)

    # Komparasi 5 Data Uji Resmi Laporan
    st.markdown(f"""
    <div style="background:white;border-radius:16px;padding:1.4rem;box-shadow:0 2px 10px rgba(0,0,0,.05);margin-bottom:1.5rem">
        <div style="font-weight:700;color:#1b2d4f;font-size:1.05rem;margin-bottom:.4rem">🧪 Hasil Pengujian 5 Skenario Data Uji Laporan</div>
        <div style="color:#64748b;font-size:.85rem;margin-bottom:1rem">
            Data uji resmi dari modul laporan praktikum (Budi Santoso, Sari Dewi, Ahmad Fauzi, Rina Marlina, Dodi Pratama):
        </div>
        <table style="width:100%;border-collapse:collapse;font-size:.86rem">
            <thead>
                <tr style="background:#1b2d4f;color:white">
                    <th style="padding:9px 12px;text-align:left;border-top-left-radius:8px">No</th>
                    <th style="padding:9px 12px;text-align:left">Nama Karyawan</th>
                    <th style="padding:9px 12px;text-align:center">P</th>
                    <th style="padding:9px 12px;text-align:center">D</th>
                    <th style="padding:9px 12px;text-align:left">Aturan Aktif & Firing Strength (α)</th>
                    <th style="padding:9px 12px;text-align:center">Nilai Centroid</th>
                    <th style="padding:9px 12px;text-align:center;border-top-right-radius:8px">Kategori</th>
                </tr>
            </thead>
            <tbody>
                <tr style="border-bottom:1px solid #f1f5f9;background:#f8fafc">
                    <td style="padding:9px 12px;color:#94a3b8">1</td>
                    <td style="padding:9px 12px;font-weight:600;color:#1b2d4f">Budi Santoso</td>
                    <td style="padding:9px 12px;text-align:center">25</td>
                    <td style="padding:9px 12px;text-align:center">20</td>
                    <td style="padding:9px 12px">R1 = 1.00</td>
                    <td style="padding:9px 12px;text-align:center;font-weight:700;color:#ef4444">15.53</td>
                    <td style="padding:9px 12px;text-align:center">{badge('Buruk')}</td>
                </tr>
                <tr style="border-bottom:1px solid #f1f5f9">
                    <td style="padding:9px 12px;color:#94a3b8">2</td>
                    <td style="padding:9px 12px;font-weight:600;color:#1b2d4f">Sari Dewi</td>
                    <td style="padding:9px 12px;text-align:center">45</td>
                    <td style="padding:9px 12px;text-align:center">35</td>
                    <td style="padding:9px 12px">R1=0.25, R2=0.25, R4=0.75, R5=0.25</td>
                    <td style="padding:9px 12px;text-align:center;font-weight:700;color:#ef4444">39.17</td>
                    <td style="padding:9px 12px;text-align:center">{badge('Buruk')}</td>
                </tr>
                <tr style="border-bottom:1px solid #f1f5f9;background:#f8fafc">
                    <td style="padding:9px 12px;color:#94a3b8">3</td>
                    <td style="padding:9px 12px;font-weight:600;color:#1b2d4f">Ahmad Fauzi</td>
                    <td style="padding:9px 12px;text-align:center">60</td>
                    <td style="padding:9px 12px;text-align:center">65</td>
                    <td style="padding:9px 12px">R5=0.25, R6=0.50, R8=0.25, R9=0.50</td>
                    <td style="padding:9px 12px;text-align:center;font-weight:700;color:#22c55e">72.45</td>
                    <td style="padding:9px 12px;text-align:center">{badge('Baik')}</td>
                </tr>
                <tr style="border-bottom:1px solid #f1f5f9">
                    <td style="padding:9px 12px;color:#94a3b8">4</td>
                    <td style="padding:9px 12px;font-weight:600;color:#1b2d4f">Rina Marlina</td>
                    <td style="padding:9px 12px;text-align:center">80</td>
                    <td style="padding:9px 12px;text-align:center">85</td>
                    <td style="padding:9px 12px">R9 = 1.00</td>
                    <td style="padding:9px 12px;text-align:center;font-weight:700;color:#2563eb">84.47</td>
                    <td style="padding:9px 12px;text-align:center">{badge('Sangat Baik')}</td>
                </tr>
                <tr style="border-bottom:1px solid #f1f5f9;background:#f8fafc">
                    <td style="padding:9px 12px;color:#94a3b8">5</td>
                    <td style="padding:9px 12px;font-weight:600;color:#1b2d4f">Dodi Pratama</td>
                    <td style="padding:9px 12px;text-align:center">55</td>
                    <td style="padding:9px 12px;text-align:center">45</td>
                    <td style="padding:9px 12px">R4=0.25, R5=0.75, R7=0.25, R8=0.25</td>
                    <td style="padding:9px 12px;text-align:center;font-weight:700;color:#f59e0b">54.21</td>
                    <td style="padding:9px 12px;text-align:center">{badge('Cukup')}</td>
                </tr>
            </tbody>
        </table>
    </div>
    """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: LAPORAN PENILAIAN
# ══════════════════════════════════════════════════════════════════════════════
elif False:
    topbar()
    page_heading("📄 Laporan Penilaian", "Evaluasi batch karyawan dari file CSV")

    st.markdown(card_wrap("""
        <div style="font-weight:700;color:#1b2d4f;margin-bottom:.5rem">📂 Unggah File CSV</div>
        <div style="color:#64748b;font-size:.85rem">File CSV harus memiliki kolom <strong>produktivitas</strong> dan <strong>kedisiplinan</strong> (0–100)</div>
    """), unsafe_allow_html=True)

    f = st.file_uploader("Upload CSV", type=['csv'], label_visibility="collapsed")
    st.info("💡 Contoh data tersedia di `data/dataset_karyawan.csv`")

    if f:
        df = pd.read_csv(f)
        if not {'produktivitas','kedisiplinan'}.issubset(df.columns):
            st.error("❌ Kolom `produktivitas` dan `kedisiplinan` tidak ditemukan.")
        else:
            with st.spinner("⏳ Memproses data..."):
                out = []
                for _, r in df.iterrows():
                    z = evaluate(r['produktivitas'], r['kedisiplinan'])
                    row = r.to_dict()
                    row.update(nilai_fuzzy=z['score'], kategori=z['label'])
                    out.append(row)
                rdf = pd.DataFrame(out)

            st.success(f"✅ Berhasil memproses **{len(rdf)} karyawan**!")

            # Summary
            dist = rdf['kategori'].value_counts()
            sb_n = dist.get('Sangat Baik', 0)
            b_n  = dist.get('Baik', 0)
            c_n  = dist.get('Cukup', 0)
            r_n  = dist.get('Buruk', 0)

            for col, lbl, num, bg, fg in zip(
                st.columns(4),
                ['Total','Kinerja Baik & Sangat Baik','Kinerja Cukup','Kinerja Buruk'],
                [len(rdf), b_n + sb_n, c_n, r_n],
                ['#dbeafe','#dcfce7','#fef3c7','#fee2e2'],
                ['#2563eb','#16a34a','#d97706','#dc2626'],
            ):
                with col:
                    st.markdown(f"""
                    <div style="background:white;border-radius:14px;padding:1rem 1.2rem;
                                box-shadow:0 2px 8px rgba(0,0,0,.05);text-align:center;margin-bottom:.8rem">
                        <div style="font-size:1.8rem;font-weight:800;color:{fg}">{num}</div>
                        <div style="font-size:.82rem;color:#64748b;margin-top:.2rem">{lbl}</div>
                    </div>""", unsafe_allow_html=True)

            # Result table
            trows = ""
            for i, row in rdf.iterrows():
                alt = "background:#f8fafc;" if i%2==0 else ""
                trows += f"""<tr style="{alt}border-bottom:1px solid #f1f5f9">
                    <td style="{TD};color:#94a3b8">{i+1}</td>
                    <td style="{TD};font-weight:500;color:#1b2d4f">{row.get('nama','Karyawan '+str(i+1))}</td>
                    <td style="{TD};text-align:center">{int(row['produktivitas'])}</td>
                    <td style="{TD};text-align:center">{int(row['kedisiplinan'])}</td>
                    <td style="{TD};text-align:center;font-weight:700;color:#1b2d4f">{row['nilai_fuzzy']:.2f}</td>
                    <td style="{TD}">{badge(row['kategori'])}</td>
                </tr>"""

            thead = '<div style="font-weight:700;font-size:.93rem">📋 Hasil Evaluasi Batch</div>'
            tbody = f"""<thead><tr style="border-bottom:1px solid #f1f5f9">
                <th style="{TH}">No</th><th style="{TH}">Nama</th>
                <th style="{TH};text-align:center">Produktivitas</th>
                <th style="{TH};text-align:center">Kedisiplinan</th>
                <th style="{TH};text-align:center">Nilai Fuzzy</th>
                <th style="{TH}">Kategori</th>
            </tr></thead><tbody>{trows}</tbody>"""
            st.markdown(dark_table_wrap(thead, tbody), unsafe_allow_html=True)

            # MAE/RMSE if reference available
            if 'nilai_referensi_simulasi' in rdf.columns:
                ref  = rdf['nilai_referensi_simulasi'].astype(float)
                pred = rdf['nilai_fuzzy'].astype(float)
                mae  = float(np.mean(np.abs(ref-pred)))
                rmse = float(np.sqrt(np.mean((ref-pred)**2)))
                col_mae, col_rmse = st.columns(2)
                col_mae.metric("📐 MAE",  f"{mae:.2f}")
                col_rmse.metric("📐 RMSE", f"{rmse:.2f}")
                st.warning("⚠️ Nilai referensi bersifat simulasi, bukan ground truth.")

            st.download_button("⬇️ Download Hasil CSV",
                rdf.to_csv(index=False).encode(), file_name='hasil_evaluasi.csv', mime='text/csv')

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: PENGATURAN
# ══════════════════════════════════════════════════════════════════════════════
elif False:
    topbar()
    page_heading("🔧 Pengaturan", "Konfigurasi sistem dan preferensi tampilan")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(card_wrap(card_header("👤","Profil Admin"), padding="1.3rem 1.3rem .3rem"),
                    unsafe_allow_html=True)
        st.text_input("Nama Admin",   value="Administrator")
        st.text_input("Email",        value="admin@perusahaan.com")
        st.text_input("Jabatan",      value="HRD Manager")
        st.button("💾 Simpan Profil", use_container_width=True, type="primary")

    with col2:
        st.markdown(card_wrap(card_header("⚙️","Parameter Default Fuzzy"), padding="1.3rem 1.3rem .3rem"),
                    unsafe_allow_html=True)
        st.slider("Nilai default Produktivitas", 0, 100,
                  st.session_state.produktivitas, key="set_prod")
        st.slider("Nilai default Kedisiplinan",  0, 100,
                  st.session_state.kedisiplinan,  key="set_disc")
        if st.button("💾 Simpan Pengaturan", use_container_width=True, type="primary"):
            st.session_state.produktivitas = st.session_state.set_prod
            st.session_state.kedisiplinan  = st.session_state.set_disc
            st.success("✅ Pengaturan berhasil disimpan!")

    st.markdown(card_wrap(f"""
        <div style="font-weight:700;color:#1b2d4f;margin-bottom:.8rem">ℹ️ Tentang Sistem</div>
        <div style="display:grid;grid-template-columns:1fr 1fr;gap:1rem;font-size:.88rem">
            <div><span style="color:#64748b">Versi Sistem</span><div style="font-weight:600;color:#1b2d4f">v1.0.0</div></div>
            <div><span style="color:#64748b">Metode</span><div style="font-weight:600;color:#1b2d4f">Fuzzy Mamdani</div></div>
            <div><span style="color:#64748b">Bahasa</span><div style="font-weight:600;color:#1b2d4f">Python 3.11</div></div>
            <div><span style="color:#64748b">Framework</span><div style="font-weight:600;color:#1b2d4f">Streamlit 1.67</div></div>
            <div><span style="color:#64748b">Variabel Input</span><div style="font-weight:600;color:#1b2d4f">Produktivitas, Kedisiplinan</div></div>
            <div><span style="color:#64748b">Output</span><div style="font-weight:600;color:#1b2d4f">Buruk · Cukup · Baik · Sangat Baik</div></div>
        </div>
    """), unsafe_allow_html=True)
