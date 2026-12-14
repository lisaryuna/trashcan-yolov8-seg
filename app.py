from pathlib import Path
import time
import hashlib
import io
import zipfile
from threading import RLock
from html import escape

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps
from skimage.metrics import structural_similarity
from ultralytics import YOLO

st.set_page_config(page_title='TrashCAN Vision Studio | Ocean Edition', page_icon='🌊', layout='wide', initial_sidebar_state='expanded')
ROOT = Path(__file__).resolve().parent
# Hasil validasi notebook E5, langkah 28.9 (E1–E5).
# Semua angka dalam persen, kecuali infer_ms. Rincian E5 dibaca dari CSV hasil Colab.
EXPERIMENTS = {
    'E1': dict(title='Baseline', model='YOLOv8n-Seg', imgsz=640, batch=8, mosaic='Aktif', clahe=False, train_version='8.4.220', precision=71.8474, recall=19.0476, ap50=13.0070, map=5.0629, rope=0.0, net=10.1258, infer_ms=4.7151, class_metrics=((100.0,0.0,0.0,0.0),(43.6948,38.0952,26.0141,10.1258))),
    'E2': dict(title='Peningkatan resolusi', model='YOLOv8n-Seg', imgsz=960, batch=4, mosaic='Aktif', clahe=False, train_version='8.4.227', precision=18.3660, recall=11.9048, ap50=12.9392, map=3.9691, rope=0.0013, net=7.9368, infer_ms=8.1381, class_metrics=((0.0,0.0,0.0131,0.0013),(36.7319,23.8095,25.8653,7.9368))),
    'E3': dict(title='Varian Small', model='YOLOv8s-Seg', imgsz=640, batch=8, mosaic='Aktif', clahe=False, train_version='8.4.220', precision=20.4275, recall=23.0475, ap50=11.2845, map=5.1607, rope=0.0, net=10.3214, infer_ms=9.1091, class_metrics=((0.0,0.0,0.0,0.0),(40.8549,46.0950,22.5690,10.3214))),
    'E4': dict(title='Tanpa Mosaic', model='YOLOv8s-Seg', imgsz=640, batch=8, mosaic='Nonaktif', clahe=False, train_version='8.4.220', precision=20.9518, recall=21.4286, ap50=19.0131, map=8.7328, rope=0.0, net=17.4657, infer_ms=7.8856, class_metrics=((0.0,0.0,0.0,0.0),(41.9037,42.8571,38.0261,17.4657))),
    'E5': dict(title='CLAHE', model='YOLOv8s-Seg', imgsz=640, batch=8, mosaic='Nonaktif', clahe=True, train_version='8.4.220', precision=18.0444, recall=16.6667, ap50=12.3126, map=4.3215, rope=None, net=None, infer_ms=9.1262, class_metrics=((None,None,None,None),(None,None,None,None))),
}


# CSV resmi langkah 28.7; tidak mengestimasi nilai per kelas dari rata-rata.
CLASS_CSV_NAME = 'comparison_five_experiments_per_class_validation.csv'
CLASS_CSV = next((p for p in (ROOT / CLASS_CSV_NAME, ROOT / 'results' / CLASS_CSV_NAME, ROOT / 'results' / 'validation' / CLASS_CSV_NAME) if p.is_file()), ROOT / CLASS_CSV_NAME)
CLASS_CSV_ERROR = None
if CLASS_CSV.is_file():
    try:
        df_e5 = pd.read_csv(CLASS_CSV)
        cols = ['Precision Mask (%)', 'Recall Mask (%)', 'mAP@50 Mask (%)', 'mAP@50-95 Mask (%)']
        rows_e5 = df_e5.loc[df_e5['Eksperimen'] == 'Eksperimen 5'].set_index('Kelas')
        if len(rows_e5) != 2 or set(rows_e5.index) != {'trash_rope', 'trash_net'}:
            raise ValueError('CSV harus berisi dua kelas E5.')
        arr = rows_e5.loc[['trash_rope', 'trash_net'], cols].apply(pd.to_numeric, errors='raise').to_numpy(dtype=float)
        if not np.isfinite(arr).all() or (arr < 0).any() or (arr > 100).any():
            raise ValueError('Metrik per kelas tidak valid.')
        expected = [EXPERIMENTS['E5'][k] for k in ('precision','recall','ap50','map')]
        if not np.allclose(arr.mean(axis=0), expected, atol=0.001, rtol=0):
            raise ValueError('Rata-rata per kelas berbeda dari hasil 28.9.')
        EXPERIMENTS['E5'].update(class_metrics=tuple(tuple(r) for r in arr), rope=float(arr[0,3]), net=float(arr[1,3]))
    except Exception as exc:
        CLASS_CSV_ERROR = str(exc)

def weight_path(exp):
    for candidate in (ROOT / f'best_{exp}.pt', ROOT / f'best_{exp}(1).pt'):
        if candidate.is_file():
            return candidate
    return ROOT / f'best_{exp}.pt'

def exp_config(exp):
    return EXPERIMENTS[exp]

def exp_label(exp):
    return f"{exp} — {exp_config(exp)['title']}"

def prep_image(rgb, exp):
    if not exp_config(exp)['clahe']:
        return rgb
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

NAMES = {0: 'trash_rope', 1: 'trash_net'}
COLORS = {0: (49, 170, 255), 1: (65, 220, 146)}  # RGB

@st.cache_resource(max_entries=1)
def load_model(path, modified):
    with open(path,'rb') as f:
        if f.read(40).startswith(b'version https://git-lfs.github.com/spec'):
            raise ValueError('File bobot masih berupa pointer Git LFS, bukan model. Unduh bobot asli dengan git lfs pull.')
    model = YOLO(str(path))
    names = model.names
    if model.task != 'segment' or dict(names) != NAMES:
        raise ValueError('Bobot bukan model segmentasi TrashCAN dengan kelas 0=trash_rope dan 1=trash_net.')
    return model

def overlay(rgb, masks, instances=None):
    out = rgb.copy()
    for cls, mask in masks:
        mask = mask.astype(bool)
        out[mask] = (0.55 * out[mask] + 0.45 * np.array(COLORS[cls])).astype(np.uint8)
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, COLORS[cls], 2)
    if instances:
        for row in instances:
            x, y, x2, y2 = row['box']
            color = COLORS[row['cls']]
            h, w = out.shape[:2]
            x, y, x2, y2 = (
                int(np.clip(x, 0, w - 1)),
                int(np.clip(y, 0, h - 1)),
                int(np.clip(x2, 0, w - 1)),
                int(np.clip(y2, 0, h - 1)),
            )
            thickness = max(2, round(w / 420))
            scale = max(.42, min(1.25, w / 820))
            cv2.rectangle(out, (x, y), (x2, y2), color, thickness)
            text = f"{NAMES[row['cls']]} {row['conf']:.2f}"
            (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
            x0 = max(0, min(x, w - tw - 10))
            y0 = y - th - baseline - 10 if y >= th + baseline + 10 else min(y + 2, h - th - baseline - 10)
            y0 = max(0, y0)
            cv2.rectangle(out, (x0, y0), (min(w - 1, x0 + tw + 10), min(h - 1, y0 + th + baseline + 10)), color, -1)
            cv2.putText(out, text, (x0 + 5, y0 + th + 3), cv2.FONT_HERSHEY_SIMPLEX, scale, (7, 20, 28), 1, cv2.LINE_AA)
    return out

def read_gt(raw, h, w):
    masks = []
    for i, line in enumerate(raw.decode('utf-8-sig').splitlines(), 1):
        if not line.strip():
            continue
        vals = line.split()
        cls = int(vals[0])
        xy = np.array([float(v) for v in vals[1:]], dtype=float)
        if cls not in NAMES or len(xy) < 6 or len(xy) % 2 or not np.isfinite(xy).all() or ((xy < 0) | (xy > 1)).any():
            raise ValueError(f'Label YOLO-Seg tidak valid pada baris {i}.')
        points = np.rint(xy.reshape(-1, 2) * [w, h]).astype(np.int32)
        points[:, 0] = np.clip(points[:, 0], 0, w - 1)
        points[:, 1] = np.clip(points[:, 1], 0, h - 1)
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [points], 1)
        masks.append((cls, m.astype(bool)))
    return masks

def combine(masks, cls, h, w):
    out = np.zeros((h, w), bool)
    for c, m in masks:
        if c == cls:
            out |= m
    return out

def safe_div(a, b):
    return a / b if b else np.nan

def mask_canvas(masks, h, w):
    canvas = np.zeros((h, w, 3), np.uint8)
    for cls, mask in masks:
        canvas[mask] = COLORS[cls]
    for cls, mask in masks:
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas, contours, -1, (245, 245, 245), 2)
    return canvas

def png_bytes(rgb):
    ok, buf = cv2.imencode('.png', cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise ValueError('Gagal membuat PNG.')
    return buf.tobytes()

def csv_bytes(frame):
    return frame.to_csv(index=False).encode('utf-8-sig')

def error_map(g, p):
    err = np.zeros((*g.shape, 3), np.uint8)
    err[g & p] = (65, 220, 146)      # TP
    err[~g & p] = (255, 95, 90)      # FP
    err[g & ~p] = (255, 205, 65)     # FN
    return err

def metric_row(g, p):
    tp = int((g & p).sum())
    fp = int((~g & p).sum())
    fn = int((g & ~p).sum())
    tn = int((~g & ~p).sum())
    h, w = g.shape
    mse = (fp + fn) / (h * w)
    psnr = np.inf if mse == 0 else 10 * np.log10(1 / mse)
    win = min(7, h, w)
    win = win if win % 2 else win - 1
    ssim = structural_similarity(g.astype(np.uint8), p.astype(np.uint8), data_range=1, win_size=win) if win >= 3 else np.nan
    return {
        'TP': tp, 'TN': tn, 'FP': fp, 'FN': fn,
        'Precision piksel': safe_div(tp, tp + fp),
        'Recall piksel': safe_div(tp, tp + fn),
        'IoU': safe_div(tp, tp + fp + fn),
        'Dice': safe_div(2 * tp, 2 * tp + fp + fn),
        'MSE': mse, 'PSNR (dB)': psnr, 'SSIM': ssim,
    }

def alternate_masks(rgb, masks):
    union = np.zeros(rgb.shape[:2], bool)
    for _, m in masks:
        union |= m
    binary = np.repeat((union.astype(np.uint8) * 255)[..., None], 3, axis=2)
    isolated = np.zeros_like(rgb)
    isolated[union] = rgb[union]
    return binary, isolated

# Interface: native Streamlit images and controls; HTML is used only for text,
# styling and read-only tables, never for displaying the image panels.
st.html('''<style>
:root{--tc-bg:#edf7fa;--tc-surface:#fff;--tc-text:#103d53;--tc-muted:#456673;--tc-border:#c5e4eb;--tc-accent:#087f8c;--tc-shadow:0 5px 20px rgba(6,36,61,.08)}
.stApp{background:radial-gradient(ellipse at 90% 0%,#d8f3f6 0,transparent 40%),#edf7fa;color:var(--tc-text)}
[data-testid="stHeader"]{background:#edf7faee;color:#103d53}
[data-testid="stSidebar"]{background:linear-gradient(160deg,#f4fbfc,#e1f3f7);border-right:1px solid #bfdde5}
[data-testid="stSidebar"] [data-testid="stSidebarContent"]{padding-top:.5rem}
[data-testid="stMainBlockContainer"],.block-container{max-width:1510px;padding-top:2.6rem;padding-bottom:2.4rem;padding-left:clamp(1.2rem,3vw,3rem);padding-right:clamp(1.2rem,3vw,3rem)}
.stApp h1,.stApp h2,.stApp h3,.stApp h4{color:#103d53;letter-spacing:-.025em}
[data-testid="stMarkdownContainer"] p,[data-testid="stWidgetLabel"] p,[data-testid="stCaptionContainer"] p{color:#31596b}
[data-testid="stCaptionContainer"] p{font-size:.79rem;line-height:1.55}
[data-testid="stVerticalBlockBorderWrapper"],[data-testid="stVerticalBlockBorderWrapper"]>div,[data-testid="stContainer"]{border-color:#c5e4eb}
[data-testid="stVerticalBlockBorderWrapper"]:has(>div),[data-testid="stContainer"]{border-radius:18px}
/* Native bordered cards. Avoid using Markdown to render image layouts. */
[data-testid="stVerticalBlockBorderWrapper"],[data-testid="stContainer"][style*="border"]{background:#fff;box-shadow:var(--tc-shadow)}
[data-testid="stFileUploaderDropzone"]{background:#f0fafd;border:1.5px dashed #8ac7d3;border-radius:13px;padding:12px}
[data-testid="stFileUploaderDropzone"] button{background:#fff;border-color:#b9dce5;color:#075985}
[data-baseweb="select"]>div{background:#fff;border-color:#b9dce5;border-radius:10px;color:#103d53}
[data-testid="stExpander"] details{background:#fff;border:1px solid #c5e4eb;border-radius:16px;box-shadow:var(--tc-shadow);overflow:hidden}
[data-testid="stExpander"] summary{background:#f2fafc;color:#103d53;padding:13px 15px}
[data-testid="stExpander"] summary p{font-weight:700;color:#103d53}
[data-testid="stImage"] img{border-radius:11px;outline:1px solid #c5e4eb;outline-offset:-1px}
.stButton button[kind="primary"],.stDownloadButton button[kind="primary"]{background:linear-gradient(110deg,#087f8c,#075985)!important;color:white!important;border:0!important;border-radius:11px;font-weight:700;min-height:42px;box-shadow:0 5px 13px #087f8c2b}
.stButton button[kind="primary"] p,.stDownloadButton button[kind="primary"] p{color:white!important}
.stDownloadButton button:not([kind="primary"]){background:#edf7fa!important;border:1px solid #c5e4eb!important;color:#075985!important;border-radius:8px;min-height:30px;padding:3px 10px;font-size:.76rem;box-shadow:none}
.stDownloadButton button:not([kind="primary"]) p{color:#075985!important;font-size:.76rem;font-weight:650}
.stDownloadButton button:not([kind="primary"]):hover{background:#d9f0f4!important;border-color:#69b5c4!important}
.stDownloadButton button:disabled{opacity:.5}
button:focus-visible{outline:2px solid #087f8c;outline-offset:2px}
[data-testid="stTabs"] [role="tablist"]{background:#e9f6f8;border:1px solid #c5e4eb;padding:4px;gap:4px;border-radius:11px;overflow-x:auto}
[data-testid="stTabs"] [role="tab"]{padding:8px 13px;border-radius:8px;color:#31596b;min-height:37px}
[data-testid="stTabs"] [role="tab"][aria-selected="true"]{background:#fff;color:#075985;box-shadow:0 2px 8px #07598519;font-weight:700}
[data-testid="stTabs"] [data-baseweb="tab-highlight"]{display:none}
.tc-brandrow{display:flex;gap:11px;align-items:center;margin-bottom:9px}
.tc-logo{display:grid;place-items:center;width:42px;height:42px;flex:none;border-radius:14px;color:#fff;background:linear-gradient(140deg,#36bdcd,#087f8c);box-shadow:0 4px 12px #087f8c44;font-size:22px;font-weight:800}
.tc-brand{font-size:1.35rem;font-weight:850;letter-spacing:-.055em;color:#103d53;line-height:1.1}
.tc-brand span{color:#087f8c}.tc-overline{font-size:.68rem;letter-spacing:.13em;font-weight:800;color:#087f8c;text-transform:uppercase}
.tc-muted{font-size:.78rem;color:#456673;line-height:1.5}
.tc-sideheading{display:flex;align-items:center;gap:7px;color:#075985;font-size:.72rem;font-weight:800;letter-spacing:.07em;text-transform:uppercase;margin-top:3px}
.tc-sideheading i{font-style:normal;background:#dDF4FC;color:#075985;padding:4px 6px;border-radius:6px;font-size:.69rem}
.tc-sidecard{padding:12px 13px;background:#fff;border:1px solid #c5e4eb;border-radius:13px;line-height:1.65;font-size:.8rem;color:#31596b;box-shadow:var(--tc-shadow)}
.tc-status{display:inline-flex;align-items:center;gap:6px;font-size:.71rem;font-weight:700;color:#35654f;background:#e5f5eb;padding:3px 8px;border-radius:6px}
.tc-status.off{color:#80532c;background:#fff1dc}.tc-status:before{content:'';width:7px;height:7px;border-radius:50%;background:currentColor}
.tc-hero{display:flex;align-items:center;justify-content:space-between;gap:20px;padding:21px 25px;border:1px solid #b9e6f1;border-radius:20px;background:linear-gradient(115deg,#fff 0%,#dDF4FC 65%,#b9e6f1 100%);box-shadow:var(--tc-shadow)}
.tc-hero h1{margin:5px 0 6px;padding:0;font-size:clamp(1.55rem,2.6vw,2.35rem);font-weight:820;line-height:1.17;color:#06243d}
.tc-hero p{margin:0;color:#31596b;font-size:.88rem;line-height:1.55;max-width:720px}
.tc-tags{display:flex;flex-wrap:wrap;gap:6px;margin-top:11px}.tc-tags span{font-size:.7rem;color:#075985;border:1px solid #b9e6f1;border-radius:7px;padding:4px 8px;background:#ffffffc7;font-weight:650}
.tc-hero-mark{flex:none;width:112px;height:112px;display:grid;place-items:center;border:1px solid #b9e6f1;border-radius:28px;background:#ffffff78;box-shadow:inset 0 0 0 7px #ffffff80}
.tc-hero-mark svg{width:76px;height:76px}
.tc-section{display:flex;align-items:center;gap:9px;margin:6px 0 1px}.tc-index{display:grid;place-items:center;width:27px;height:27px;background:#ffd447;border-radius:8px;color:#06243d;font-size:.75rem;font-weight:800}
.tc-section h2{font-size:1.18rem;margin:0;padding:0;font-weight:790;color:#103d53}
.tc-panel-title{font-size:.9rem;color:#103d53;font-weight:760;line-height:1.2;min-height:2.0em;display:flex;align-items:center;gap:7px}
.tc-panel-title b{font-size:.7rem;color:#075985;background:#dDF4FC;border-radius:6px;padding:4px 7px}
.tc-panel-caption{color:#456673;font-size:.77rem;line-height:1.45;min-height:2.8em}
.tc-placeholder{display:grid;place-items:center;aspect-ratio:16/10;background:#edf7fa;border:1px dashed #8ac7d3;border-radius:11px;text-align:center;color:#456673;font-size:.82rem}
.tc-legend{display:flex;gap:10px;flex-wrap:wrap;color:#31596b;font-size:.76rem;align-items:center}.tc-legend span{display:inline-flex;align-items:center;padding:4px 8px;border:1px solid #c5e4eb;border-radius:7px;background:#fff}
.tc-dot{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:6px}
.tc-note{font-size:.77rem;color:#456673;line-height:1.55}
.tc-kpis{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin:2px 0 4px}
.tc-kpi{background:linear-gradient(150deg,var(--tint),#fff 72%);border:1px solid var(--edge);border-radius:16px;padding:14px;min-height:118px;box-shadow:var(--tc-shadow)}
.tc-kpi-head{display:flex;align-items:center;gap:8px}.tc-kpi-icon{display:grid;place-items:center;width:30px;height:30px;flex:none;border-radius:9px;background:var(--tint);color:var(--accent);font-size:17px;font-weight:800;border:1px solid var(--edge)}
.tc-kpi-label{font-size:.77rem;color:#31596b;font-weight:700}.tc-kpi-val{color:#103d53;font-size:clamp(1.45rem,2.2vw,2.05rem);font-weight:820;line-height:1.13;margin:10px 0 3px;font-variant-numeric:tabular-nums;overflow-wrap:anywhere}
.tc-kpi-desc{font-size:.71rem;color:#456673}
.tc-chart{background:#fff;border:1px solid #c5e4eb;border-radius:16px;padding:15px 17px;box-shadow:var(--tc-shadow);min-height:208px}
.tc-chart h3{font-size:.94rem;margin:0 0 3px;font-weight:750;color:#103d53}.tc-chart-sub{font-size:.73rem;color:#456673;margin-bottom:12px}
.tc-donut-layout{display:flex;align-items:center;justify-content:space-around;gap:14px;min-height:132px}.tc-donut{width:126px;height:126px;flex:none;display:grid;place-items:center;border-radius:50%}.tc-donut-inner{width:92px;height:92px;border-radius:50%;background:white;display:flex;flex-direction:column;justify-content:center;align-items:center;color:#456673;font-size:.69rem}.tc-donut-inner strong{font-size:1.65rem;color:#103d53;line-height:1.05}
.tc-distribution{flex:1;max-width:200px}.tc-distribution div{display:flex;align-items:center;gap:7px;font-size:.78rem;color:#31596b;padding:7px 0}.tc-distribution strong{margin-left:auto;color:#103d53;font-variant-numeric:tabular-nums}
.tc-time{font-size:.76rem;color:#456673;margin:7px 0 11px}.tc-time-label{display:flex;justify-content:space-between;gap:8px;margin-bottom:4px}.tc-time strong{color:#103d53;font-weight:750;font-variant-numeric:tabular-nums}
.tc-bar{height:8px;background:#e0eff3;border-radius:99px;overflow:hidden}.tc-bar i{height:100%;display:block;background:var(--accent,#087f8c);border-radius:99px}
.tc-scores{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:7px;margin:8px 0}.tc-score{border:1px solid #c5e4eb;background:#f2fafc;border-radius:11px;padding:10px;color:#31596b;font-size:.71rem}.tc-score strong{display:block;color:#103d53;font-size:1.02rem;margin:5px 0 7px}
.tc-compare{background:#fff;border:1px solid #c5e4eb;border-radius:13px;padding:13px 15px}.tc-compare-row{display:grid;grid-template-columns:76px 1fr;gap:8px;align-items:center;margin:11px 0}.tc-compare-name{font-size:.76rem;font-weight:700;color:#31596b}.tc-compare-line{display:grid;grid-template-columns:1fr 57px;align-items:center;gap:8px;margin:4px 0}.tc-compare-line b{font-size:.72rem;text-align:right;color:#103d53;font-variant-numeric:tabular-nums}
.tc-table-wrap{overflow-x:auto;border:1px solid #c5e4eb;border-radius:12px;margin:3px 0 5px}.tc-table{border-collapse:collapse;width:100%;font-size:.8rem;white-space:nowrap;color:#103d53;margin:0!important;border:0!important}.tc-table th{background:#dDF4FC;color:#075985;font-weight:750;text-align:left}.tc-table th,.tc-table td{padding:9px 11px;border:0!important;border-bottom:1px solid #d4e9ee!important}.tc-table td{background:white}.tc-table tr:nth-child(even) td{background:#f2fafc}.tc-table tr:last-child td{border-bottom:0!important}.tc-table td.num{text-align:right;font-variant-numeric:tabular-nums}
.tc-footer{border-top:1px solid #bfdde5;padding-top:12px;color:#456673;font-size:.75rem;line-height:1.5}
@media(max-width:1050px){.tc-kpis,.tc-scores{grid-template-columns:repeat(2,minmax(0,1fr))}.tc-donut-layout{flex-wrap:wrap}.tc-hero-mark{display:none}}
@media(max-width:550px){.tc-hero{padding:16px}.tc-kpis{gap:8px}.tc-kpi{padding:10px}.tc-compare-row{grid-template-columns:64px 1fr}}

/* Ocean Edition: poster palette, dark ocean header, yellow section markers. */
.tc-hero{position:relative;isolation:isolate;overflow:hidden;background:linear-gradient(120deg,#06243D 0%,#075985 66%,#087F8C 100%);border-color:#16798b;min-height:155px;padding:24px 28px}
.tc-hero:before,.tc-hero:after{content:'';position:absolute;z-index:-1;pointer-events:none;border-radius:50%;width:540px;height:180px;right:-140px;bottom:-145px;background:#36BDCD55;transform:rotate(-9deg)}
.tc-hero:after{right:-100px;bottom:-165px;background:#B9E6F144;transform:rotate(-17deg)}
.tc-hero .tc-overline{color:#B9E6F1}.tc-hero h1{color:#fff;font-size:clamp(1.6rem,3vw,2.55rem);letter-spacing:-.04em}.tc-hero p{color:#DDF4FC}
.tc-hero .tc-tags span{color:#DDF4FC;background:#ffffff12;border-color:#ffffff35}.tc-hero .tc-tags span.tc-modeltag{color:#06243D;background:linear-gradient(110deg,#FFF19A,#F6B92D);border-color:#FFD447;font-weight:800}
.tc-hero-mark{background:#ffffff10;border-color:#ffffff35;box-shadow:inset 0 0 0 7px #ffffff0d}
.tc-index{background:linear-gradient(135deg,#FFF19A,#F6B92D);color:#06243D;border:1px solid #F6B92D}
.tc-section{margin-top:10px}.tc-section h2{color:#103D53}.tc-panel-title b{background:var(--panel-tint,#DDF4FC);color:#06243D}
.tc-panel-title{border-radius:8px;padding:7px 9px;background:var(--panel-tint,#DDF4FC);min-height:2.3em;color:#06243D}
[data-testid="stSidebar"]{background:linear-gradient(165deg,#06243D 0%,#0A3C55 75%,#075985 100%);border-right:1px solid #17465E}
[data-testid="stSidebar"] .tc-brand{color:white}[data-testid="stSidebar"] .tc-brand span{color:#6ED9E5}
[data-testid="stSidebar"] .tc-overline,[data-testid="stSidebar"] .tc-muted{color:#B9E6F1}
[data-testid="stSidebar"] .tc-logo{background:linear-gradient(140deg,#36BDCD,#087F8C);color:#fff;box-shadow:none}
[data-testid="stSidebar"] .tc-sideheading{color:#DDF4FC}[data-testid="stSidebar"] .tc-sideheading i{background:#FFD447;color:#06243D}
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,[data-testid="stSidebar"] [data-testid="stRadio"] label p,[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p{color:#DDF4FC}
[data-testid="stSidebar"] hr{border-color:#ffffff24}
[data-testid="stSidebar"] .tc-sidecard{background:#ffffff0e;border-color:#ffffff26;color:#DDF4FC;box-shadow:none}
[data-testid="stSidebar"] .tc-sidecard strong{color:#fff}
[data-testid="stSidebar"] .tc-legend span{background:#ffffff0e;border-color:#ffffff26;color:#DDF4FC}
[data-testid="stSidebar"] [data-testid="stExpander"] details{background:#ffffff0b;border-color:#ffffff30;box-shadow:none}
[data-testid="stSidebar"] [data-testid="stExpander"] summary{background:#17465E;color:white}
[data-testid="stSidebar"] [data-testid="stExpander"] summary p{color:#fff}
[data-testid="stSidebar"] [data-testid="stExpander"] summary svg{fill:#DDF4FC;color:#DDF4FC}
[data-testid="stSidebar"] [data-testid="stSlider"] [data-testid="stMarkdownContainer"] p{color:#DDF4FC}
[data-testid="stSidebar"] [data-testid="stSlider"] [data-baseweb="slider"]{color:#B9E6F1}
[data-testid="stSidebar"] [data-testid="stButton"] button{background:#DDF4FC;color:#06243D;border-color:#B9E6F1}
[data-testid="stSidebar"] [data-testid="stButton"] button p{color:#06243D}
[data-testid="stSidebar"] [data-testid="stSelectbox"] [data-baseweb="select"]{color:#103D53}
.tc-active{font-size:.77rem;line-height:1.6;color:#DDF4FC;padding:9px 10px;background:#ffffff0e;border:1px solid #ffffff26;border-radius:9px;margin-top:7px}.tc-active b{color:#FFD447}
.tc-safety{border-left:4px solid #F6B92D;background:#FFF7DC;color:#594610;border-radius:8px;padding:9px 13px;font-size:.79rem;line-height:1.5;margin:6px 0 4px}
.tc-kpi{min-height:110px}.tc-kpi:first-child .tc-kpi-icon{background:#FFD447;border-color:#F6B92D;color:#06243D}
.tc-footer{color:#456673}
@media(max-width:550px){.tc-hero{padding:17px}.tc-hero h1{font-size:1.65rem}.tc-kpi{min-height:98px}}

/* Presentation refinement: light controls, ocean header, consistent cards. */
:root{--tc-bg:#f3f7fa;--tc-text:#123348;--tc-muted:#526a79;--tc-border:#d4e4ec;--tc-shadow:0 2px 9px rgba(15,52,74,.05)}
.stApp{background:#f3f7fa;color:var(--tc-text)}
[data-testid="stHeader"]{background:#f3f7faee;color:#123348}
[data-testid="stMainBlockContainer"],.block-container{max-width:1440px;padding-top:2.5rem;padding-bottom:2rem;padding-left:clamp(1rem,2.7vw,2.5rem);padding-right:clamp(1rem,2.7vw,2.5rem)}
[data-testid="stSidebar"]{background:#fff;border-right:1px solid #d4e4ec}
[data-testid="stSidebar"] .tc-brand{color:#103d53}[data-testid="stSidebar"] .tc-brand span{color:#087f8c}
[data-testid="stSidebar"] .tc-overline,[data-testid="stSidebar"] .tc-muted{color:#526a79}
[data-testid="stSidebar"] .tc-sideheading{color:#075985}
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,[data-testid="stSidebar"] [data-testid="stRadio"] label p,[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p,[data-testid="stSidebar"] [data-testid="stSlider"] [data-testid="stMarkdownContainer"] p{color:#31596b}
[data-testid="stSidebar"] hr{border-color:#dce8ee}
[data-testid="stSidebar"] .tc-sidecard{background:#f1f7fa;border-color:#d4e4ec;color:#31596b;box-shadow:none}
[data-testid="stSidebar"] .tc-sidecard strong{color:#103d53}
[data-testid="stSidebar"] .tc-legend span{background:#fff;border-color:#d4e4ec;color:#31596b}
[data-testid="stSidebar"] [data-testid="stExpander"] details{background:#fff;border-color:#d4e4ec}
[data-testid="stSidebar"] [data-testid="stExpander"] summary{background:#f1f7fa;color:#103d53}
[data-testid="stSidebar"] [data-testid="stExpander"] summary p,[data-testid="stSidebar"] [data-testid="stExpander"] summary svg{color:#103d53;fill:#103d53}
[data-testid="stSidebar"] [data-testid="stButton"] button{background:#fff;color:#075985;border-color:#d4e4ec}
[data-testid="stSidebar"] [data-testid="stButton"] button p{color:#075985}
[data-testid="stSidebar"] [data-testid="stSlider"] [data-baseweb="slider"]{color:#087f8c}
.tc-active{background:#e8f4f6;color:#31596b;border-color:#cfe3ea}.tc-active b{color:#075985}
.tc-hero{min-height:0;padding:19px 24px;border-radius:15px;box-shadow:none;background:linear-gradient(110deg,#082c45,#075985 73%,#087f8c)}
.tc-hero h1{font-size:clamp(1.5rem,2.5vw,2.1rem);margin:4px 0 4px}.tc-hero p{font-size:.85rem}.tc-hero-mark{width:82px;height:82px;border-radius:20px}.tc-hero-mark svg{width:56px;height:56px}
.tc-tags{margin-top:9px}.tc-safety{font-size:.75rem;padding:7px 11px;background:#fffae8;border-left-width:3px}
.tc-section{margin:10px 0 3px}.tc-section h2{font-size:1.15rem;letter-spacing:-.02em}
.tc-panel-title{background:#f1f7fa;border-left:3px solid #087f8c;padding:8px 9px;border-radius:6px}.tc-panel-title b{background:#dceef2}.tc-panel-caption{min-height:0;font-size:.76rem}
[data-testid="stImage"] img{border-radius:8px;outline-color:#d4e4ec}
.tc-placeholder{aspect-ratio:8/5;background:#f1f7fa;border-color:#a9c9d4}
.tc-kpi{background:#fff;border-color:#d4e4ec;border-radius:12px;padding:12px;min-height:96px;box-shadow:none}.tc-kpi-val{font-size:clamp(1.35rem,2vw,1.9rem)}.tc-kpi-icon{width:27px;height:27px}.tc-kpi-desc{font-size:.72rem}
.tc-chart{border-radius:12px;box-shadow:none}.tc-table-wrap{border-radius:8px}.tc-table th{background:#e4f0f5}.tc-table th,.tc-table td{padding:8px 10px}
[data-testid="stExpander"] details{border-radius:10px;box-shadow:none}
[data-testid="stFileUploaderDropzone"]{background:#f4fafc;border-color:#9abcc9;padding:10px}
.tc-model-list{font-size:.76rem;color:#31596b}.tc-model-row{display:flex;justify-content:space-between;align-items:center;padding:6px 0;gap:8px;border-bottom:1px solid #e5eef2}.tc-model-row:last-child{border-bottom:0}.tc-model-row b{color:#103d53}.tc-ready{color:#247452;font-weight:650}.tc-missing{color:#956123;font-weight:650}
@media(max-width:700px){.tc-hero{padding:15px}.tc-kpi{min-height:92px}.tc-chart{padding:10px}.tc-donut-layout{justify-content:center}.tc-scores{grid-template-columns:repeat(2,minmax(0,1fr))}}
</style>''')

def section(number, title):
    st.html(f'<div class="tc-section"><span class="tc-index">{number:02d}</span><h2>{escape(title)}</h2></div>')


def legend(entries):
    st.html('<div class="tc-legend">'+''.join(
        f'<span><i class="tc-dot" style="background:{color};border:1px solid #8aa0b4"></i>{escape(text)}</span>'
        for color,text in entries)+'</div>')


def fmt(value, digits=4):
    if isinstance(value,(float,np.floating)):
        if np.isnan(value): return 'N/A'
        if np.isposinf(value): return '∞'
        if np.isneginf(value): return '−∞'
        return f'{value:.{digits}f}'
    if pd.isna(value): return 'N/A'
    return str(value)


def table(frame, digits=4):
    # Plain, high-contrast HTML table; all dynamic strings escaped.
    header=''.join(f'<th scope="col">{escape(str(c))}</th>' for c in frame.columns)
    rows=[]
    for row in frame.itertuples(index=False,name=None):
        cells=[]
        for value in row:
            css=' class="num"' if isinstance(value,(int,float,np.integer,np.floating)) else ''
            cells.append(f'<td{css}>{escape(fmt(value,digits))}</td>')
        rows.append('<tr>'+''.join(cells)+'</tr>')
    if not rows:
        rows.append(f'<tr><td colspan="{len(frame.columns)}">Tidak ada instans terprediksi.</td></tr>')
    st.html('<div class="tc-table-wrap"><table class="tc-table"><thead><tr>'+header+'</tr></thead><tbody>'+''.join(rows)+'</tbody></table></div>')


def preview_frame(rgb, mask_view=False):
    """Letterbox for display ONLY. All downloaded masks retain original size."""
    canvas_w,canvas_h=960,600
    h,w=rgb.shape[:2]
    ratio=min(canvas_w/w,canvas_h/h)
    nw,nh=max(1,round(w*ratio)),max(1,round(h*ratio))
    resized=cv2.resize(rgb,(nw,nh),interpolation=cv2.INTER_NEAREST if mask_view else (cv2.INTER_AREA if ratio<1 else cv2.INTER_LINEAR))
    out=np.full((canvas_h,canvas_w,3),((0,0,0) if mask_view else (237,247,250)),np.uint8)
    x,y=(canvas_w-nw)//2,(canvas_h-nh)//2
    out[y:y+nh,x:x+nw]=resized
    return out


def download(label,data,name,mime,key,help=None):
    st.download_button(label,data,file_name=name,mime=mime,key=key,help=help)


def toolbar(title,frame,name,key,description=None):
    # Place a small CSV action next to the heading, never beside the full table.
    left,right=st.columns([4,1],gap='small')
    with left: st.markdown(f'**{title}**')
    with right: download('↓ CSV',csv_bytes(frame),name,'text/csv',key,help=f'Unduh {title.lower()}')
    table(frame)
    if description: st.caption(description)


def show_kpis(items):
    styles=[('#075985','#dDF4FC','#b9e6f1','∑'),('#075985','#e6f4ff','#c7e4fa','≈'),('#247452','#e4f5eb','#cfe7d9','▦'),('#936000','#fff1c9','#f6db8c','↗')]
    html=[]
    for (label,value,desc), (color,tint,edge,symbol) in zip(items,styles):
        html.append(f'<div class="tc-kpi" style="--accent:{color};--tint:{tint};--edge:{edge}"><div class="tc-kpi-head"><span class="tc-kpi-icon">{symbol}</span><span class="tc-kpi-label">{escape(label)}</span></div><div class="tc-kpi-val">{escape(str(value))}</div><div class="tc-kpi-desc">{escape(desc)}</div></div>')
    st.html('<div class="tc-kpis">'+''.join(html)+'</div>')


def show_distribution(rope,net):
    total=rope+net
    ratio=100*rope/total if total else 0
    bg=f'conic-gradient(#31aaff 0% {ratio:.5f}%,#41dc92 {ratio:.5f}% 100%)' if total else '#dbecef'
    st.html(f'<div class="tc-chart"><h3>Distribusi instans</h3><div class="tc-chart-sub">Komposisi kelas hasil prediksi</div><div class="tc-donut-layout"><div class="tc-donut" style="background:{bg}" role="img" aria-label="{rope} tali dan {net} jaring"><div class="tc-donut-inner"><strong>{total}</strong>instans</div></div><div class="tc-distribution"><div><i class="tc-dot" style="background:#31aaff"></i>Tali<strong>{rope}</strong></div><div><i class="tc-dot" style="background:#41dc92"></i>Jaring<strong>{net}</strong></div></div></div></div>')


def show_timing(speed):
    steps=[('Prapemrosesan','preprocess','#36bdcd'),('Inferensi','inference','#087f8c'),('Pascapemrosesan','postprocess','#075985')]
    total=sum(v for _,k,_ in steps if (v:=speed.get(k)) is not None and np.isfinite(v) and v>=0)
    html=[]
    for title,key,color in steps:
        v=speed.get(key,np.nan)
        v=np.nan if v is None else v
        width=min(100,max(0,100*v/total)) if total and np.isfinite(v) else 0
        html.append(f'<div class="tc-time"><div class="tc-time-label"><span>{title}</span><strong>{fmt(v,1)} ms</strong></div><div class="tc-bar" style="--accent:{color}"><i style="width:{width:.2f}%"></i></div></div>')
    st.html('<div class="tc-chart"><h3>Waktu pemrosesan</h3><div class="tc-chart-sub">Proporsi durasi tiga tahap · CPU</div>'+''.join(html)+'</div>')


def compare_quality(rows):
    html=['<div class="tc-compare">']
    for title,key in [('Precision','Precision piksel'),('Recall','Recall piksel'),('IoU','IoU'),('Dice','Dice')]:
        html.append(f'<div class="tc-compare-row"><div class="tc-compare-name">{title}</div><div>')
        for row in rows:
            value=row[key]; defined=np.isfinite(value)
            width=max(0,min(100,value*100)) if defined else 0
            shown=f'{value*100:.1f}%' if defined else 'N/A'
            color='#31aaff' if row['Kelas']=='trash_rope' else '#41dc92'
            html.append(f'<div class="tc-compare-line"><div class="tc-bar" style="--accent:{color}"><i style="width:{width:.2f}%"></i></div><b>{shown}</b></div>')
        html.append('</div></div>')
    st.html(''.join(html)+'</div>')


def score_cards(row):
    html=[]
    for title,key,color in [('Precision','Precision piksel','#087f8c'),('Recall','Recall piksel','#31aaff'),('IoU','IoU','#075985'),('Dice','Dice','#41dc92')]:
        val=row[key]
        display=f'{val*100:.1f}%' if np.isfinite(val) else 'N/A'
        width=min(100,max(0,val*100)) if np.isfinite(val) else 0
        html.append(f'<div class="tc-score">{title}<strong>{display}</strong><div class="tc-bar" style="--accent:{color}"><i style="width:{width:.1f}%"></i></div></div>')
    st.html('<div class="tc-scores">'+''.join(html)+'</div>')


def extract_instances(result, h, w, image_name):
    masks,records,instances=[],[],[]
    if result.masks is not None and result.boxes is not None:
        for i,(mask,cls,score,box) in enumerate(zip(result.masks.data.cpu().numpy(),result.boxes.cls.cpu().numpy(),result.boxes.conf.cpu().numpy(),result.boxes.xyxy.cpu().numpy()),1):
            cls=int(cls)
            if cls not in NAMES: continue
            if mask.shape!=(h,w):
                raise ValueError('Ukuran mask tidak sesuai dengan citra asli. Periksa versi Ultralytics.')
            m=mask>0.5
            masks.append((cls,m))
            binary=m.astype(np.uint8)
            contours,_=cv2.findContours(binary,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            _,_,bw,bh=cv2.boundingRect(binary)
            records.append({'Citra':image_name,'Instans':i,'Kelas':NAMES[cls],'Confidence':float(score),'Luas mask (px²)':int(m.sum()),'Keliling kontur luar (px)':float(sum(cv2.arcLength(c,True) for c in contours)),'Rasio aspek':safe_div(bw,bh),'Lebar bbox mask (px)':bw,'Tinggi bbox mask (px)':bh})
            instances.append({'cls':cls,'conf':float(score),'box':tuple(np.rint(box).astype(int))})
    return masks, records, instances

@st.cache_resource
def inference_lock():
    return RLock()

def run_inference(rgb, exp, conf):
    with inference_lock():
        path=weight_path(exp)
        model=load_model(path,path.stat().st_mtime_ns)
        t=time.perf_counter()
        input_rgb=prep_image(rgb,exp)
        clahe_ms=(time.perf_counter()-t)*1000 if exp_config(exp)['clahe'] else 0.0
        start=time.perf_counter()
        result=model.predict(source=cv2.cvtColor(input_rgb,cv2.COLOR_RGB2BGR),imgsz=exp_config(exp)['imgsz'],conf=conf,device='cpu',retina_masks=True,verbose=False)[0]
        elapsed=(time.perf_counter()-start)*1000
        return result, elapsed, clahe_ms

def compare_experiments(rgb, gt_masks, image_name, selected_exps, conf, key, run, mode):
    h,w=rgb.shape[:2]
    if run:
        st.session_state.pop('prediction',None)
        st.session_state.pop('comparison',None)
        outputs={}
        with st.status('Membandingkan model secara berurutan…',expanded=True) as status:
            for exp in selected_exps:
                st.write(f'{exp_label(exp)} · {exp_config(exp)["imgsz"]} px')
                try:
                    result,elapsed,clahe_ms=run_inference(rgb,exp,conf)
                    masks,records,instances=extract_instances(result,h,w,image_name)
                    colored=mask_canvas(masks,h,w)
                    binary,isolated=alternate_masks(rgb,masks)
                    packed={cls:np.packbits(combine(masks,cls,h,w).reshape(-1)) for cls in NAMES}
                    outputs[exp]={'records':records,'speed':dict(result.speed),'elapsed':elapsed,'clahe_ms':clahe_ms,'unions':packed,'overlay':png_bytes(overlay(rgb,masks,instances)), 'views':{'Mask berwarna':png_bytes(colored),'Mask biner':png_bytes(binary),'Objek saja':png_bytes(isolated)}}
                    if exp_config(exp)['clahe']: outputs[exp]['input_clahe']=png_bytes(prep_image(rgb,exp))
                    del result,masks,records,instances,colored,binary,isolated
                except Exception as exc:
                    st.error(f'{exp}: {exc}')
            st.session_state['comparison']=(key,outputs)
            status.update(label='Perbandingan selesai' if len(outputs)==len(selected_exps) else 'Perbandingan selesai sebagian',state='complete' if len(outputs)==len(selected_exps) else 'error',expanded=False)
    saved=st.session_state.get('comparison')
    if saved is None or saved[0]!=key:
        st.image(preview_frame(rgb),caption='Pratinjau citra asli',width=480)
        st.info('Klik Jalankan perbandingan untuk menghasilkan hasil dari bobot yang dipilih.'); return
    outputs=saved[1]
    if not outputs:
        st.error('Tidak ada inferensi yang berhasil. Periksa bobot model.'); return
    section(2,'Perbandingan visual antar eksperimen')
    legend([('#31aaff','Tali'),('#41dc92','Jaring')])
    refs=st.columns(2)
    with refs[0]: st.image(preview_frame(rgb),caption='Citra asli',use_container_width=True)
    with refs[1]:
        if gt_masks is not None: st.image(preview_frame(overlay(rgb,gt_masks)),caption='Ground Truth yang sama',use_container_width=True)
        else: st.info('Ground Truth belum diunggah.')
    summaries=[]; metrics=[]; features=[]; files={}
    gt_combined={cls:combine(gt_masks,cls,h,w) for cls in NAMES} if gt_masks is not None else {}
    items=list(outputs.items())
    for start in range(0,len(items),2):
        cols=st.columns(2,gap='medium')
        for col,(exp,o) in zip(cols,items[start:start+2]):
            c=exp_config(exp); records=o['records']; infer=o['speed'].get('inference',np.nan)
            with col:
                with st.container(border=True):
                    st.html(f'<div class="tc-panel-title"><b>{exp}</b>{escape(c["title"])}</div>')
                    st.caption(f'{c["model"]} · {c["imgsz"]} px · confidence {conf:.2f}')
                    st.image(preview_frame(np.array(Image.open(io.BytesIO(o['overlay'])).convert('RGB'))),caption='Prediksi berlabel pada citra asli',use_container_width=True)
                    st.image(preview_frame(np.array(Image.open(io.BytesIO(o['views'][mode])).convert('RGB')),mode!='Objek saja'),caption=mode,use_container_width=True)
                    if 'input_clahe' in o: st.image(preview_frame(np.array(Image.open(io.BytesIO(o['input_clahe'])).convert('RGB'))),caption='Citra masukan setelah CLAHE',use_container_width=True)
                    st.caption(f'{len(records)} instans · inferensi {fmt(infer,1)} ms (CPU)')
                    if not records: st.caption('Tidak ada objek target terprediksi.')
                    download('↓ PNG prediksi',o['overlay'],f'{exp}_prediksi.png','image/png',f'cmp_png_{exp}')
            summaries.append({'Eksperimen':exp,'Resolusi':c['imgsz'],'Confidence ambang':conf,'Tali':sum(r['Kelas']=='trash_rope' for r in records),'Jaring':sum(r['Kelas']=='trash_net' for r in records),'Rerata confidence prediksi':float(np.mean([r['Confidence'] for r in records])) if records else np.nan,'Inferensi CPU (ms)':infer,'CLAHE (ms)':o['clahe_ms'],'Total panggilan prediksi (ms)':o['elapsed']})
            features.extend({'Eksperimen':exp,**r} for r in records)
            files[f'{exp}_prediksi.png']=o['overlay']
            for name,raw in o['views'].items(): files[f'{exp}_{name.replace(" ","_")}.png']=raw
            if 'input_clahe' in o: files[f'{exp}_input_clahe.png']=o['input_clahe']
            if gt_masks is not None:
                for cls in NAMES:
                    p=np.unpackbits(o['unions'][cls],count=h*w).reshape(h,w).astype(bool)
                    g=gt_combined[cls]
                    metrics.append({'Eksperimen':exp,'Kelas':NAMES[cls],**metric_row(g,p)})
                    files[f'{exp}_error_{NAMES[cls]}.png']=png_bytes(error_map(g,p))
    section(3,'Ringkasan perbandingan')
    summary=pd.DataFrame(summaries)
    toolbar('Prediksi dan waktu inferensi',summary,'perbandingan_prediksi.csv','cmp_summary')
    st.caption('Waktu adalah hasil inferensi CPU perangkat yang menjalankan aplikasi, bukan benchmark GPU training. Rerata confidence hanya dari objek terprediksi dan tidak menunjukkan kualitas mask.')
    files['perbandingan_prediksi.csv']=csv_bytes(summary)
    section(4,'Evaluasi kualitas mask per eksperimen')
    if metrics:
        df=pd.DataFrame(metrics)
        toolbar('Metrik piksel per kelas',df,'perbandingan_metrik.csv','cmp_metrics')
        files['perbandingan_metrik.csv']=csv_bytes(df)
        st.caption('IoU, Dice, Precision, Recall dan metrik tambahan dihitung per kelas pada citra ini. N/A berarti penyebut nol. Bukan AP atau mAP dataset.')
    else: st.info('Unggah TXT Ground Truth untuk menghitung IoU, Dice dan metrik piksel lainnya.')
    with st.expander('05 · Ekstraksi fitur bentuk per eksperimen'):
        df=pd.DataFrame(features,columns=['Eksperimen','Citra','Instans','Kelas','Confidence','Luas mask (px²)','Keliling kontur luar (px)','Rasio aspek','Lebar bbox mask (px)','Tinggi bbox mask (px)'])
        toolbar('Fitur bentuk',df,'perbandingan_fitur.csv','cmp_features')
        files['perbandingan_fitur.csv']=csv_bytes(df)
    section(6,'Simpan perbandingan')
    files['citra_asli.png']=png_bytes(rgb)
    if gt_masks is not None: files['ground_truth.png']=png_bytes(overlay(rgb,gt_masks))
    archive=io.BytesIO()
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for name,data in files.items(): z.writestr(name,data)
        z.writestr('KETERANGAN.txt',f'Citra: {image_name}\nEksperimen: {", ".join(outputs)}\nConfidence: {conf:.2f}\nCPU perangkat yang menjalankan aplikasi. Evaluasi per citra, bukan mAP dataset.\n')
    st.download_button('↓ Unduh seluruh perbandingan (ZIP)',archive.getvalue(),f'{Path(image_name).stem}_perbandingan.zip','application/zip',type='primary',key='cmp_zip')

def show_validation():
    configs, history, by_class = [], [], []
    for exp,c in EXPERIMENTS.items():
        configs.append({'Eksperimen':exp+' · '+c['title'],'Model':c['model'],'Resolusi':c['imgsz'],'Batch':c['batch'],'Mosaic (training)':c['mosaic'],'CLAHE':'Ya' if c['clahe'] else 'Tidak','Ultralytics (training)':c['train_version'],'Status bobot':'Tersedia lokal' if weight_path(exp).is_file() else 'Belum tersedia'})
        history.append({'Eksperimen':exp,'Mask Precision (%)':c['precision'],'Mask Recall (%)':c['recall'],'Mask mAP50 (%)':c['ap50'],'Mask mAP50–95 (%)':c['map'],'Inferensi GPU (ms/citra)':c['infer_ms']})
        for cls,vals in zip(NAMES,c['class_metrics']):
            by_class.append({'Eksperimen':exp,'Kelas':NAMES[cls],**dict(zip(['Mask Precision (%)','Mask Recall (%)','Mask AP50 (%)','Mask AP50–95 (%)'],vals))})
    config_df, history_df, class_df = pd.DataFrame(configs), pd.DataFrame(history), pd.DataFrame(by_class)
    tabs=st.tabs(['Konfigurasi','Performa keseluruhan','Performa per kelas','Grafik'])
    with tabs[0]:
        table(config_df)
        st.caption('E5 telah dilatih dan dievaluasi. Status bobot menunjukkan ketersediaan file lokal. E2 berbeda resolusi, batch, dan versi training, sehingga efek resolusi tidak terisolasi.')
        download('↓ CSV konfigurasi',csv_bytes(config_df),'konfigurasi_eksperimen.csv','text/csv','config_csv')
    with tabs[1]:
        table(history_df)
        st.caption('Precision E1 tinggi karena nilai kelas tali 100% pada evaluator, tetapi Recall dan AP tali 0%. Angka ini tidak membuktikan keberhasilan segmentasi tali. Waktu GPU bukan waktu inferensi dashboard CPU.')
        download('↓ CSV hasil validation',csv_bytes(history_df),'perbandingan_validation.csv','text/csv','historical_csv')
    with tabs[2]:
        table(class_df)
        if CLASS_CSV_ERROR:
            st.warning('CSV per kelas E5 tidak dapat digunakan: '+CLASS_CSV_ERROR)
        elif not CLASS_CSV.is_file():
            st.info('Salin comparison_five_experiments_per_class_validation.csv dari Colab ke folder aplikasi untuk menampilkan metrik per kelas E5.')
        st.caption('AP mengukur setiap kelas, sedangkan mAP adalah rata-rata antarkelas. Nilai E2 tali sangat kecil, tetapi bukan nol.')
        download('↓ CSV per kelas',csv_bytes(class_df),'validation_per_kelas.csv','text/csv','history_class_csv')
    with tabs[3]:
        st.markdown('**Mask mAP50 dan mAP50–95 (%)**')
        st.bar_chart(history_df.set_index('Eksperimen')[['Mask mAP50 (%)','Mask mAP50–95 (%)']].dropna(how='all'))
        st.markdown('**Mask AP50–95 per kelas (%)**')
        st.bar_chart(class_df.pivot(index='Eksperimen',columns='Kelas',values='Mask AP50–95 (%)').dropna(how='all'))
        st.caption('Grafik per kelas E5 memerlukan CSV hasil validasi dari Colab.')
    st.caption('Sumber: evaluasi validation notebook E1–E5 (958 citra per eksperimen), evaluator Ultralytics 8.4.220. E5 menggunakan citra CLAHE. Bukan inferensi dashboard per citra. E4 memperoleh Mask mAP50–95 tertinggi. N/A: data belum tersedia di aplikasi.')



# Data asli hasil notebook bagian 25 dan evaluasi 29.1–29.2.
RESULT_ROOTS = (ROOT / 'results' / 'evaluation_final_E4',
                ROOT / 'results' / 'evaluation_final_E4' / 'evaluation_final_E4',
                ROOT / 'evaluation_final_E4')

def result_file(name):
    return next((base / name for base in RESULT_ROOTS if (base / name).is_file()), None)

BEST_SAMPLE_NAME = 'train_4826_view00.jpg'
DEMO_NAMES = {
    'train_4826_view00': 'Jaring · contoh terbaik E4',
    'val_6538_view00': 'Tali · contoh false negative E4',
    'train_443_view00': 'Tali · contoh false positive E4 (tanpa GT tali)',
    'train_5863_view00': 'Jaring · contoh false negative E4',
    'train_3500_view00': 'Jaring · contoh false positive E4 (tanpa GT jaring)',
}

def find_demo_samples():
    demos = {}
    # Prefer the original image and its exact YOLO polygon annotation, if supplied.
    image_dir, label_dir = ROOT / 'samples' / 'images', ROOT / 'samples' / 'labels'
    if image_dir.is_dir():
        for p in sorted(image_dir.iterdir()):
            gt = label_dir / (p.stem + '.txt')
            if p.is_file() and p.suffix.lower() in ('.jpg','.jpeg','.png') and gt.is_file():
                demos[p.stem] = ('polygon', p, gt)
    # Notebook saves the original decoded image and a lossless class-color GT mask.
    # The selected example has exactly one GT instance (net), so the raster also
    # preserves the original GT instance count. Do not infer labels from overlays.
    original = result_file('poster/01_citra_asli.png')
    gt = result_file('poster/05_ground_truth_mask.png')
    if original and gt and Path(BEST_SAMPLE_NAME).stem not in demos:
        demos[Path(BEST_SAMPLE_NAME).stem] = ('raster', original, gt)
    return dict(sorted(demos.items(), key=lambda item: (item[0] != Path(BEST_SAMPLE_NAME).stem, item[0])))


def load_demo(entry):
    kind, image_path, label_path = entry
    raw = image_path.read_bytes()
    with Image.open(io.BytesIO(raw)) as image:
        rgb = np.array(ImageOps.exif_transpose(image).convert('RGB'))
    h,w = rgb.shape[:2]
    if h*w > 24000000:
        raise ValueError('Maksimum 24 megapiksel.')
    if kind == 'polygon':
        return image_path.name, raw, rgb, read_gt(label_path.read_bytes(), h, w)
    with Image.open(label_path) as image:
        raster = np.array(image.convert('RGB'))
    if raster.shape != rgb.shape or h*w != 129600:
        raise ValueError('Ukuran raster GT tidak cocok dengan contoh asli notebook.')
    # PNG saved by cv2.imwrite from BGR: RGB matches COLORS in this app.
    masks = [(cls, np.all(raster == np.array(color,dtype=np.uint8),axis=-1)) for cls,color in COLORS.items()]
    known = np.all(raster == 0,axis=-1)
    for _,m in masks:
        known |= m
    if not known.all() or int(masks[0][1].sum()) != 0 or int(masks[1][1].sum()) != 3052:
        raise ValueError('Mask GT berbeda dari hasil notebook (0 piksel tali dan 3.052 piksel jaring). Gunakan pasangan JPG/TXT asli.')
    return BEST_SAMPLE_NAME, raw, rgb, [(cls,m) for cls,m in masks if m.any()]


def read_result_csv(name):
    path = result_file(name)
    if path is None:
        st.info(f'Berkas hasil belum ditemukan: {name}. Letakkan di results/evaluation_final_E4/.')
        return None, None
    try:
        return pd.read_csv(path), path
    except Exception as exc:
        st.warning(f'CSV {name} tidak dapat dibaca: {exc}')
        return None, None


def show_final_test():
    section(1,'Pengujian akhir model E4')
    st.markdown('E4 dipilih karena memiliki **Mask mAP50–95 validation tertinggi (8,73%)** pada lima eksperimen. Pengujian akhir dilakukan pada 440 citra test; hasil ini tersimpan dari notebook, bukan dihitung ulang saat dashboard dibuka.')
    show_kpis([('Citra test','440','19 citra positif · 421 negatif'),('Mask mAP50','24,37%','Evaluasi tingkat instans'),('Mask mAP50–95','7,76%','Evaluasi tingkat instans'),('Inferensi CPU','502,99 ms','Rata-rata evaluasi piksel per citra')])
    st.caption('Ringkasan di atas berasal dari output notebook final, bagian 25.2 dan 25.5. Ambang confidence minimum evaluator instans 0,001; evaluasi piksel dan fitur bentuk menggunakan 0,25. Waktu pada dashboard dapat berbeda sesuai perangkat.')
    tabs = st.tabs(['Tingkat instans','Tingkat piksel','Fitur & waktu','Contoh visual'])
    with tabs[0]:
        for name,title in [('final_test_summary.csv','Ringkasan evaluator instans'),('final_test_per_class.csv','AP per kelas')]:
            df,path = read_result_csv(name)
            if df is not None:
                toolbar(title,df,name,'final_'+name)
        st.caption('AP adalah hasil pencocokan instans dan kurva precision-recall, bukan IoU satu citra. Confidence minimum 0,001 tidak berarti seluruh prediksi dipakai pada satu ambang operasi.')
    with tabs[1]:
        df,path = read_result_csv('final_pixel_summary.csv')
        if df is not None:
            required = ['Kelas','Precision','Recall','IoU','Dice','TP','TN','FP','FN','MSE','PSNR','SSIM']
            if set(required).issubset(df.columns):
                main = df[['Kelas','Precision','Recall','IoU','Dice']].copy()
                for c in main.columns[1:]:
                    main[c] = pd.to_numeric(main[c],errors='coerce') * 100
                main.columns = ['Kelas','Precision (%)','Recall (%)','IoU (%)','Dice (%)']
                table(main,digits=2)
                st.bar_chart(main.set_index('Kelas').T)
                st.markdown('**Confusion matrix — jumlah piksel seluruh test**')
                table(df[['Kelas','TP','TN','FP','FN']])
                st.markdown('**Metrik tambahan**')
                table(df[['Kelas','MSE','PSNR','SSIM'] + (['SSIM aktif'] if 'SSIM aktif' in df.columns else [])])
                download('↓ CSV piksel asli',path.read_bytes(),path.name,'text/csv','final_pixel_raw')
            else:
                st.warning('Kolom CSV piksel tidak sesuai notebook final.')
        st.caption('Confidence 0,25. Precision, Recall, IoU dan Dice dihitung dari agregat TP/FP/FN piksel per kelas; MSE dan PSNR dari agregat, SSIM adalah rata-rata per citra. Latar belakang dominan dapat membuat SSIM tinggi walaupun segmentasi objek lemah.')
    with tabs[2]:
        shape,path = read_result_csv('final_shape_features.csv')
        if shape is not None:
            cols = ['Area (px2)','Perimeter (px)','Aspect Ratio']
            if set(['Kelas',*cols]).issubset(shape.columns):
                shape_summary=shape.groupby('Kelas')[cols].mean().reset_index()
                shape_summary.insert(1,'Jumlah instans',shape.groupby('Kelas').size().reindex(shape_summary.Kelas).to_numpy())
                table(shape_summary)
                download('↓ CSV fitur asli',path.read_bytes(),path.name,'text/csv','final_shape_raw')
            else:
                st.warning('Kolom CSV fitur bentuk tidak sesuai notebook final.')
        st.caption('Fitur diukur pada seluruh instans prediksi (termasuk kemungkinan false positive). Satuan piksel, bukan ukuran fisik.')
        times,path = read_result_csv('final_inference_time.csv')
        if times is not None and 'Inferensi (ms)' in times:
            v=pd.to_numeric(times['Inferensi (ms)'],errors='coerce').dropna()
            if len(v):
                table(pd.DataFrame([{'Jumlah citra':len(v),'Rata-rata (ms)':v.mean(),'Median (ms)':v.median(),'Minimum (ms)':v.min(),'Maksimum (ms)':v.max()}]),digits=2)
            download('↓ CSV waktu asli',path.read_bytes(),path.name,'text/csv','final_time_raw')
    with tabs[3]:
        panels=[('01_citra_asli.png','Citra asli'),('03_prediksi.png','Prediksi E4'),('02_mask_instans.png','Mask instans'),('04_ground_truth.png','Ground truth')]
        for i in range(0,4,2):
            for col,(name,title) in zip(st.columns(2),panels[i:i+2]):
                with col:
                    path=result_file('poster/'+name)
                    if path:
                        st.image(str(path),caption=title,use_container_width=True)
                    else:
                        st.caption(f'{title} belum tersedia.')
        st.info('Contoh terbaik jaring: train_4826_view00.jpg — IoU 87,68% dan Dice 93,44% pada hasil historis E4. Ini satu contoh, bukan performa rata-rata test.')
        st.markdown('**Coba inferensi ulang:** buka Analisis citra → Contoh siap pakai → Jalankan segmentasi.')
    st.markdown('### Insight dan keterbatasan')
    st.write('Hasil agregat menunjukkan bahwa jaring lebih mudah dikenali daripada tali (IoU 27,04% vs 0,26%). Tali yang tipis dan kontras rendah masih sering terlewat; false positive juga terjadi. E1 pernah diuji pada test sebagai evaluasi pendahuluan, sehingga independensi holdout akhir terbatas. Hasil penelitian belum cukup untuk aplikasi keselamatan penyelam.')
    st.caption('Sumber: notebook final UAS, hasil 29.1–29.2 dan rekap bagian 25; berkas asli dalam results/evaluation_final_E4/.')


def show_about():
    section(1,'Tentang penelitian')
    st.markdown('**Segmentasi Instans Sampah Bawah Laut yang Berpotensi Membahayakan Penyelam Menggunakan YOLOv8-Seg pada Dataset TrashCAN-Instance**')
    st.caption('Noor Khalisa · Teknologi Informasi, Universitas Lambung Mangkurat · UAS Pengolahan Citra Digital')
    st.write('Tali dan jaring di bawah laut berpotensi menyebabkan keterjeratan. Citra bawah laut memiliki kendala kontras dan bentuk objek tipis atau tidak beraturan. Prototipe ini mengidentifikasi kedua kelas secara visual, menghasilkan mask per instans, serta mengukur kualitas segmentasi jika anotasi tersedia.')
    section(2,'Dataset dan alur penelitian')
    show_kpis([('Citra sumber diaudit','4.991','214 positif · 4.777 negatif'),('Training','3.000','2.760 positif · 240 negatif'),('Validation','958','Citra sumber view00'),('Test','440','Citra sumber view00')])
    st.caption('Pool kandidat augmentasi dibentuk sebelum pembagian kelompok video; seluruh versi citra mengikuti subset sumbernya. Audit tidak menemukan irisan video atau parent antarsubset.')
    flow = ['Citra bawah laut + anotasi COCO','Audit data · konversi poligon YOLO · augmentasi','Pembagian berdasarkan video · audit data leakage','Pelatihan E1–E5 · evaluasi validation','E4 terpilih · evaluasi test','Mask instans · fitur bentuk · metrik evaluasi']
    st.html('<div style="max-width:640px;margin:10px auto;text-align:center">'+'<div style="color:#087F8C;font-size:22px;line-height:1.2">↓</div>'.join('<div style="background:#DDF4FC;border:1px solid #8ac7d3;padding:10px;border-radius:9px;color:#103D53;font-weight:650">'+escape(t)+'</div>' for t in flow)+'</div>')
    section(3,'Cara kerja segmentasi')
    st.markdown('**Input citra → prapemrosesan → backbone → neck → head segmentasi → output mask, kelas, confidence dan bounding box.** Backbone mengekstrak fitur, neck menggabungkan fitur lintas skala, dan head segmentasi menghasilkan deteksi serta mask per instans. CLAHE hanya diterapkan pada masukan E5 sesuai konfigurasi eksperimen.')
    st.markdown('[Dataset TrashCAN-Instance](https://doi.org/10.13020/g1gx-y834) · [Repository GitHub](https://github.com/lisaryuna/trashcan-yolov8-seg)')
    st.caption('Prototipe edukasi. Confidence bukan tingkat bahaya dan bukan jaminan keselamatan penyelam.')


with st.sidebar:
    st.html('<div class="tc-brandrow"><div class="tc-logo">≈</div><div><div class="tc-brand">Trash<span>CAN</span></div><div class="tc-overline">Vision Studio</div></div></div><div class="tc-muted">Ruang kerja analisis citra bawah laut</div>')
    st.divider()
    page=st.radio('Ruang kerja',['Analisis citra','Hasil validasi E1–E5','Hasil test E4','Tentang penelitian'],key='tc_page')
    st.divider()
    if page == 'Analisis citra':
        st.html('<div class="tc-sideheading"><i>01</i> Eksperimen & inferensi</div>')
        view_mode=st.radio('Mode analisis',['Satu eksperimen','Perbandingan eksperimen'])
        choices = list(EXPERIMENTS)
        default = next((x for x in ['E4','E3','E2','E1','E5'] if weight_path(x).is_file()), 'E4')
        if view_mode=='Satu eksperimen':
            selected=st.selectbox('Pilih eksperimen',choices,index=choices.index(default),format_func=exp_label)
            selected_exps=[selected]
        else:
            ready=[x for x in EXPERIMENTS if weight_path(x).is_file()]
            selected_exps=st.multiselect('Eksperimen yang dibandingkan',ready,default=([x for x in ['E4','E1'] if x in ready] or ready[:1]),format_func=exp_label)
            selected=selected_exps[0] if selected_exps else 'E4'
        cfg=exp_config(selected)
        WEIGHTS=weight_path(selected)
        imgsz=cfg['imgsz']
        if view_mode=='Satu eksperimen':
            val_map=cfg['map']
            shown_map=f'{val_map:.2f}%' if val_map is not None else 'Belum tersedia'
            st.html(f'<div class="tc-sidecard"><strong>{escape(exp_label(selected))}</strong><br>{cfg["model"]} · {imgsz} px<br>Mosaic (training): {cfg["mosaic"]}<br>CLAHE: {"Ya" if cfg["clahe"] else "Tidak"}<br>Mask mAP50–95 (validation): <strong>{shown_map}</strong></div>')
        with st.expander('Pengaturan lanjutan', expanded=False):
            conf=st.slider('Ambang confidence',0.05,0.95,0.25,0.05,key='tc_conf',help='Ambang minimum prediksi, bukan tingkat bahaya.')
            st.caption('Resolusi mengikuti masing-masing eksperimen. Semua model menggunakan confidence yang sama dalam mode perbandingan.')
            def reset_inference():
                st.session_state['tc_conf']=0.25
            st.button('Reset confidence',on_click=reset_inference,use_container_width=True)
        resolution_label=f'{imgsz} px' if view_mode=='Satu eksperimen' else 'Sesuai eksperimen (640/960 px)'
        st.html(f'<div class="tc-active">Konfigurasi aktif<br><b>{resolution_label}</b> · confidence <b>{conf:.2f}</b></div>')
        st.divider()
        st.html('<div class="tc-sideheading"><i>02</i> Tampilan hasil</div>')
        layout=st.radio('Susunan panel',['4 kolom','2 × 2'],index=1,horizontal=True)
        mode=st.selectbox('Tampilan mask',['Mask berwarna','Mask biner','Objek saja'])
        st.divider()
        st.html('<div class="tc-sideheading"><i>03</i> Kelas sasaran</div>')
        legend([('#31aaff','trash_rope · tali'),('#41dc92','trash_net · jaring')])
        st.divider()
        with st.expander(f'Bobot lokal · {sum(weight_path(x).is_file() for x in EXPERIMENTS)}/5 tersedia'):
            status_rows=[]
            for exp in EXPERIMENTS:
                available=weight_path(exp).is_file()
                status_rows.append(f'<div class="tc-model-row"><b>{exp}</b><span class="tc-{"ready" if available else "missing"}">{"Tersedia" if available else "Belum ada"}</span></div>')
            st.html('<div class="tc-model-list">'+''.join(status_rows)+'</div>')
            st.caption('Bobot best_E1.pt hingga best_E5.pt. Nama unduhan dengan (1) juga terbaca.')
        st.caption('Perangkat inferensi: CPU perangkat yang menjalankan aplikasi.')

st.html('''<div class="tc-hero"><div><div class="tc-overline">Pengolahan Citra Digital / Instance Segmentation</div><h1>TrashCAN Vision Studio</h1><p><strong>Segmentasi instans sampah bawah laut</strong> · Identifikasi visual tali dan jaring, ekstraksi fitur bentuk, serta evaluasi mask terhadap anotasi acuan.</p><div class="tc-tags"><span class="tc-modeltag">YOLOv8-Seg</span><span>TrashCAN-Instance</span><span>Analisis per citra</span></div></div><div class="tc-hero-mark" aria-hidden="true"><svg viewBox="0 0 80 80" fill="none"><rect x="9" y="9" width="62" height="62" rx="14" stroke="#b9e6f1" stroke-width="2.5" stroke-dasharray="5 5"/><path d="M17 51 Q28 36 39 51 T63 51 M17 60 Q28 45 39 60 T63 60" stroke="#36bdcd" stroke-width="3" stroke-linecap="round"/><path d="M24 36 L39 18 55 36 39 45Z" fill="#087f8c" stroke="#b9e6f1" stroke-width="2"/><circle cx="39" cy="30" r="4" fill="#b9e6f1"/></svg></div></div>''')

st.html('<div class="tc-safety"><b>Prototipe penelitian PCD.</b> Skor confidence bukan tingkat bahaya. Objek yang tidak terdeteksi belum tentu tidak ada. Aplikasi tidak menjamin keselamatan penyelam.</div>')
if page == 'Hasil validasi E1–E5':
    section(1,'Hasil validasi E1–E5')
    show_validation()
    st.stop()
if page == 'Hasil test E4':
    show_final_test()
    st.stop()
if page == 'Tentang penelitian':
    show_about()
    st.stop()

section(1,'Input citra dan anotasi')
with st.container(border=True):
    demos = find_demo_samples()
    source = st.radio('Sumber citra',['Contoh siap pakai','Unggah citra sendiri'],index=0 if demos else 1,horizontal=True,key='tc_source')
    if not selected_exps:
        st.info('Pilih eksperimen di sidebar.'); st.stop()
    missing=[x for x in selected_exps if not weight_path(x).is_file()]
    if missing:
        st.warning('Bobot belum tersedia: '+', '.join(weight_path(x).name for x in missing)+'. Salin bobot dari eksperimen terkait, atau pilih eksperimen lain.')
        st.stop()
    if source == 'Contoh siap pakai':
        if not demos:
            st.info('Contoh belum tersedia. Simpan pasangan asli JPG/TXT di samples/images dan samples/labels, atau lengkapi folder results/evaluation_final_E4/poster dengan 01_citra_asli.png dan 05_ground_truth_mask.png dari notebook.')
            st.stop()
        demo = st.selectbox('Pilih contoh test',list(demos),format_func=lambda x: DEMO_NAMES.get(x,x),key='tc_demo')
        try:
            image_name,image_raw,rgb,gt_masks=load_demo(demos[demo])
            h,w=rgb.shape[:2]
        except Exception as exc:
            st.error(f'Contoh tidak dapat dimuat: {exc}'); st.stop()
        st.caption('Citra test dan anotasi acuan asli penelitian. Inferensi dilakukan ulang memakai model dan confidence yang aktif.')
        if demo == Path(BEST_SAMPLE_NAME).stem:
            st.caption('Contoh terbaik jaring pada E4 historis; bukan contoh rata-rata kinerja test.')
    else:
        a,b=st.columns(2,gap='medium')
        with a:
            imgfile=st.file_uploader('Citra bawah laut',type=['jpg','jpeg','png'])
        with b:
            label=st.file_uploader('Ground Truth YOLO-Seg (opsional)',type=['txt'])
        if imgfile is None:
            st.info('Unggah citra atau pilih Contoh siap pakai. Anotasi TXT diperlukan hanya untuk evaluasi terhadap ground truth.'); st.stop()
        try:
            image_raw=imgfile.getvalue()
            image_name=imgfile.name
            with Image.open(io.BytesIO(image_raw)) as im:
                im=ImageOps.exif_transpose(im)
                w,h=im.size
                if h*w>24000000: raise ValueError('Maksimum 24 megapiksel.')
                rgb=np.array(im.convert('RGB'))
            gt_masks=read_gt(label.getvalue(),h,w) if label is not None else None
        except Exception as exc:
            st.error(f'Input tidak dapat diproses: {exc}'); st.stop()
        if label is not None and Path(label.name).stem!=Path(image_name).stem:
            st.warning('Nama gambar dan label berbeda. Pastikan keduanya pasangan yang benar.')
            if not st.checkbox('Saya memastikan anotasi ini milik gambar tersebut.'):
                st.stop()
    with st.expander('Cara menggunakan',expanded=False):
        st.write('Pilih eksperimen di sidebar. Gunakan contoh siap pakai atau unggah JPG/PNG dan TXT pasangannya. Klik Jalankan segmentasi. Buka fitur bentuk dan evaluasi kualitas mask setelah hasil visual muncul. Label TXT kosong sah untuk gambar negatif.')
    st.caption(f'{image_name} · {w} × {h} px · '+('Ground Truth tersedia' if gt_masks is not None else 'Tanpa Ground Truth'))
    key=(hashlib.sha256(image_raw).hexdigest(),image_name,tuple((x,str(weight_path(x)),weight_path(x).stat().st_mtime_ns,weight_path(x).stat().st_size) for x in selected_exps),conf,view_mode)
    st.caption(f'Konfigurasi aktif: {resolution_label} · confidence {conf:.2f} · CPU')
    run=st.button('Jalankan perbandingan' if view_mode=='Perbandingan eksperimen' else 'Jalankan segmentasi',type='primary',use_container_width=True)

if view_mode=='Perbandingan eksperimen':
    compare_experiments(rgb,gt_masks,image_name,selected_exps,conf,key,run,mode)
    st.stop()

if run:
    st.session_state.pop('prediction',None)
    st.session_state.pop('comparison',None)
    try:
        with st.status('Memproses citra…',expanded=True) as status:
            st.write('Menyiapkan model dan citra masukan.')
            st.write('Inferensi YOLOv8-Seg: backbone, neck dan head segmentasi.')
            result,elapsed,clahe_ms=run_inference(rgb,selected,conf)
            st.write('Mask instans, kelas, confidence, dan bounding box diproses.')
            st.session_state['prediction']=(key,result,elapsed,clahe_ms)
            status.update(label='Inferensi selesai',state='complete',expanded=False)
    except Exception as exc:
        st.error(f'Inferensi gagal: {exc}'); st.stop()

saved=st.session_state.get('prediction')
if saved is None or saved[0]!=key:
    st.image(preview_frame(rgb),caption='Pratinjau input',width=480)
    st.info('Klik Jalankan segmentasi untuk memperoleh hasil dengan citra dan konfigurasi aktif. Hasil konfigurasi sebelumnya tidak ditampilkan.'); st.stop()
_,result,elapsed,clahe_ms=saved
try:
    masks,records,instances=extract_instances(result,h,w,image_name)
except Exception as exc:
    st.error(str(exc)); st.stop()

pred=overlay(rgb,masks,instances)
seg=mask_canvas(masks,h,w)
gt_overlay=overlay(rgb,gt_masks) if gt_masks is not None else None
binary_mask,isolated=alternate_masks(rgb,masks)
stem=f'{selected}_{Path(image_name).stem}'
views={'Mask berwarna':(seg,'mask','Warna kelas dan batas instans.'),'Mask biner':(binary_mask,'mask_biner','Putih: objek terprediksi.'),'Objek saja':(isolated,'objek_saja','Piksel asli di dalam mask.')}
mask_image,mask_suffix,mask_caption=views[mode]
files={}
for suffix,image in [('input',rgb),('mask',seg),('mask_biner',binary_mask),('objek_saja',isolated),('prediksi',pred)]:
    files[f'{stem}_{suffix}.png']=png_bytes(image)
if gt_overlay is not None:
    files[f'{stem}_ground_truth.png']=png_bytes(gt_overlay)

section(2,'Hasil visual · sebelum dan sesudah')
if cfg['clahe']:
    enhanced=prep_image(rgb,selected)
    st.image(preview_frame(enhanced),caption='Masukan E5 setelah CLAHE (L pada LAB, clip 2, grid 8×8)',width=480)
    files[f'{stem}_input_clahe.png']=png_bytes(enhanced)
legend([('#31aaff','Tali / rope'),('#41dc92','Jaring / net')])
# Native st.image is used for every panel. No Markdown HTML or base64 images.
panels=[('Citra input',rgb,'Citra asli sebelum inferensi.','input',False),('Mask instans',mask_image,mask_caption,mask_suffix,mode!='Objek saja'),('Prediksi berlabel',pred,'Mask, kelas, skor dan bounding box.','prediksi',False),('Ground Truth',gt_overlay,'Anotasi acuan independen.' if gt_overlay is not None else 'Unggah label untuk evaluasi.','ground_truth',False)]
panels=[panels[i] for i in (0,2,1,3)]
per_row=4 if layout=='4 kolom' else 2
for start_idx in range(0,len(panels),per_row):
    columns=st.columns(per_row,gap='small')
    for j,col in enumerate(columns):
        idx=start_idx+j
        title,image,caption,suffix,is_mask=panels[idx]
        with col:
            with st.container(border=True):
                panel_tint=['#FFE7A1','#D8D5F5','#BCE9D7','#A9DFE7'][idx]
                st.html(f'<div class="tc-panel-title" style="--panel-tint:{panel_tint}"><b>{idx+1:02d}</b>{escape(title)}</div>')
                if image is not None:
                    st.image(preview_frame(image,is_mask),use_container_width=True)
                else:
                    st.html('<div class="tc-placeholder">Anotasi belum tersedia</div>')
                st.html(f'<div class="tc-panel-caption">{escape(caption)}</div>')
                name=f'{stem}_{suffix}.png'
                if image is not None:
                    download('↓ PNG',files[name],name,'image/png',f'panel_{idx}',help=f'Unduh {title.lower()} pada resolusi asli')
                else:
                    st.download_button('↓ PNG',b'',file_name=name,mime='image/png',key=f'panel_{idx}',disabled=True)
st.caption('Prediksi berlabel dan mask instans adalah dua visualisasi dari inferensi yang sama. Ground Truth berasal dari anotasi, bukan hasil model. Bingkai tampilan tidak mengubah mask asli.')
if not records: st.warning('Tidak ada objek target terprediksi. Ini tidak berarti objek pasti tidak ada.')

section(3,'Ringkasan hasil')
st.caption(f'{exp_label(selected)} · {image_name} · {imgsz} px · confidence {conf:.2f} · CPU')
speed=result.speed
infer=speed.get('inference',np.nan)
rope_count=sum(c==0 for c,_ in masks)
net_count=sum(c==1 for c,_ in masks)
show_kpis([('Total instans',len(records),'Seluruh objek terprediksi'),('Tali',rope_count,'trash_rope'),('Jaring',net_count,'trash_net'),('Inferensi',f'{fmt(infer,1)} ms','Perangkat CPU')])
chart_a,chart_b=st.columns(2,gap='medium')
with chart_a: show_distribution(rope_count,net_count)
with chart_b: show_timing(speed)
timing=pd.DataFrame([{'Citra':image_name,'Eksperimen':selected,'Bobot model':WEIGHTS.name,'CLAHE (ms)':clahe_ms,'Resolusi input':imgsz,'Ambang confidence':conf,'Perangkat':'CPU','Prapemrosesan (ms)':speed.get('preprocess',np.nan),'Inferensi (ms)':infer,'Pascapemrosesan (ms)':speed.get('postprocess',np.nan),'Total pemanggilan prediksi (ms)':elapsed,'Instans terprediksi':len(records),'Instans acuan':len(gt_masks) if gt_masks is not None else np.nan}])
files[f'{stem}_waktu.csv']=csv_bytes(timing)
with st.expander('Rincian waktu dan konfigurasi',expanded=False):
    toolbar('Waktu pemrosesan',timing,f'{stem}_waktu.csv','csv_timing','Waktu tiap tahap berasal dari Ultralytics. Total pemanggilan mencakup overhead inferensi, bukan training.')

features=pd.DataFrame(records,columns=['Citra','Instans','Kelas','Confidence','Luas mask (px²)','Keliling kontur luar (px)','Rasio aspek','Lebar bbox mask (px)','Tinggi bbox mask (px)'])
features.insert(0,'Eksperimen',selected)
files[f'{stem}_fitur_bentuk.csv']=csv_bytes(features)
metrics=None
error_images={}
if gt_masks is not None:
    rows=[]
    for cls in NAMES:
        g=combine(gt_masks,cls,h,w); p=combine(masks,cls,h,w)
        rows.append({'Citra':image_name,'Kelas':NAMES[cls],'Instans acuan':sum(c==cls for c,_ in gt_masks),'Instans prediksi':sum(c==cls for c,_ in masks),**metric_row(g,p)})
        error_images[cls]=error_map(g,p)
        files[f'{stem}_error_{NAMES[cls]}.png']=png_bytes(error_images[cls])
    metrics=pd.DataFrame(rows)
    combined=metrics.merge(timing,on='Citra',how='left')
    files[f'{stem}_evaluasi.csv']=csv_bytes(combined)
    main_cols=['Kelas','Instans acuan','Instans prediksi','Precision piksel','Recall piksel','IoU','Dice']
    add_cols=['Kelas','MSE','PSNR (dB)','SSIM']
    files[f'{stem}_metrik_utama.csv']=csv_bytes(metrics[main_cols])
    files[f'{stem}_metrik_tambahan.csv']=csv_bytes(metrics[add_cols])
    for row in rows:
        cm=pd.DataFrame([{'Aktual':'Bukan kelas','Prediksi bukan kelas':row['TN'],'Prediksi kelas target':row['FP']},{'Aktual':'Kelas target','Prediksi bukan kelas':row['FN'],'Prediksi kelas target':row['TP']}])
        files[f'{stem}_confusion_{row["Kelas"]}.csv']=csv_bytes(cm)

# Closed by default, no redundant section titles above the dropdowns.
with st.expander('04 · Ekstraksi fitur bentuk',expanded=False):
    display_features=features.drop(columns=['Citra'])
    left,right=st.columns([4,1],gap='small')
    with left: st.markdown('**Fitur bentuk per instans**')
    with right: download('↓ CSV',files[f'{stem}_fitur_bentuk.csv'],f'{stem}_fitur_bentuk.csv','text/csv','csv_features',help='Unduh fitur bentuk lengkap')
    table(display_features)
    st.caption('Luas mask (px²), keliling kontur luar (px), dan rasio aspek lebar/tinggi. Bukan ukuran fisik objek.')

with st.expander('05 · Evaluasi kualitas mask',expanded=False):
    if metrics is None:
        st.info('Unggah anotasi Ground Truth untuk menghitung metrik per piksel.')
    else:
        tabs=st.tabs(['Metrik utama','Metrik tambahan','Confusion matrix & kesalahan'])
        with tabs[0]:
            toolbar('Precision, Recall, IoU, Dice',metrics[main_cols],f'{stem}_metrik_utama.csv','csv_main')
            st.markdown('**Perbandingan kualitas mask per kelas**')
            legend([('#31aaff','Tali'),('#41dc92','Jaring')])
            compare_quality(rows)
            st.caption('Metrik dihitung dari gabungan mask per kelas pada citra ini, bukan mAP dataset.')
        with tabs[1]:
            toolbar('MSE, PSNR, SSIM',metrics[add_cols],f'{stem}_metrik_tambahan.csv','csv_add','PSNR ∞ untuk mask identik, termasuk dua mask kosong. Latar belakang dapat mendominasi MSE dan SSIM.')
        with tabs[2]:
            legend([('#41dc92','TP · benar'),('#ff5f5a','FP · keliru'),('#ffcd41','FN · terlewat'),('#000000','TN · bukan target')])
            cols=st.columns(2,gap='medium')
            for i,cls in enumerate(NAMES):
                row=rows[i]
                with cols[i]:
                    st.markdown(f'**{NAMES[cls]}**')
                    st.image(preview_frame(error_images[cls],True),use_container_width=True)
                    name=f'{stem}_error_{NAMES[cls]}.png'
                    download('↓ PNG',files[name],name,'image/png',f'error_img_{cls}',help='Unduh visualisasi kesalahan')
                    cm=pd.DataFrame([{'Aktual':'Bukan kelas','Prediksi bukan kelas':row['TN'],'Prediksi kelas target':row['FP']},{'Aktual':'Kelas target','Prediksi bukan kelas':row['FN'],'Prediksi kelas target':row['TP']}])
                    toolbar('Confusion matrix piksel',cm,f'{stem}_confusion_{NAMES[cls]}.csv',f'csv_cm_{cls}')
        st.caption('N/A: penyebut nol; precision dan recall piksel berbeda dari metrik tingkat instans.')
        download('↓ CSV lengkap',files[f'{stem}_evaluasi.csv'],f'{stem}_evaluasi.csv','text/csv','csv_full',help='Semua metrik dan waktu inferensi')

section(6,'Simpan hasil')
archive=io.BytesIO()
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for name,data in files.items(): z.writestr(name,data)
    z.writestr('KETERANGAN_HASIL.txt',f'Citra: {image_name}\nEksperimen: {selected}\nModel: {WEIGHTS.name}\nCLAHE: {cfg["clahe"]}\nResolusi input: {imgsz} px\nConfidence: {conf:.2f}\nPerangkat: CPU\nEvaluasi piksel per citra, bukan mAP dataset.\nGround Truth: {"tersedia" if gt_masks is not None else "tidak tersedia"}\nPrototipe penelitian; bukan jaminan keselamatan penyelam.\n')
left,right=st.columns([3,1.5],gap='medium')
with left:
    st.caption(f'{len(files)+1} file tersedia · gambar resolusi asli, tabel fitur, waktu dan evaluasi (jika ada Ground Truth).')
with right:
    st.download_button('↓ Unduh seluruh hasil (ZIP)',archive.getvalue(),f'{stem}_hasil.zip','application/zip',type='primary',use_container_width=True,key='zip_all')
st.html('<div class="tc-footer"><b>TrashCAN Vision Studio</b> · Prototipe penelitian. Tidak untuk menentukan tingkat bahaya atau menjamin keselamatan penyelam.</div>')
