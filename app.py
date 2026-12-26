from pathlib import Path
from io import BytesIO
import time
import pandas as pd
import streamlit as st
import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision import transforms
from models import build_model

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / 'saved_models'
NAMES = {'M1':'Baseline EfficientNetB0', 'M2':'EfficientNetB0 + ECA', 'M3':'EfficientNetB0 + MixStyle', 'M4':'EfficientNetB0 + Weighted Focal Loss', 'M5':'Proposed model (ECA + MixStyle + Weighted Focal Loss)'}
EXPECTED = {'Common_Rust':0,'Grey_Leaf_Spot':1,'Healthy':2,'Northern_Leaf_Blight':3}

st.set_page_config(page_title='MaizeCare AI', page_icon='🌽', layout='wide')
st.markdown("""<style>
.stApp {background:#f5f7f0;color:#183b2b;}
[data-testid="stSidebar"] {background:#e6eee2;}
[data-testid="stSidebar"] * {color:#183b2b;}
.block-container {max-width:1200px;padding-top:2rem;padding-bottom:3rem;}
.hero {background:linear-gradient(115deg,#123c2b,#286346);border-radius:22px;padding:36px;color:#fff;margin-bottom:24px;}
.hero h1 {color:white;font-size:3rem;margin:0;padding:8px 0;}
.hero p {color:#e1eddf;margin:0;max-width:650px;}
.eyebrow {font-size:12px;letter-spacing:2px;font-weight:700;color:#c7e0aa;}
.tile {background:white;border:1px solid #dce5d8;border-radius:16px;padding:20px;min-height:105px;}
.tile small {color:#52705d;font-weight:600;}.tile h2 {color:#183b2b;margin:5px 0;padding:0;}
[data-testid="stMetric"] {background:white;border:1px solid #dce5d8;border-radius:16px;padding:18px;}
[data-testid="stFileUploaderDropzone"] {background:#e8efe3;border:1px dashed #72977c;border-radius:14px;}
.stProgress > div > div > div > div {background:#367951;}
.stApp h2,.stApp h3 {color:#183b2b;}
</style>""", unsafe_allow_html=True)
st.markdown("""<div class="hero"><div class="eyebrow">PRECISION AGRICULTURE / RESEARCH PROTOTYPE</div><h1>MaizeCare AI</h1><p>Intelligent maize leaf disease classification powered by EfficientNetB0. Upload a leaf image to explore predictions from five trained research models.</p></div>""", unsafe_allow_html=True)
for col, label, value in zip(st.columns(3), ['Disease & health classes','Trained architectures','Inference environment'], ['04','05','CPU']):
    with col:
        st.markdown(f'<div class="tile"><small>{label}</small><h2>{value}</h2></div>', unsafe_allow_html=True)
st.write('')

@st.cache_resource
def load_model(path, modified, mid):
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    if checkpoint['model_id'] != mid:
        raise ValueError('Checkpoint model ID does not match the selected model.')
    cfg = checkpoint['config']
    if cfg['class_to_idx'] != EXPECTED:
        raise ValueError('Unexpected class mapping in checkpoint.')
    names = sorted(cfg['class_to_idx'], key=cfg['class_to_idx'].get)
    model = build_model(mid, len(names), pretrained=False)
    model.load_state_dict(checkpoint['model'], strict=True)
    model.eval()
    tf = transforms.Compose([transforms.Resize((cfg['image_size'],)*2), transforms.ToTensor(), transforms.Normalize(cfg['mean'], cfg['std'])])
    return model, tf, names

available = [mid for mid in NAMES if (MODELS / f'{mid}_best.pt').is_file()]
if not available:
    st.error('No checkpoints found. Copy the *_best.pt files from Google Drive into saved_models beside app.py.')
    st.stop()
with st.sidebar:
    st.header('MaizeCare AI')
    st.caption('RESEARCH MODEL SETTINGS')
    mid = st.selectbox('Trained model', available, index=available.index('M4') if 'M4' in available else 0, format_func=lambda m: f'{m} — {NAMES[m]}')
    st.caption('CPU inference. M4 was selected by validation macro F1.')
    st.write('Supported classes: Common Rust, Grey Leaf Spot, Healthy, Northern Leaf Blight.')
    st.warning('Use maize leaf images only. The model cannot reliably reject unfamiliar plants or diseases.')
path = MODELS / f'{mid}_best.pt'
try:
    model, tf, names = load_model(str(path), path.stat().st_mtime_ns, mid)
except Exception as exc:
    st.error(f'Unable to load checkpoint: {exc}')
    st.stop()

st.subheader('01 / Leaf analysis')
st.caption('Choose a clear photograph of a single maize leaf.')
uploaded = st.file_uploader('Upload a maize leaf image', type=['jpg','jpeg','png','webp'])
if uploaded is not None:
    try:
        with Image.open(BytesIO(uploaded.getvalue())) as im:
            image = ImageOps.exif_transpose(im).convert('RGB')
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        st.error('Invalid or unsupported image.')
        st.stop()
    left, right = st.columns(2)
    with left:
        st.image(image, caption='Uploaded maize leaf', use_container_width=True)
    with right:
        x = tf(image).unsqueeze(0)
        with torch.inference_mode():
            start = time.perf_counter()
            logits = model(x)
            elapsed = (time.perf_counter()-start)*1000
            probs = logits.softmax(1).squeeze(0).tolist()
        idx = max(range(len(probs)), key=probs.__getitem__)
        st.subheader('02 / Diagnostic prediction')
        status = '#28764a' if names[idx] == 'Healthy' else '#a36a19'
        st.markdown(f'<div style="background:white;border-left:5px solid {status};padding:18px;border-radius:12px;color:#183b2b"><small>TOP PREDICTION</small><h2>{names[idx].replace(chr(95), chr(32))}</h2></div>', unsafe_allow_html=True)
        st.metric('Model confidence', f'{probs[idx]:.2%}')
        st.caption(f'CPU forward-pass time: {elapsed:.1f} ms (excluding preprocessing).')
        st.subheader('Class probabilities')
        for name, p in sorted(zip(names, probs), key=lambda v:v[1], reverse=True):
            st.write(f'{name.replace("_", " ")}: {p:.2%}')
            st.progress(float(p))
        st.caption('Softmax confidence is not calibrated certainty. Confirm disease identification independently before treatment.')
else:
    st.info('Your prediction and class probabilities will appear here after you upload an image.')
    st.subheader('Supported leaf conditions')
    for col, name, desc in zip(st.columns(4), ['Common Rust','Grey Leaf Spot','Northern Leaf Blight','Healthy'], ['Rust-coloured pustules','Rectangular grey lesions','Elongated leaf lesions','No target disease detected']):
        with col:
            st.markdown(f'<div class="tile"><small>{name}</small><p>{desc}</p></div>', unsafe_allow_html=True)

st.divider()
st.subheader('03 / Research performance')
with st.expander('View held-out test results'):
    result = ROOT / 'results' / 'test_performance.csv'
    if result.is_file():
        df = pd.read_csv(result)
        cols = ['accuracy','macro_precision','macro_recall','macro_f1','macro_specificity']
        st.dataframe(df[['model']+cols].style.format({c:'{:.2%}' for c in cols}), hide_index=True)
    else:
        st.caption('Optional: copy results/test_performance.csv to display the held-out test metrics.')
    st.caption('Evaluation on the combined dataset; results do not establish independent field generalization.')

st.divider()
st.caption('MaizeCare AI • Maize leaf disease classification research • Decision-support prototype, not a definitive diagnosis.')
