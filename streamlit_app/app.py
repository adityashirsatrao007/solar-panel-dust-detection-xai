"""
Solar Panel Dust Detection — Streamlit App
===========================================
EfficientNet-B2 + SVM classification + Grad-CAM heatmap + Grounding DINO bounding boxes.
"""

import io, json, os, re, shutil, warnings
from datetime import datetime
warnings.filterwarnings("ignore")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import streamlit as st
import joblib
from PIL import Image, ImageDraw, ImageFont

st.set_page_config(page_title="Solar Panel Dust Detection", page_icon="☀️", layout="centered")

# ── Cached model loaders ────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading SVM pipeline from Hugging Face...")
def load_pipeline():
    from huggingface_hub import hf_hub_download
    svm_p = hf_hub_download("adityashirsatrao007/solar-panel-dust-xai", "svm_classifier.pkl")
    sc_p  = hf_hub_download("adityashirsatrao007/solar-panel-dust-xai", "scaler.pkl")
    cn_p  = hf_hub_download("adityashirsatrao007/solar-panel-dust-xai", "class_names.json")
    meta_p = hf_hub_download("adityashirsatrao007/solar-panel-dust-xai", "pipeline_meta.json")
    import json
    svm = joblib.load(svm_p)
    scaler = joblib.load(sc_p)
    with open(cn_p) as f:
        labels = json.load(f)
    with open(meta_p) as f:
        meta = json.load(f)
    return svm, scaler, labels, meta


@st.cache_resource(show_spinner="Loading EfficientNet-B2 backbone...")
def load_efficientnet():
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    import tensorflow as tf
    tf.get_logger().setLevel("ERROR")
    from tensorflow.keras.applications import EfficientNetB2
    from tensorflow.keras.applications.efficientnet import preprocess_input
    from tensorflow.keras.layers import GlobalAveragePooling2D
    from tensorflow.keras.models import Model

    base = EfficientNetB2(weights="imagenet", include_top=False, input_shape=(224, 224, 3))
    conv_out = base.layers[-1].output
    pooled_out = GlobalAveragePooling2D()(base.output)
    full_model = Model(inputs=base.input, outputs=[conv_out, pooled_out])
    return full_model, preprocess_input


DINO_LOCAL = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "grounding-dino-tiny")
)


@st.cache_resource(show_spinner="Loading Grounding DINO (dust detector)...")
def load_grounding_dino():
    import torch
    from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
    # Prefer a local copy (avoids re-downloading ~690 MB on every fresh cache).
    local_ok = os.path.exists(os.path.join(DINO_LOCAL, "model.safetensors"))
    src = DINO_LOCAL if local_ok else "IDEA-Research/grounding-dino-tiny"
    print(f"[dino] loading from {src}", flush=True)
    proc = AutoProcessor.from_pretrained(src)
    mdl = AutoModelForZeroShotObjectDetection.from_pretrained(src)
    return proc, mdl


# ── Grad-CAM via SVM gradient ──────────────────────────────────────────────
def gradcam_overlay(conv, grad, img_size):
    hm = np.maximum(np.tensordot(grad, conv, axes=(0, 2)), 0.0)
    hmax = hm.max()
    if hmax > 0:
        hm = hm / hmax
    import matplotlib
    matplotlib.use("Agg")
    cmap = matplotlib.colormaps.get_cmap("jet")
    hm_pil = Image.fromarray(np.uint8(255 * np.clip(hm, 0, 1))).resize(img_size, Image.Resampling.BILINEAR)
    hm_arr = np.array(hm_pil).astype(np.float32) / 255.0
    rgb = cmap(hm_arr)[:, :, :3]
    orig = np.array(Image.new("RGB", img_size, (128, 128, 128))).astype(np.float32) / 255.0
    overlay = (1 - 0.45) * orig + 0.45 * rgb
    return Image.fromarray(np.uint8(255 * np.clip(overlay, 0, 1))), hm_pil


# ── Grounding DINO detection ───────────────────────────────────────────────
BOX_COLORS = ["red", "orange", "#FFD700", "cyan", "magenta", "lime", "#FF69B4", "#00BFFF"]

def detect_dust(image, threshold=0.15):
    import torch
    proc, mdl = load_grounding_dino()
    text = "bird dropping. mud stain. leaf debris. dirt patch. dust spot."
    inputs = proc(images=image, text=text, return_tensors="pt")
    with torch.no_grad():
        outputs = mdl(**inputs)
    target_sizes = torch.tensor([image.size[::-1]])
    results = proc.image_processor.post_process_object_detection(
        outputs, threshold=threshold, target_sizes=target_sizes
    )[0]

    scores = results["scores"].numpy()
    boxes = results["boxes"].numpy()
    labels_raw = results["labels"].tolist()

    tok = proc.tokenizer
    encoded = tok(text, return_tensors="pt")
    tokens = tok.convert_ids_to_tokens(encoded.input_ids[0].tolist())
    phrases = [p.strip() for p in text.split(".") if p.strip()]

    phrase_map = {}
    phrase_idx = 0
    i = 1
    while i < len(tokens) - 1 and phrase_idx < len(phrases):
        if tokens[i] == ".":
            i += 1
            continue
        start = i
        while i < len(tokens) - 1 and tokens[i] != ".":
            i += 1
        phrase_map[start] = phrases[phrase_idx]
        phrase_idx += 1
        i += 1

    labels = []
    for lid in labels_raw:
        best = min(phrase_map.keys(), key=lambda k: abs(k - lid), default=None)
        labels.append(phrase_map.get(best, f"dust {lid}"))

    img_w, img_h = image.size
    img_area = img_w * img_h
    keep = []
    for idx in range(len(scores)):
        x1, y1, x2, y2 = boxes[idx]
        box_area = (x2 - x1) * (y2 - y1)
        if box_area < 0.5 * img_area:
            keep.append(idx)
    if not keep:
        keep = list(range(len(scores)))

    return scores[keep], boxes[keep], [labels[i] for i in keep]


def draw_boxes(image, scores, boxes, labels, width=3):
    draw_img = image.copy()
    draw = ImageDraw.Draw(draw_img)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
    except OSError:
        font = ImageFont.load_default()

    for i, (score, box, label) in enumerate(zip(scores, boxes, labels)):
        x1, y1, x2, y2 = box.astype(int)
        color = BOX_COLORS[i % len(BOX_COLORS)]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=width)
        text = f"{label} {score:.0%}"
        tw, th = draw.textbbox((0, 0), text, font=font)[2:4]
        draw.rectangle([x1, y1 - th - 6, x1 + tw + 4, y1], fill=color)
        draw.text((x1 + 2, y1 - th - 4), text, fill="black", font=font)

    return draw_img


# ── Full analysis pipeline ─────────────────────────────────────────────────
def analyze(image: Image.Image):
    svm, scaler, labels, meta = load_pipeline()
    model, preprocess = load_efficientnet()

    img_resized = image.convert("RGB").resize((224, 224))
    arr = preprocess(np.expand_dims(np.array(img_resized, dtype=np.float32), 0))
    conv, pooled = model.predict(arr, verbose=0)
    pooled, conv = pooled[0], conv[0]

    z = scaler.transform(pooled.reshape(1, -1))
    probs = svm.predict_proba(z)[0]
    idx = int(np.argmax(probs))
    label = labels[idx] if idx < len(labels) else str(idx)
    conf = float(probs.max())
    dirty_idx = labels.index("dirty") if "dirty" in labels else len(probs) - 1
    dustiness = float(probs[dirty_idx]) * 100

    zs = scaler.transform(pooled.reshape(1, -1)).ravel()
    gamma = float(getattr(svm, "_gamma", svm.gamma) or (1.0 / zs.shape[0]))
    sv = svm.support_vectors_
    dual = np.asarray(svm.dual_coef_)
    alpha_y = dual[0] if dual.ndim == 1 else dual.sum(axis=0)
    k = np.exp(-gamma * ((zs[None, :] - sv) ** 2).sum(axis=1))
    grad = -2.0 * gamma * (alpha_y * k)[:, None] * (zs[None, :] - sv)
    grad = grad.sum(axis=0) / np.maximum(scaler.scale_, 1e-12)

    grad_overlay, grad_heatmap = gradcam_overlay(conv, grad, image.convert("RGB").size)

    det_scores, det_boxes, det_labels = detect_dust(image.convert("RGB"))
    boxed_img = draw_boxes(image.convert("RGB"), det_scores, det_boxes, det_labels)
    n_spots = len(det_scores)

    return label, conf, dustiness, probs, grad_overlay, grad_heatmap, boxed_img, n_spots


# ── Local history (survives app restarts) ──────────────────────────────────
HISTORY_DIR = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "history")
)
HISTORY_LIMIT = 24  # keep the most recent N analyses, prune the rest


def history_entries():
    """Newest-first list of saved analyses. Corrupt entries are skipped."""
    if not os.path.isdir(HISTORY_DIR):
        return []
    entries = []
    for name in os.listdir(HISTORY_DIR):
        d = os.path.join(HISTORY_DIR, name)
        meta_path = os.path.join(d, "meta.json")
        if not os.path.isfile(meta_path):
            continue
        try:
            with open(meta_path, encoding="utf-8") as f:
                meta = json.load(f)
        except (OSError, ValueError):
            continue
        meta["_dir"] = d
        entries.append(meta)
    entries.sort(key=lambda m: m.get("saved_at", ""), reverse=True)
    return entries


def save_history(image, analysis, source_name):
    """Write the image + every rendered artefact to history/, then prune."""
    label, conf, dustiness, probs, grad_overlay, grad_heatmap, boxed_img, n_spots = analysis
    os.makedirs(HISTORY_DIR, exist_ok=True)

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", os.path.splitext(source_name or "image")[0])[:40] or "image"
    entry_dir = os.path.join(HISTORY_DIR, f"{stamp}_{slug}")
    # Same second twice (e.g. re-upload after a prune) — keep both, don't clobber.
    suffix = 1
    while os.path.exists(entry_dir):
        suffix += 1
        entry_dir = os.path.join(HISTORY_DIR, f"{stamp}_{slug}_{suffix}")
    os.makedirs(entry_dir, exist_ok=True)

    rgb = image.convert("RGB")
    # Cap stored resolution and use JPEG for photo-like artefacts: a full-size
    # PNG of the boxed image is ~10 MB, which adds up across 24 entries.
    rgb.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
    rgb.save(os.path.join(entry_dir, "original.jpg"), quality=88, optimize=True)
    grad_overlay.save(os.path.join(entry_dir, "gradcam.jpg"), quality=88, optimize=True)
    grad_heatmap.save(os.path.join(entry_dir, "heatmap.png"), optimize=True)
    boxed_img.save(os.path.join(entry_dir, "boxes.jpg"), quality=88, optimize=True)

    meta = {
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "source_name": source_name or "image",
        "label": label,
        "confidence": round(float(conf), 4),
        "dustiness": round(float(dustiness), 2),
        "probabilities": {lbl: round(float(p), 4) for lbl, p in zip(["clean", "dirty"], probs)},
        "n_spots": int(n_spots),
    }
    with open(os.path.join(entry_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    for old in history_entries()[HISTORY_LIMIT:]:
        shutil.rmtree(old["_dir"], ignore_errors=True)

    return entry_dir


@st.cache_data(show_spinner="Running analysis...", max_entries=8)
def analyze_and_store(file_bytes: bytes, filename: str):
    """Analyse once per distinct upload and persist it. Cached so Streamlit
    reruns (every widget interaction) don't duplicate history entries."""
    image = Image.open(io.BytesIO(file_bytes))
    analysis = analyze(image)
    save_history(image, analysis, filename)
    return analysis


# ── UI ──────────────────────────────────────────────────────────────────────
st.title("☀️ Solar Panel Dust Detection")
st.caption("EfficientNet-B2 + SVM · Grad-CAM · Grounding DINO Bounding Boxes · "
           "[GitHub](https://github.com/adityashirsatrao007/solar-panel-dust-detection-xai)")

with st.sidebar:
    st.header("About")
    st.markdown(
        "Upload a solar panel photo. The system performs **three tasks**:\n"
        "1. **Classification** — Clean vs Dirty (SVM)\n"
        "2. **Grad-CAM** — Heatmap of evidence regions\n"
        "3. **Bounding Boxes** — Zero-shot dust localization (Grounding DINO)"
    )
    st.divider()
    st.markdown("**Architecture**")
    st.code(
        "EfficientNet-B2 (frozen) → GAP 1408-d\n"
        "  → RBF-SVM (classification)\n"
        "  → SVM-gradient Grad-CAM (heatmap)\n"
        "Grounding DINO-tiny (bounding boxes)",
        language=None,
    )
    st.divider()
    _, _, _, meta = load_pipeline()
    st.markdown("**Model metrics**")
    c1, c2 = st.columns(2)
    c1.metric("Accuracy", f"{meta['scores']['accuracy']*100:.1f}%")
    c2.metric("AUC-ROC", f"{meta['scores']['auc']:.4f}")
    c1.metric("CV Acc", f"{meta['scores']['cv_accuracy']*100:.1f}%")
    c2.metric("Train", f"{meta['train_samples']:,}")
    st.divider()
    st.caption("v007 · 3,787 merged corpus · External: 98.2% / 99.7%")

uploaded = st.file_uploader("Upload a solar panel image", type=["jpg", "jpeg", "png"])

if uploaded:
    label, conf, dustiness, probs, grad_overlay, grad_heatmap, boxed_img, n_spots = \
        analyze_and_store(uploaded.getvalue(), uploaded.name)

    col_a, col_b = st.columns([1, 1])
    with col_a:
        if dustiness > 50:
            st.error(f"### 🔴 {label.upper()} — {dustiness:.1f}% dustiness")
        elif dustiness > 20:
            st.warning(f"### 🟡 {label.upper()} — {dustiness:.1f}% dustiness")
        else:
            st.success(f"### 🟢 {label.upper()} — {dustiness:.1f}% dustiness")
    with col_b:
        st.metric("Confidence", f"{conf*100:.1f}%")

    st.markdown("**Class probabilities**")
    prob_cols = st.columns(2)
    for i, lbl in enumerate(["clean", "dirty"]):
        prob_cols[i].progress(probs[i], text=f"{lbl}: {probs[i]*100:.1f}%")

    st.divider()

    st.subheader("🔍 Grad-CAM — Where the model looks")
    st.caption("Red/yellow = regions driving the 'dirty' decision. Blue = considered clean.")
    g1, g2 = st.columns(2)
    with g1:
        st.image(grad_overlay, caption="Grad-CAM overlay", use_container_width=True)
    with g2:
        st.image(grad_heatmap, caption="Raw heatmap", use_container_width=True)

    st.divider()

    st.subheader("📦 Bounding Boxes — Dust localization")
    if n_spots > 0:
        st.caption(f"Grounding DINO found **{n_spots}** dirty spot(s).")
        st.image(boxed_img, caption="Grounding DINO bounding boxes", use_container_width=True)
    else:
        st.success("No dirty spots detected — panel appears clean.")

else:
    st.info("Upload a solar panel image to get started.")
    st.markdown("---")
    st.markdown("**Three AI systems work together:**")
    st.markdown("""
    | System | Purpose | Method |
    |--------|---------|--------|
    | **Classification** | Clean or Dirty? | EfficientNet-B2 + RBF-SVM |
    | **Grad-CAM** | Where is the evidence? | SVM-gradient heatmap |
    | **Bounding Boxes** | Where is the dust? | Grounding DINO (zero-shot) |
    """)
    st.markdown("**External validation:** 98.24% / 99.74% on two independent datasets.")

# ── Saved history ──────────────────────────────────────────────────────────
st.divider()
entries = history_entries()

with st.expander(f"🕘 Previous analyses — {len(entries)} saved locally", expanded=not uploaded):
    if not entries:
        st.caption(
            "Nothing saved yet. Every image you analyse is stored in `history/` "
            "so you can revisit it after restarting the app."
        )
    else:
        st.caption(
            f"Stored in `history/` · keeping the {HISTORY_LIMIT} most recent. "
            "Thumbnails are the images you uploaded."
        )
        cols = st.columns(4)
        for i, m in enumerate(entries):
            with cols[i % 4]:
                thumb = os.path.join(m["_dir"], "original.jpg")
                if os.path.isfile(thumb):
                    st.image(thumb, use_container_width=True)
                icon = "🔴" if m["dustiness"] > 50 else "🟡" if m["dustiness"] > 20 else "🟢"
                st.caption(f"{icon} **{m['label'].upper()}** · {m['dustiness']:.1f}%")
                st.caption(f"{m['saved_at'][:16].replace('T', ' ')} · {m['n_spots']} box(es)")

        st.divider()
        st.markdown("**Open a past analysis**")
        choice = st.selectbox(
            "Saved analyses",
            options=list(range(len(entries))),
            format_func=lambda i: (
                f"{entries[i]['saved_at'][:16].replace('T', ' ')} — "
                f"{entries[i]['label'].upper()} {entries[i]['dustiness']:.1f}% "
                f"({entries[i]['source_name']})"
            ),
            label_visibility="collapsed",
        )
        m = entries[choice]
        icon = "🔴" if m["dustiness"] > 50 else "🟡" if m["dustiness"] > 20 else "🟢"
        st.markdown(f"### {icon} {m['label'].upper()} — {m['dustiness']:.1f}% dustiness")
        st.caption(
            f"{m['source_name']} · saved {m['saved_at'][:16].replace('T', ' ')} · "
            f"confidence {m['confidence'] * 100:.1f}% · {m['n_spots']} box(es)"
        )

        pairs = [("original.jpg", "Uploaded image"),
                 ("boxes.jpg", "Grounding DINO boxes"),
                 ("gradcam.jpg", "Grad-CAM overlay"),
                 ("heatmap.png", "Raw heatmap")]
        for row in range(0, len(pairs), 2):
            c1, c2 = st.columns(2)
            for col, (fname, cap) in zip((c1, c2), pairs[row:row + 2]):
                path = os.path.join(m["_dir"], fname)
                if os.path.isfile(path):
                    with col:
                        st.image(path, caption=cap, use_container_width=True)
