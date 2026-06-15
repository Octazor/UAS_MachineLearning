import streamlit as st
import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import io
import os

# ─────────────────────────────────────────
# Konfigurasi Halaman
# ─────────────────────────────────────────
st.set_page_config(
    page_title="Klasifikasi Pensil",
    page_icon="✏️",
    layout="wide",
)

# ─────────────────────────────────────────
# CSS Kustom
# ─────────────────────────────────────────
st.markdown("""
<style>
    .main-title {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1a1a2e;
        text-align: center;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1rem;
        color: #6c757d;
        text-align: center;
        margin-bottom: 2rem;
    }
    .result-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 16px;
        padding: 1.5rem;
        color: white;
        text-align: center;
        margin-top: 1rem;
    }
    .result-label {
        font-size: 1.8rem;
        font-weight: 700;
    }
    .result-conf {
        font-size: 1rem;
        opacity: 0.85;
    }
    .metric-box {
        background: #f8f9fa;
        border-left: 4px solid #667eea;
        border-radius: 8px;
        padding: 0.8rem 1rem;
        margin: 0.5rem 0;
    }
    .info-box {
        background: #e8f4fd;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        font-size: 0.9rem;
        color: #1a6fa8;
        margin-bottom: 1rem;
    }
    div[data-testid="stFileUploader"] {
        border: 2px dashed #667eea;
        border-radius: 12px;
        padding: 1rem;
        background: #f5f3ff;
    }
    div[data-testid="stFileUploader"] * {
        color: #1a1a2e !important;
    }
    div[data-testid="stFileUploaderDropzone"] {
        background: #f5f3ff !important;
    }
    div[data-testid="stFileUploaderDropzone"] p,
    div[data-testid="stFileUploaderDropzone"] span,
    div[data-testid="stFileUploaderDropzone"] button {
        color: #1a1a2e !important;
    }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────
# Bangun & Cache Model MobileNetV2
# ─────────────────────────────────────────
INPUT_SHAPE = (128, 128, 3)
CLASS_NAMES = ["Pensil Kayu", "Pensil Mekanik"]  # 0=pensil_kayu, 1=pensil_mekanik (urutan alfabetis Keras)

# Path model (disimpan di folder yang sama dengan app.py)
MODEL_PATH = os.path.join(os.path.dirname(__file__), "model_mobilenet_terbaik.h5")


@st.cache_resource
def load_model():
    """Memuat model MobileNetV2 dari file bobot terlatih."""
    base = MobileNetV2(input_shape=INPUT_SHAPE, include_top=False, weights="imagenet")
    base.trainable = False
    x = base.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(128, activation="relu")(x)
    output = Dense(1, activation="sigmoid")(x)
    model = Model(inputs=base.input, outputs=output)
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    model.load_weights(MODEL_PATH)
    return model, base


# ─────────────────────────────────────────
# Grad-CAM
# ─────────────────────────────────────────
def make_gradcam(img_array_scaled, model, base_model):
    """Hasilkan heatmap Grad-CAM."""
    # Temukan lapisan konvolusi terakhir
    last_conv = None
    for layer in reversed(base_model.layers):
        if hasattr(layer, "output") and len(layer.output.shape) == 4:
            last_conv = layer.name
            break

    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[base_model.get_layer(last_conv).output, model.output],
    )
    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(img_array_scaled)
        class_channel = preds[:, 0]

    grads = tape.gradient(class_channel, conv_out)
    pooled = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = conv_out[0] @ pooled[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()


def overlay_gradcam(original_img: np.ndarray, heatmap: np.ndarray) -> np.ndarray:
    """Tumpangkan heatmap ke gambar asli."""
    h, w = original_img.shape[:2]
    heatmap_resized = cv2.resize(heatmap, (w, h))
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    colormap = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    colormap_rgb = cv2.cvtColor(colormap, cv2.COLOR_BGR2RGB)
    superimposed = colormap_rgb * 0.4 + original_img * 0.6
    return np.clip(superimposed, 0, 255).astype(np.uint8)


# ─────────────────────────────────────────
# Pra-proses Gambar
# ─────────────────────────────────────────
def preprocess(pil_img: Image.Image):
    img_resized = pil_img.convert("RGB").resize((128, 128))
    arr = np.array(img_resized)
    scaled = arr.astype(np.float32) / 255.0
    return arr, np.expand_dims(scaled, axis=0)


# ─────────────────────────────────────────
# UI Utama
# ─────────────────────────────────────────
st.markdown('<p class="main-title">✏️ Klasifikasi Pensil</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="sub-title">Pensil Mekanik vs Pensil Kayu — berbasis MobileNetV2 + Grad-CAM</p>',
    unsafe_allow_html=True,
)

# ── Sidebar ──────────────────────────────
with st.sidebar:
    st.header("⚙️ Pengaturan")

    show_gradcam = st.toggle("Tampilkan Grad-CAM", value=True)
    threshold = st.slider(
        "Threshold Pensil Kayu (%)", min_value=10, max_value=90, value=50, step=5
    )

    st.divider()
    st.caption("**Model:** MobileNetV2 (Transfer Learning)\n\n**Kelas:** Pensil Mekanik · Pensil Kayu")

# ── Muat Model ───────────────────────────
with st.spinner("Memuat model MobileNetV2..."):
    model, base_model = load_model()

# ── Upload Gambar ─────────────────────────
uploaded = st.file_uploader(
    "📂 Upload gambar pensil (JPG / PNG / JPEG)",
    type=["jpg", "jpeg", "png"],
    label_visibility="collapsed",
)

if uploaded:
    pil_img = Image.open(uploaded)
    original_arr = np.array(pil_img.convert("RGB"))
    arr_128, scaled = preprocess(pil_img)

    # ── Prediksi ─────────────────────────
    prob = float(model.predict(scaled, verbose=0)[0][0])
    # prob mendekati 1 = Pensil Mekanik (kelas 1), prob mendekati 0 = Pensil Kayu (kelas 0)
    is_mekanik = prob > (threshold / 100)
    kelas = CLASS_NAMES[1] if is_mekanik else CLASS_NAMES[0]
    conf = prob if is_mekanik else 1 - prob

    # ── Layout ───────────────────────────
    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.subheader("🖼️ Gambar Input")
        st.image(pil_img, use_container_width=True)

        # Kartu hasil
        emoji = "🖊️" if kelas == "Pensil Mekanik" else "✏️"
        st.markdown(
            f"""
            <div class="result-card">
                <div class="result-label">{emoji} {kelas}</div>
                <div class="result-conf">Keyakinan: {conf * 100:.1f}%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        st.subheader("📊 Detail Prediksi")

        # Probabilitas bar
        st.markdown("**Probabilitas per kelas:**")
        prob_kayu = (1 - prob) * 100
        prob_mekanik = prob * 100

        col_m, col_k = st.columns(2)
        with col_m:
            st.metric("🖊️ Pensil Mekanik", f"{prob_mekanik:.1f}%")
            st.progress(prob_mekanik / 100)
        with col_k:
            st.metric("✏️ Pensil Kayu", f"{prob_kayu:.1f}%")
            st.progress(prob_kayu / 100)

        st.divider()

        # Info gambar
        st.markdown("**Info Gambar:**")
        w, h = pil_img.size
        st.markdown(
            f"""
            <div class="metric-box">📐 Ukuran asli: <strong>{w} × {h} px</strong></div>
            <div class="metric-box">🎨 Mode warna: <strong>{pil_img.mode}</strong></div>
            <div class="metric-box">⚡ Input model: <strong>128 × 128 px</strong></div>
            """,
            unsafe_allow_html=True,
        )

        st.divider()
        st.info(
            f"**Threshold:** Pensil Kayu jika probabilitas > {threshold}%\n\n"
            f"**Nilai mentah model:** `{prob:.4f}`"
        )

    # ── Grad-CAM ─────────────────────────
    if show_gradcam:
        st.divider()
        st.subheader("🔥 Visualisasi Grad-CAM")
        st.caption(
            "Grad-CAM menunjukkan area gambar yang paling memengaruhi keputusan model. "
            "Warna merah = area paling berpengaruh."
        )

        with st.spinner("Menghitung Grad-CAM..."):
            heatmap = make_gradcam(scaled, model, base_model)
            overlay = overlay_gradcam(arr_128, heatmap)

        gc1, gc2, gc3 = st.columns(3)
        with gc1:
            st.image(arr_128, caption="Gambar (128×128)", use_container_width=True)
        with gc2:
            # Heatmap saja
            fig, ax = plt.subplots(figsize=(4, 4))
            ax.imshow(cv2.resize(heatmap, (128, 128)), cmap="jet")
            ax.axis("off")
            buf = io.BytesIO()
            fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0)
            plt.close(fig)
            st.image(buf, caption="Heatmap Grad-CAM", use_container_width=True)
        with gc3:
            st.image(overlay, caption="Overlay Grad-CAM", use_container_width=True)

else:
    # Placeholder saat belum ada gambar
    st.markdown(
        """
        <div style="text-align:center; padding:3rem; color:#aaa; border:2px dashed #ddd; border-radius:12px; margin-top:1rem;">
            <div style="font-size:3rem">📷</div>
            <div style="font-size:1.1rem; margin-top:0.5rem">Upload gambar pensil untuk memulai klasifikasi</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ─────────────────────────────────────────
# Footer
# ─────────────────────────────────────────
st.divider()
st.caption(
    "Model: MobileNetV2 (Transfer Learning, ImageNet) · "
    "Kelas: Pensil Mekanik vs Pensil Kayu · "
    "Fitur: HOG + Grad-CAM Visualization"
)