"""Tampilan Streamlit: upload, jalankan pipeline, dan tampilkan hasil."""

import hashlib
import io

import streamlit as st
from PIL import Image, UnidentifiedImageError

from config import PAGE_CONFIG, TILE_SIZE
from errors.model_load_error import ModelLoadError
from processing.pipeline import segment_image


def process_workflow() -> None:
    st.set_page_config(**PAGE_CONFIG)
    st.title("🌴 Segmentasi Kanal Sawit")
    uploaded = st.file_uploader("Upload gambar RGB", type=["png", "jpg", "jpeg", "bmp"])
    fingerprint = hashlib.sha256(uploaded.getvalue()).hexdigest() if uploaded else None
    if st.session_state.get("image_fingerprint") != fingerprint:
        st.session_state["image_fingerprint"] = fingerprint
        st.session_state.pop("segmentation_result", None)
    if uploaded is None:
        st.info("Upload gambar untuk memulai.")
        return

    try:
        image = Image.open(io.BytesIO(uploaded.getvalue()))
        image.load()
        image = image.convert("RGB")
    except (OSError, ValueError, UnidentifiedImageError):
        st.error("Gambar tidak dapat dibaca. Gunakan gambar PNG, JPG, atau BMP yang valid.")
        return

    st.image(image, caption=f"Gambar input · {image.width}×{image.height}", use_container_width=True)
    if image.size == (TILE_SIZE, TILE_SIZE):
        st.caption("Ukuran 128×128: gambar diproses langsung tanpa pembagian tile.")
    else:
        st.caption("Gambar dibagi menjadi tile 128×128; tepi dipad lalu hasil dipotong ke ukuran asli.")

    if st.button("Proses gambar", use_container_width=True):
        st.session_state.pop("segmentation_result", None)
        bar = st.progress(0)
        try:
            result = segment_image(image, progress=lambda value: bar.progress(value))
        except (ModelLoadError, ValueError, RuntimeError, OSError):
            bar.empty()
            st.error("Proses gagal. Periksa lokasi bobot, kesesuaian model, dan dependensi ekstraksi fitur di kode aplikasi.")
        else:
            st.session_state["segmentation_result"] = result
            bar.empty()

    result = st.session_state.get("segmentation_result")
    if result is not None:
        st.subheader("Hasil segmentasi")
        st.image(result.preview, caption=f"{result.tile_count} tile · {result.preview.shape[1]}×{result.preview.shape[0]}", use_container_width=True)
