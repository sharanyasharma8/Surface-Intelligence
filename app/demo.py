"""Interactive room-surface material visualization demo."""

import io
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

from surface_intelligence.geometry.surface import estimate_quadrilateral
from surface_intelligence.inference.predictor import load_checkpoint, predict_image
from surface_intelligence.rendering.material import render_material


st.set_page_config(page_title="Surface Intelligence", layout="wide")
st.title("Surface Intelligence")
st.caption("Indoor wall and floor segmentation with projective material mapping.")


@st.cache_resource
def get_model(checkpoint_path: str):
    return load_checkpoint(checkpoint_path)


def make_overlay(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    colors = np.zeros_like(image)
    colors[mask == 1] = (245, 90, 70)
    colors[mask == 2] = (70, 150, 245)
    output = image.copy()
    active = mask > 0
    output[active] = (
        image[active].astype(np.float32) * 0.45
        + colors[active].astype(np.float32) * 0.55
    ).astype(np.uint8)
    return output


checkpoint_path = st.sidebar.text_input(
    "Checkpoint path", "results/unet-baseline/best.pt"
)
surface_name = st.sidebar.selectbox("Surface", ["floor", "wall"])
auto_geometry = st.sidebar.checkbox("Estimate surface corners automatically", value=True)
tile_size = st.sidebar.slider("Tile size", min_value=32, max_value=512, value=128, step=16)
rotation = st.sidebar.slider("Texture rotation", -180, 180, 0, 5)
opacity = st.sidebar.slider("Material opacity", 0.0, 1.0, 0.88, 0.02)
lighting_strength = st.sidebar.slider("Lighting preservation", 0.0, 1.0, 0.35, 0.05)

image_file = st.file_uploader("Room photograph", type=["jpg", "jpeg", "png"])
texture_file = st.file_uploader("Tile or marble texture", type=["jpg", "jpeg", "png"])

if image_file and texture_file:
    if not Path(checkpoint_path).is_file():
        st.error(f"Checkpoint not found: {checkpoint_path}. Train a model first.")
        st.stop()

    try:
        model, config, device = get_model(checkpoint_path)
        image = Image.open(image_file).convert("RGB")
        texture = Image.open(texture_file).convert("RGB")
        original = np.asarray(image)
        predicted, latency = predict_image(
            model, image, device, int(config["training"]["image_size"])
        )
        class_id = 2 if surface_name == "floor" else 1
        surface_mask = (predicted == class_id).astype(np.uint8)

        left, right = st.columns(2)
        with left:
            st.subheader("Segmentation")
            st.image(make_overlay(original, predicted), use_container_width=True)
            st.caption(f"Model forward pass: {latency:.2f} ms on {device}")

        if auto_geometry:
            geometry = estimate_quadrilateral(surface_mask)
            corners = geometry["corners"]
            st.caption(
                "Geometry score (heuristic): "
                f"{geometry['confidence_heuristic']:.2f}. Inspect the result."
            )
        else:
            st.info(
                "Enter four surface corners in top-left, top-right, "
                "bottom-right, bottom-left order."
            )
            width, height = image.size
            defaults = [
                (int(width * 0.1), int(height * 0.55)),
                (int(width * 0.9), int(height * 0.55)),
                (int(width * 0.95), int(height * 0.95)),
                (int(width * 0.05), int(height * 0.95)),
            ]
            corners = []
            labels = ["Top-left", "Top-right", "Bottom-right", "Bottom-left"]
            for label, default in zip(labels, defaults, strict=True):
                st.write(label)
                x_col, y_col = st.columns(2)
                x_value = x_col.number_input(
                    f"{label} x", min_value=0, max_value=width - 1,
                    value=default[0], key=f"{label}-x"
                )
                y_value = y_col.number_input(
                    f"{label} y", min_value=0, max_value=height - 1,
                    value=default[1], key=f"{label}-y"
                )
                corners.append([x_value, y_value])

        result = render_material(
            original, surface_mask, np.asarray(texture), corners,
            tile_size=tile_size, opacity=opacity,
            lighting_strength=lighting_strength, texture_rotation=rotation
        )
        with right:
            st.subheader("Material visualization")
            st.image(result, use_container_width=True)
            output = io.BytesIO()
            Image.fromarray(result).save(output, format="PNG")
            st.download_button(
                "Download visualization", data=output.getvalue(),
                file_name="surface-visualization.png", mime="image/png"
            )
    except Exception as error:
        st.error(str(error))
else:
    st.write("Upload a room photograph and a tile or marble texture to begin.")
    st.markdown(
        "Train a model with the experiment runner before using the demo. "
        "The interface does not download weights or datasets automatically."
    )
