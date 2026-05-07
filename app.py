import os
import pickle
import numpy as np
import gradio as gr
from PIL import Image

import tensorflow as tf
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.layers import Attention

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
MODEL_PATH     = r"C:\Users\dhrit\OneDrive\Desktop\image-cap\new_att_model_epoch_20 (1).h5"
TOKENIZER_PATH = r"C:\Users\dhrit\OneDrive\Desktop\image-cap\tokenizer.pkl"
MAX_LENGTH     = 37
# ─────────────────────────────────────────────


# ── Patch for Keras version mismatch ──────────
class FixedAttention(Attention):
    @classmethod
    def from_config(cls, config):
        if callable(config.get("score_mode")):
            config["score_mode"] = "dot"
        return super().from_config(config)


# ── Load ResNet50 feature extractor ──────────
print("Loading ResNet50 feature extractor...")
base = ResNet50(weights="imagenet", include_top=False)
cnn  = Model(inputs=base.input, outputs=base.output)


def extract_features(pil_image: Image.Image) -> np.ndarray:
    """Resize → preprocess → ResNet50 → (1, 49, 2048)"""
    img  = pil_image.convert("RGB").resize((224, 224))
    arr  = img_to_array(img)
    arr  = np.expand_dims(arr, axis=0)
    arr  = preprocess_input(arr)
    feat = cnn.predict(arr, verbose=0)   # (1, 7, 7, 2048)
    feat = feat.reshape((1, 49, 2048))   # spatial flatten
    return feat


# ── Load caption model ─────────────────────────
print("Loading caption model...")
caption_model = load_model(
    MODEL_PATH,
    custom_objects={"Attention": FixedAttention}
)

# ── Load tokenizer ─────────────────────────────
print("Loading tokenizer...")
with open(TOKENIZER_PATH, "rb") as f:
    tokenizer = pickle.load(f)

print("✅ All models loaded successfully!")


# ── Caption generation ────────────────────────
def generate_caption(photo_feat: np.ndarray) -> str:
    caption = "startseq"

    for _ in range(MAX_LENGTH):
        seq  = tokenizer.texts_to_sequences([caption])[0]
        seq  = pad_sequences([seq], maxlen=MAX_LENGTH, padding="post")
        pred = caption_model.predict([photo_feat, seq], verbose=0)
        idx  = np.argmax(pred)
        word = tokenizer.index_word.get(idx, None)

        if word is None or word == "endseq":
            break
        if word == "<unk>":
            continue

        caption += " " + word

    final_caption = caption.replace("startseq", "").replace("endseq", "").strip()
    return final_caption.capitalize() if final_caption else "Unable to generate a caption."


# ── Gradio handler ────────────────────────────
def caption_image(image: Image.Image):
    if image is None:
        return "Please upload an image."
    feat    = extract_features(image)
    caption = generate_caption(feat)
    return caption


# ── Custom CSS ─────────────────────────────────
custom_css = """
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Sans:wght@300;400;500;700&display=swap');

body, .gradio-container {
    background: #f5f0e8 !important;
    font-family: 'DM Sans', sans-serif !important;
    color: #0d0d0d !important;
}

.gradio-container {
    max-width: 1100px !important;
    margin: auto !important;
    padding-top: 30px !important;
}

/* HERO */
.hero {
    text-align: center;
    padding: 3rem 1rem 2rem;
    border-bottom: 1.5px solid #d6cfc4;
    margin-bottom: 2rem;
}
.hero-eyebrow {
    font-size: 0.72rem;
    letter-spacing: 0.25em;
    text-transform: uppercase;
    color: #c9a84c;
    margin-bottom: 0.6rem;
}
.hero-title {
    font-family: 'DM Serif Display', serif;
    font-size: 3.2rem;
    line-height: 1.1;
    margin-bottom: 0.7rem;
}
.hero-title em {
    color: #b5451b;
    font-style: italic;
}
.hero-sub {
    font-size: 1rem;
    color: #555;
    font-weight: 300;
    max-width: 600px;
    margin: auto;
    line-height: 1.7;
}

/* LABELS */
.section-label {
    font-size: 0.72rem;
    letter-spacing: 0.22em;
    text-transform: uppercase;
    color: #c9a84c;
    margin-bottom: 10px;
    display: block;
}

/* IMAGE PANEL */
.image-panel {
    border: 1.5px solid #d6cfc4;
    border-radius: 10px;
    overflow: hidden;
    box-shadow: 6px 6px 0 #d6cfc4;
    background: white;
    padding: 12px;
}

/* CAPTION CARD */
.caption-card textarea {
    background: #0d0d0d !important;
    color: #f5f0e8 !important;
    border: none !important;
    border-radius: 10px !important;
    font-family: 'DM Serif Display', serif !important;
    font-size: 1.4rem !important;
    line-height: 1.6 !important;
    font-style: italic !important;
    padding: 24px !important;
    min-height: 180px !important;
    box-shadow: 0 10px 30px rgba(13,13,13,0.08) !important;
}

/* BUTTON */
button.primary {
    background: #0d0d0d !important;
    color: #f5f0e8 !important;
    border: none !important;
    border-radius: 6px !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 0.82rem !important;
    letter-spacing: 0.18em !important;
    text-transform: uppercase !important;
    padding: 16px 28px !important;
    font-weight: 600 !important;
    transition: all 0.2s ease !important;
}
button.primary:hover {
    background: #b5451b !important;
    transform: translateY(-1px);
}

/* UPLOAD */
.upload-box {
    border: 2px dashed #d6cfc4 !important;
    border-radius: 10px !important;
    background: #fff !important;
}

/* FOOTER */
.footer {
    text-align: center;
    font-size: 0.72rem;
    color: #999;
    letter-spacing: 0.1em;
    margin-top: 3rem;
    border-top: 1px solid #d6cfc4;
    padding-top: 1.4rem;
}
"""


# ── Gradio UI ─────────────────────────────────
with gr.Blocks(css=custom_css, title="Visionary — AI Caption Generator") as demo:

    gr.HTML("""
    <div class="hero">
        <div class="hero-eyebrow">✦ Deep Learning · Vision & Language ✦</div>
        <div class="hero-title">See the <em>story</em><br>inside your image</div>
        <div class="hero-sub">
            Upload any photo and let the model read it — generating a natural-language caption in seconds.
        </div>
    </div>
    """)

    with gr.Row(equal_height=True):
        with gr.Column(scale=1):
            gr.HTML('<div class="section-label">① Choose an image</div>')
            img_input = gr.Image(
                type="pil",
                label="",
                elem_classes="image-panel upload-box",
                height=420
            )

            run_btn = gr.Button("✦ Generate Caption", variant="primary")

        with gr.Column(scale=1):
            gr.HTML('<div class="section-label">② Generated Caption</div>')
            caption_out = gr.Textbox(
                label="",
                lines=8,
                elem_classes="caption-card",
                interactive=False
            )

    run_btn.click(fn=caption_image, inputs=img_input, outputs=caption_out)
    img_input.change(fn=caption_image, inputs=img_input, outputs=caption_out)

    gr.HTML("""
    <div class="footer">
        Visionary · Image Caption Generator · Powered by TensorFlow & ResNet50
    </div>
    """)

if __name__ == "__main__":
    demo.launch()