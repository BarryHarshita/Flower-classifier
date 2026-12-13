import json
from pathlib import Path
import numpy as np
import tensorflow as tf
import gradio as gr

APP_DIR = Path(__file__).resolve().parent
MODEL_FILE = APP_DIR / "flower_model.keras"
LABELS_FILE = APP_DIR / "class_names.json"

IMG_SIZE = (224, 224)
DEFAULT_THRESHOLD = 0.65  # Default confidence cutoff from Milestone 5

model = tf.keras.models.load_model(MODEL_FILE)
with open(LABELS_FILE, "r", encoding="utf-8") as f:
    class_names = json.load(f)


def identify_flower(image, threshold=DEFAULT_THRESHOLD):
    if image is None:
        return {}, "Please upload a flower photo to begin."

    # EfficientNetB0 expects float32 pixel values in [0, 255]; rescaling is built into the model
    batch = tf.image.resize(np.array(image, dtype="float32"), IMG_SIZE)[None, ...]
    probs = model.predict(batch, verbose=0)[0]
    scores = {label: float(prob) for label, prob in zip(class_names, probs)}
    top_label = max(scores, key=scores.get)

    if scores[top_label] >= threshold:
        note = f"Identified as **{top_label}** ({scores[top_label]:.0%} confidence)."
    else:
        note = (
            "**Not sure.** Confidence is below the selected cutoff. "
            "This photo may be outside the 5 supported flowers "
            "(daisy, dandelion, rose, sunflower, tulip)."
        )
    return scores, note


demo = gr.Interface(
    fn=identify_flower,
    inputs=[
        gr.Image(type="pil", image_mode="RGB", label="Upload a garden flower photo"),
        gr.Slider(
            minimum=0.50,
            maximum=0.90,
            value=DEFAULT_THRESHOLD,
            step=0.05,
            label="Confidence Cutoff",
        ),
    ],
    outputs=[
        gr.Label(num_top_classes=3, label="Top Species Probabilities"),
        gr.Markdown(label="Assistant Recommendation"),
    ],
    title="Nursery Botanical Scanner",
    description=(
        "Identifies daisy, dandelion, rose, sunflower, and tulip photos "
        "with an adjustable confidence cutoff to flag uncertain or out-of-scope images."
    ),
    theme=gr.themes.Soft(),
)

if __name__ == "__main__":
    demo.launch()