# Model Card — Nursery Botanical Scanner (`EfficientNetB0`)

## Overview
* **Artifact:** `flower_model.keras` (with optional `int8` quantized mobile export `flower_model_quant.tflite`)
* **Backbone & Head:** ImageNet pre-trained **EfficientNetB0** (`include_top=False`, top 20 layers fine-tuned at `1e-5` learning rate) paired with `GlobalAveragePooling2D`, `Dropout(0.3)`, and a 5-unit `Softmax` classifier (~4.06M total parameters)
* **Input Specification:** `224 × 224 × 3` RGB tensor with pixel values in `[0, 255]`
* **Supported Species:** `daisy`, `dandelion`, `roses`, `sunflowers`, `tulips`
* **Abstention Policy:** Default **65% (`0.65`)** confidence cutoff (adjustable from `50%` to `90%` in the UI); predictions below the cutoff return `"Not sure"`

## Intended Use & Boundaries
* **Designed For:** Quick point-of-sale and customer self-service identification of five common garden flowers at a plant nursery.
* **Not Suitable For:**
  * Classifying unlisted ornamental or wild plant species.
  * Assessing plant toxicity, edibility, or medical safety for people or pets.
  * Automated agricultural grading or regulatory botanical certification.

## Dataset & Preprocessing
* **Primary Corpus:** TensorFlow `tf_flowers` (3,670 raw images, licensed under **CC BY 2.0**).
* **Deduplication Audit:** MD5 checksum hashing detected **3 exact duplicates**—two duplicate sunflower files and one identical photo (`15922772266_1167a06620.jpg`) stored under both `roses/` and `tulips/`. Removing those 3 files left **3,667 unique images** and prevented train/test data leakage.
* **Partitioning:** Stratified **75% train / 12.5% validation / 12.5% test** split (`random_state=2026`).
* **Training Augmentation:** Random horizontal flips, rotation (`±12%`), zoom (`±12%`), and contrast adjustments (`±10%`).

## Evaluation Metrics
* **Held-Out Test Accuracy (0% cutoff):** **[~90–91%]** (outperforming the from-scratch Baseline CNN at **[~64–67%]** and Google Teachable Machine at **~87.7%**).
* **Production Cutoff Performance (65% cutoff):** **[~94–95%]** accuracy on answered images while covering **[~89–91%]** of test photos.
* **Backbone Comparison (Validation Peak):**
  * EfficientNetB0 (~4.06M params): **[~91.5%]** (selected for highest accuracy)
  * DenseNet121 (~7.04M params): **[~90–91%]**
  * MobileNetV2 (~2.26M params): **[~88–89%]**

## Error Modes & Explainability
* **Class Overlap:** Roses and tulips account for the majority of off-diagonal confusion due to shared red/pink coloration and cup-shaped petals.
* **Grad-CAM (`top_conv`):** Spatial attention overlays (`inferno` colormap) show strong activation across petals and flower centers on accurate predictions, whereas mistakes typically stem from extreme macro crops, unusual backlighting, or colorful background clutter.
* **Out-of-Scope Behavior:** Everyday non-flower items and unfamiliar plants typically receive diffuse probability scores below `0.65` and trigger the `"Not sure"` fallback.

## Operational Limitations
* Training images consist largely of outdoor daylight photographs; indoor greenhouse lighting, wilted blooms, or heavy occlusion can lower confidence scores.
* Users should confirm plant species with nursery staff before purchase or handling.