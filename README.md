# Flower Identifier - AI Based Flower Classification

A computer vision web application that identifies **five garden flower species** (`daisy`, `dandelion`, `roses`, `sunflowers`, `tulips`) from user-uploaded photos. Built with TensorFlow/Keras (**EfficientNetB0**) and **Gradio**, the app includes an interactive confidence slider (defaulting to **65%**) so uncertain or non-flower photos are flagged as `"Not sure"` rather than mislabeled.

## Project Layout

```text
Flower-Identifier/
  notebooks/
│   ├── Flower_classifierH.ipynb      # End-to-end 5-class training, evaluation, Grad-CAM & TFLite
│   └── stretch_goalsH.ipynb    # 6-class 'other' rejection & Lotus species expansion
├── flower_model_quant.tflite           # Quantized int8 TensorFlow Lite mobile export
├── class_names.json                    # Ordered class label list
├── app.py                              # Standalone Gradio web app with interactive threshold slider
├── requirements.txt                    # Python package dependencies
├── MODEL_CARD.md                       # Model documentation, metrics, and limitations
├── README.md                           # Setup guide, benchmark tables, and dataset attribution
├── report.pdf                          # Summary report / presentation slides
└── .gitignore                          # Excludes raw dataset directories and local caches


## Model Download

The trained Flower Classification model is hosted on Google Drive
because of its large file size.

Download here:

https://drive.google.com/file/d/1BjQ5MAKAg8vFpGmouKNP9B-tMBGboBHT/view?usp=drive_link

After downloading, place the model in the root project folder.

## Run the Application

1. Install dependencies:
   pip install -r requirements.txt

2. Download flower_model.keras from Google Drive.

3. Place it in the project folder.

4. Run:
   python app.py
