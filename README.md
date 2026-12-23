# Machine Doctor

Machine Doctor is a local Edge AI application for binary acoustic anomaly
detection on industrial fan recordings. It provides a FastAPI web interface,
an ONNX Runtime inference pipeline, and scripts for preprocessing, training,
evaluation, and model optimization.

The application classifies audio as normal or anomalous relative to its
training data. It does not diagnose a specific mechanical fault.

## Features

- Upload audio or record it in the browser for anomaly classification.
- Run inference with an included, compact INT8 ONNX model.
- Train and evaluate an acoustic CNN and compare optimized model variants.
- Keep large dataset and intermediate feature files out of Git.

## Requirements

- Python 3.12 recommended.
- A modern browser with microphone support is optional; file upload also works.

## Install

From the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run the application

```powershell
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000 in your browser. The app loads
`models/corrected/acoustic_cnn_pruned30_int8_corrected.onnx`.

## Dataset and experiments

The experiments use the MIMII public dataset, 0 dB fan subset
([Zenodo record 3384388](https://zenodo.org/records/3384388)), licensed
CC BY-SA 4.0. The archive and extracted audio are intentionally not included
in this repository because of their size. Download the dataset separately and
follow the scripts under `src/data/` to prepare it.

The local dataset archive and generated data/results are excluded by
`.gitignore`. The repository includes the trained ONNX model needed to run the
web application; reproducing training and evaluation requires the dataset.

## Repository layout

- `app/` — FastAPI application and web UI.
- `src/` — data, training, inference, evaluation, and optimization code.
- `models/` — model artifacts; only the compact web-app ONNX model is tracked.
- `deployment/` — Jetson Nano deployment notes.

## Limitations

- The model detects acoustic anomalies only; it does not identify a fault.
- Results are based on a limited machine-ID split and need broader validation.
- Physical Jetson Nano testing has not been performed.

## License

No license for this project's source code is included. Add a license before
publishing if you want to grant permission to reuse or redistribute it. The
MIMII dataset has its own CC BY-SA 4.0 terms.
