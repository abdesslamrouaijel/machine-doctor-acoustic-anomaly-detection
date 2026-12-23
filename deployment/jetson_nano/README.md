# NVIDIA Jetson Nano Deployment

The application was developed and is intended to be deployed on NVIDIA Jetson Nano hardware. No Jetson hardware test is claimed until physical execution is performed.

## Hardware

- Jetson Nano 4 GB
- 5V/4A power supply
- MicroSD card, 64 GB or larger
- USB microphone or phone/WAV transfer
- Optional cooling fan

## Software

Use a JetPack release with Python 3.8 or 3.9 and Jetson-supported PyTorch/ONNX Runtime packages. Do not install the Windows packages in this project directly.

```bash
sudo apt update
sudo apt install python3-pip python3-venv libsndfile1
python3 -m venv machine-doctor
source machine-doctor/bin/activate
pip install fastapi uvicorn python-multipart numpy scipy librosa soundfile onnxruntime
```

Install Jetson-compatible PyTorch only if converting or pruning is required. For inference-only deployment, ONNX Runtime is sufficient.

## Transfer

Copy `app/`, `src/inference/`, `requirements.txt`, and the final ONNX model to the Jetson.

## Run

```bash
cd MachineDoctor
source ~/machine-doctor/bin/activate
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Open `http://JETSON_IP:8000` on a device on the same network.

## Hardware validation

Record at least 20 normal and 20 abnormal examples, separate from the training/test set. Measure latency, peak RAM, CPU temperature, and prediction consistency. Install TensorRT only after confirming JetPack compatibility and benchmark ONNX Runtime CPU first.
