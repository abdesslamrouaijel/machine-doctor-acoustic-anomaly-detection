from pathlib import Path
import io
import time
import numpy as np
import librosa
import soundfile as sf
import onnxruntime as ort

SAMPLE_RATE = 16000
N_MELS = 64


class Predictor:
    def __init__(self, model_path=None):
        candidates = [
            Path("models/corrected/acoustic_cnn_pruned30_int8_corrected.onnx"),
            Path("models/corrected/acoustic_cnn_fp32_corrected.onnx"),
            Path("models/exported/acoustic_cnn_fp32.onnx"),
            Path("models/optimized/acoustic_cnn_int8.onnx"),
        ]
        self.model_path = Path(model_path) if model_path else next((p for p in candidates if p.exists()), None)
        if self.model_path is None:
            raise RuntimeError("No ONNX model found")
        available = ort.get_available_providers()
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in available else ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(self.model_path), providers=providers)
        self.provider = self.session.get_providers()[0]
        self.threshold = 0.4102123975753784 if "corrected" in self.model_path.name else 0.5

    def preprocess_bytes(self, wav_bytes):
        audio, sr = sf.read(io.BytesIO(wav_bytes), always_2d=False)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr != SAMPLE_RATE:
            audio = librosa.resample(audio.astype(np.float32), orig_sr=sr, target_sr=SAMPLE_RATE)
        target = SAMPLE_RATE * 10
        if len(audio) < target:
            audio = np.pad(audio, (0, target - len(audio)))
        else:
            audio = audio[:target]
        mel = librosa.feature.melspectrogram(
            y=audio, sr=SAMPLE_RATE, n_fft=1024, hop_length=512,
            n_mels=N_MELS, fmin=20, fmax=8000, power=2.0,
        )
        log_mel = librosa.power_to_db(mel, ref=np.max)
        log_mel = np.clip((log_mel + 80.0) / 80.0, 0.0, 1.0).astype(np.float32)
        return log_mel

    def predict_bytes(self, wav_bytes):
        mel = self.preprocess_bytes(wav_bytes)
        start = time.perf_counter()
        logit = self.session.run(["logit"], {"mel": mel[None, None, :, :]})[0].reshape(-1)[0]
        elapsed = (time.perf_counter() - start) * 1000
        probability = float(1 / (1 + np.exp(-float(logit))))
        predicted = "ABNORMAL" if probability >= self.threshold else "NORMAL"
        return {
            "prediction": predicted,
            "anomaly_score": probability,
            "confidence": probability if predicted == "ABNORMAL" else 1 - probability,
            "category": "Fan",
            "processing_time_ms": elapsed,
            "model": self.model_path.name,
            "precision": "INT8" if "int8" in self.model_path.name.lower() else "FP32",
            "backend": self.provider,
            "interpretation": "The recording was classified as abnormal relative to the fan dataset. This indicates a detected acoustic anomaly, not a specific mechanical fault." if predicted == "ABNORMAL" else "The recording was classified as normal relative to the fan dataset.",
        }
