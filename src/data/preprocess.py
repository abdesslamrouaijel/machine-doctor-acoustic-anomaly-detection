from pathlib import Path
import json
import re
import numpy as np
import librosa
from tqdm import tqdm

SAMPLE_RATE = 16000
N_MELS = 64
N_FFT = 1024
HOP_LENGTH = 512
DURATION = 10.0
SEED = 42


def parse_mimii_name(path: Path):
    name = path.name
    parts = [part.lower() for part in path.parts]
    if "normal" in parts:
        label_name = "normal"
    elif "abnormal" in parts:
        label_name = "abnormal"
    else:
        raise ValueError(f"Could not determine MIMII label from path: {path}")
    machine_match = re.search(r"id_(\d{2})", str(path).lower())
    if not machine_match:
        raise ValueError(f"Could not determine MIMII machine ID from path: {path}")
    return label_name, machine_match.group(1)


def log_mel(wav_path: Path, sample_rate=SAMPLE_RATE):
    audio, sr = librosa.load(str(wav_path), sr=sample_rate, mono=True)
    target = int(sample_rate * DURATION)
    if len(audio) < target:
        audio = np.pad(audio, (0, target - len(audio)))
    elif len(audio) > target:
        audio = audio[:target]
    mel = librosa.feature.melspectrogram(
        y=audio, sr=sample_rate, n_fft=N_FFT, hop_length=HOP_LENGTH,
        n_mels=N_MELS, fmin=20, fmax=8000, power=2.0
    )
    log_mel = librosa.power_to_db(mel, ref=np.max)
    log_mel = (log_mel + 80.0) / 80.0
    log_mel = np.clip(log_mel, 0.0, 1.0)
    return log_mel.astype(np.float32)


def prepare(raw_dir: Path, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    wavs = sorted(raw_dir.rglob("*.wav"))
    if not wavs:
        raise FileNotFoundError(f"No WAV files found under {raw_dir}")

    records = []
    for wav in tqdm(wavs, desc="Preparing MIMII log-Mel features"):
        label_name, machine_id = parse_mimii_name(wav)
        label = 0 if label_name == "normal" else 1
        feature = log_mel(wav)
        relative = wav.relative_to(raw_dir)
        cache_name = str(relative).replace("\\", "__").replace("/", "__") + ".npy"
        np.save(output_dir / cache_name, feature)
        records.append({
            "wav": str(wav),
            "feature": str(output_dir / cache_name),
            "label": label,
            "machine_id": machine_id,
            "category": "fan",
        })

    info = {
        "count": len(records),
        "normal": sum(r["label"] == 0 for r in records),
        "anomalous": sum(r["label"] == 1 for r in records),
        "machine_ids": sorted(set(r["machine_id"] for r in records)),
        "sample_rate": SAMPLE_RATE,
        "duration_seconds": DURATION,
        "feature_shape": [N_MELS, int(DURATION * SAMPLE_RATE / HOP_LENGTH) + 1],
    }
    (output_dir / "records.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    (output_dir / "dataset_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))
    return records


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=Path("data/raw/fan"))
    parser.add_argument("--output", type=Path, default=Path("data/processed"))
    args = parser.parse_args()
    prepare(args.raw, args.output)
