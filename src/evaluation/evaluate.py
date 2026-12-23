from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import json
import time
import numpy as np
import torch
import onnxruntime as ort
import pandas as pd
import matplotlib.pyplot as plt

from src.training.model import AcousticCNN
from src.optimization.optimize import complete_artifact_size


def binary_metrics(ys, pred, probabilities=None):
    ys = np.asarray(ys).astype(int)
    pred = np.asarray(pred).astype(int)
    tn = int(((ys == 0) & (pred == 0)).sum())
    fp = int(((ys == 0) & (pred == 1)).sum())
    fn = int(((ys == 1) & (pred == 0)).sum())
    tp = int(((ys == 1) & (pred == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    auc = None
    if probabilities is not None and len(np.unique(ys)) > 1:
        positives = probabilities[ys == 1]
        negatives = probabilities[ys == 0]
        greater = sum(p > n for p in positives for n in negatives)
        equal = sum(p == n for p in positives for n in negatives)
        auc = (greater + 0.5 * equal) / (len(positives) * len(negatives))
    return {
        "accuracy": float((tp + tn) / len(ys)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": float(auc) if auc is not None else None,
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def torch_predict(checkpoint, rows):
    model = AcousticCNN()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu"), strict=False)
    model.eval()
    xs = np.stack([np.load(r["feature"]) for r in rows]).astype(np.float32)[:, None, :, :]
    ys = np.asarray([r["label"] for r in rows])
    start = time.perf_counter()
    with torch.no_grad():
        logits = model(torch.from_numpy(xs)).numpy()
    elapsed = (time.perf_counter() - start) * 1000 / len(rows)
    probabilities = 1 / (1 + np.exp(-logits))
    probs = 1 / (1 + np.exp(-logits))
    pred = (probs >= 0.5).astype(int)
    auc = binary_metrics(ys, pred, probabilities)["roc_auc"]
    return ys, pred, elapsed, elapsed, 0.0, 1, auc


def ort_predict(model_path, rows):
    session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    xs = np.stack([np.load(r["feature"]) for r in rows]).astype(np.float32)[:, None, :, :]
    ys = np.asarray([r["label"] for r in rows])
    warmup = 20
    repetitions = 100
    input_dtype = np.float16 if "fp16" in str(model_path).lower() else np.float32
    def run_one(index):
        sample = xs[index:index+1].astype(input_dtype)
        return session.run(["logit"], {"mel": sample})[0].reshape(-1)[0]
    logits = np.asarray([run_one(i) for i in range(len(rows))])
    for _ in range(warmup):
        run_one(0)
    timings = []
    start = time.perf_counter()
    for _ in range(repetitions):
        for i in range(len(rows)):
            one_start = time.perf_counter()
            run_one(i)
            timings.append((time.perf_counter() - one_start) * 1000)
    elapsed = float(np.mean(timings))
    elapsed_median = float(np.median(timings))
    elapsed_std = float(np.std(timings))
    probs = 1 / (1 + np.exp(-logits))
    pred = (probs >= 0.5).astype(int)
    probabilities = 1 / (1 + np.exp(-logits))
    auc = binary_metrics(ys, pred, probabilities)["roc_auc"]
    return ys, pred, elapsed, elapsed_median, elapsed_std, repetitions, auc


def metrics(name, ys, pred, latency, latency_median, latency_std, repetitions, auc, path):
    size_bytes = complete_artifact_size(Path(path)) if Path(path).suffix == ".onnx" else Path(path).stat().st_size
    bm = binary_metrics(ys, pred)
    return {
        "Configuration": name,
        "Size (bytes)": int(size_bytes),
        "Size (MiB)": size_bytes / 1024 / 1024,
        "Size (decimal MB)": size_bytes / 1_000_000,
        "Accuracy": bm["accuracy"],
        "Precision": bm["precision"],
        "Recall": bm["recall"],
        "F1": bm["f1"],
        "ROC-AUC": auc,
        "Latency mean (ms)": float(latency),
        "Latency median (ms)": float(latency_median),
        "Latency std (ms)": float(latency_std),
        "Latency repetitions": repetitions,
        "Batch size": 1,
        "Preprocessing included": False,
    }


def main():
    records = json.loads((Path("data/processed") / "records.json").read_text(encoding="utf-8"))
    split = json.loads((Path("data/processed") / "split_summary.json").read_text(encoding="utf-8"))
    test_machine_ids = split["test"]["machine_ids"]
    test_rows = [r for r in records if r["machine_id"] in test_machine_ids]

    configurations = [
        ("FP32", "models/exported/acoustic_cnn_fp32.onnx", ort_predict),
        ("FP16", "models/optimized/acoustic_cnn_fp16.onnx", ort_predict),
        ("INT8", "models/optimized/acoustic_cnn_int8.onnx", ort_predict),
        ("Pruned", "models/optimized/acoustic_cnn_pruned_30.onnx", ort_predict),
        ("Pruned + INT8", "models/optimized/acoustic_cnn_pruned30_int8.onnx", ort_predict),
    ]
    results = []
    matrices = {}
    for name, path, predictor in configurations:
        if not Path(path).exists():
            continue
        ys, pred, latency, median, std, repetitions, auc = predictor(path, test_rows)
        row = metrics(name, ys, pred, latency, median, std, repetitions, auc, path)
        if name == "Pruned":
            row["Sparsity"] = 0.29790065877036986
        results.append(row)
        matrices[name] = binary_metrics(ys, pred)["confusion_matrix"]

    encoded_meta = Path("models/encoded/huffman_validation.json")
    if encoded_meta.exists():
        meta = json.loads(encoded_meta.read_text(encoding="utf-8"))
        ys, pred, latency, median, std, repetitions, auc = torch_predict("models/encoded/huffman_decoded_fp32.pt", test_rows)
        encoded_row = metrics("Encoded INT8", ys, pred, latency, median, std, repetitions, auc, "models/encoded/huffman_int8.bin")
        encoded_row["Payload bytes"] = meta["decoded_storage_bytes"]
        encoded_row["Payload + metadata bytes"] = meta["payload_plus_metadata_bytes"]
        results.append(encoded_row)
        matrices["Encoded INT8"] = binary_metrics(ys, pred)["confusion_matrix"]

    output = Path("experiments/results")
    output.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(results)
    df.to_csv(output / "comparison.csv", index=False)
    (output / "comparison.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (output / "confusion_matrices.json").write_text(json.dumps(matrices, indent=2), encoding="utf-8")

    if df.empty:
        print("No model configurations were available for evaluation")
        return
    plot_dir = Path("experiments/plots")
    plot_dir.mkdir(parents=True, exist_ok=True)
    for column, title, filename in [
        ("Size (decimal MB)", "Model size", "model_size.png"),
        ("F1", "F1-score", "f1_score.png"),
        ("Latency mean (ms)", "CPU inference latency", "latency.png"),
    ]:
        plt.figure(figsize=(9, 5))
        plt.bar(df["Configuration"], df[column], color="#2196f3")
        plt.title(title)
        plt.xticks(rotation=20)
        plt.tight_layout()
        plt.savefig(plot_dir / filename)
        plt.close()
    plt.figure(figsize=(7, 6))
    plt.scatter(df["Size (decimal MB)"], df["Accuracy"], s=80)
    for _, row in df.iterrows():
        plt.annotate(row["Configuration"], (row["Size (decimal MB)"], row["Accuracy"]), xytext=(4, 4), textcoords="offset points")
    plt.xlabel("Model size (decimal MB)")
    plt.ylabel("Accuracy")
    plt.title("Accuracy versus model size")
    plt.tight_layout()
    plt.savefig(plot_dir / "accuracy_vs_size.png")
    plt.close()
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
