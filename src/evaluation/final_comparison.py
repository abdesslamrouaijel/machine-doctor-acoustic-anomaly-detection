from pathlib import Path
import sys
import json
import time
import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def complete_size(path):
    path = Path(path)
    paths = {path}
    if path.suffix == ".onnx":
        model = onnx.load(str(path), load_external_data=False)
        for tensor in model.graph.initializer:
            for attr in tensor.external_data:
                if attr.key == "location":
                    external = path.parent / attr.value
                    if external.exists():
                        paths.add(external)
    return sum(p.stat().st_size for p in paths)


def auc(labels, probabilities):
    positives = probabilities[labels == 1]
    negatives = probabilities[labels == 0]
    if not len(positives) or not len(negatives):
        return None
    wins = sum(p > n for p in positives for n in negatives)
    ties = sum(p == n for p in positives for n in negatives)
    return (wins + 0.5 * ties) / (len(positives) * len(negatives))


def metrics(labels, logits, threshold):
    probabilities = 1 / (1 + np.exp(-np.asarray(logits)))
    pred = (probabilities >= threshold).astype(int)
    tn = int(((labels == 0) & (pred == 0)).sum())
    fp = int(((labels == 0) & (pred == 1)).sum())
    fn = int(((labels == 1) & (pred == 0)).sum())
    tp = int(((labels == 1) & (pred == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "accuracy": (tn + tp) / len(labels),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": auc(labels, probabilities),
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def benchmark(path, xs, threshold, warmup=20, repetitions=100):
    path = str(path)
    dtype = np.float16 if "fp16" in path.lower() else np.float32
    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])

    logits = []
    for i in range(len(xs)):
        result = session.run(["logit"], {"mel": xs[i:i+1].astype(dtype)})[0].reshape(-1)[0]
        logits.append(float(result))
    for _ in range(warmup):
        session.run(["logit"], {"mel": xs[0:1].astype(dtype)})
    timings = []
    for _ in range(repetitions):
        start = time.perf_counter()
        session.run(["logit"], {"mel": xs[0:1].astype(dtype)})
        timings.append((time.perf_counter() - start) * 1000)
    timings = np.asarray(timings)
    return np.asarray(logits), timings


def main():
    records = json.loads((ROOT / "data/processed/records.json").read_text(encoding="utf-8"))
    split = json.loads((ROOT / "data/processed/split_summary.json").read_text(encoding="utf-8"))
    test_rows = [r for r in records if r["machine_id"] in split["test"]["machine_ids"]]
    xs = np.stack([np.load(r["feature"]) for r in test_rows]).astype(np.float32)[:, None, :, :]
    labels = np.asarray([r["label"] for r in test_rows]).astype(int)

    configs = [
        ("Original FP32", ROOT / "models/exported/acoustic_cnn_fp32.onnx", 0.5, "FP32"),
        ("Corrected FP32", ROOT / "models/corrected/acoustic_cnn_fp32_corrected.onnx", 0.4102123975753784, "FP32"),
        ("Corrected FP16", ROOT / "models/corrected/acoustic_cnn_fp16_corrected.onnx", 0.4102123975753784, "FP16"),
        ("Corrected INT8", ROOT / "models/corrected/acoustic_cnn_int8_corrected.onnx", 0.4102123975753784, "INT8"),
        ("Corrected Pruned FP32", ROOT / "models/corrected/acoustic_cnn_pruned30_corrected.onnx", 0.4102123975753784, "FP32"),
        ("Corrected Pruned + INT8", ROOT / "models/corrected/acoustic_cnn_pruned30_int8_corrected.onnx", 0.4102123975753784, "INT8"),
    ]
    results = []
    matrices = {}
    corrected_fp32_size = None
    for name, path, threshold, precision in configs:
        if not path.exists():
            continue
        logits, timings = benchmark(path, xs, threshold)
        result = metrics(labels, logits, threshold)
        size = complete_size(path)
        if name == "Corrected FP32":
            corrected_fp32_size = size
        reduction = 0.0
        if name != "Corrected FP32" and corrected_fp32_size:
            pass
        row = {
            "Configuration": name,
            "Precision": precision,
            "Size bytes": size,
            "Size MiB": size / 1024 / 1024,
            "Size decimal MB": size / 1_000_000,
            **result,
            "Latency mean ms": float(timings.mean()),
            "Latency median ms": float(np.median(timings)),
            "Latency std ms": float(timings.std()),
            "Latency repetitions": len(timings),
            "Warmup repetitions": 20,
            "Batch size": 1,
            "Preprocessing included": False,
            "Threshold": threshold,
        }
        if "Pruned" in name:
            row["Sparsity"] = 0.29864887593205136
        results.append(row)
        matrices[name] = result["confusion_matrix"]

    if corrected_fp32_size:
        for row in results:
            row["Size reduction percent"] = (
                (corrected_fp32_size - row["Size bytes"]) / corrected_fp32_size * 100
            )

    sparse_summary = ROOT / "models/corrected/sparse/acoustic_cnn_pruned_sparse_summary.json"
    huffman_summary = ROOT / "models/corrected/encoded/huffman_corrected_validation.json"
    storage = {}
    if sparse_summary.exists():
        storage["sparse_pruned"] = json.loads(sparse_summary.read_text(encoding="utf-8"))
    if huffman_summary.exists():
        storage["huffman"] = json.loads(huffman_summary.read_text(encoding="utf-8"))

    output = ROOT / "experiments/corrected_results"
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(output / "final_comparison.csv", index=False)
    (output / "final_comparison.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (output / "confusion_matrices.json").write_text(json.dumps(matrices, indent=2), encoding="utf-8")
    (output / "storage_artifacts.json").write_text(json.dumps(storage, indent=2), encoding="utf-8")

    plot = ROOT / "experiments/corrected_plots"
    plot.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(results)
    for column, title, filename in [
        ("Size decimal MB", "Complete model artifact size", "model_size.png"),
        ("f1", "F1-score", "f1_score.png"),
        ("Latency mean ms", "CPU inference latency", "latency.png"),
    ]:
        plt.figure(figsize=(9, 5))
        plt.bar(df["Configuration"], df[column], color="#2196f3")
        plt.title(title)
        plt.xticks(rotation=25)
        plt.tight_layout()
        plt.savefig(plot / filename)
        plt.close()
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
