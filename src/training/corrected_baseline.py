from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import json
import random
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

from src.training.model import AcousticCNN
from src.data.dataset import machine_split

SEED = 42


class FeatureDataset(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        feature = np.load(row["feature"]).astype(np.float32)
        return torch.from_numpy(feature).unsqueeze(0), torch.tensor(row["label"], dtype=torch.float32)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def probs(model, rows, device):
    loader = DataLoader(FeatureDataset(rows), batch_size=32)
    model.eval()
    probabilities = []
    labels = []
    with torch.no_grad():
        for x, y in loader:
            probabilities.extend(torch.sigmoid(model(x.to(device))).cpu().numpy().tolist())
            labels.extend(y.numpy().tolist())
    return np.asarray(probabilities), np.asarray(labels).astype(int)


def metrics(labels, probabilities, threshold):
    pred = (probabilities >= threshold).astype(int)
    tn = int(((labels == 0) & (pred == 0)).sum())
    fp = int(((labels == 0) & (pred == 1)).sum())
    fn = int(((labels == 1) & (pred == 0)).sum())
    tp = int(((labels == 1) & (pred == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    auc = None
    if len(np.unique(labels)) > 1:
        pos = probabilities[labels == 1]
        neg = probabilities[labels == 0]
        auc = sum(p > n for p in pos for n in neg) / (len(pos) * len(neg))
    return {"accuracy": (tn + tp) / len(labels), "precision": precision, "recall": recall,
            "f1": f1, "roc_auc": auc,
            "confusion_matrix": [[tn, fp], [fn, tp]]}, pred


def best_validation_threshold(model, rows, device):
    probabilities, labels = probs(model, rows, device)
    candidates = np.unique(np.concatenate(([0.0], probabilities, [1.0])))
    best = (float("-1"), 0.5, None)
    for threshold in candidates:
        result, _ = metrics(labels, probabilities, float(threshold))
        if result["f1"] > best[0]:
            best = (result["f1"], float(threshold), result)
    return best


def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processed = Path("data/processed")
    records = json.loads((processed / "records.json").read_text(encoding="utf-8"))
    split = machine_split(records, SEED)

    train_loader = DataLoader(FeatureDataset(split["train"]), batch_size=32, shuffle=True)
    model = AcousticCNN().to(device)
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    output = Path("models/corrected")
    output.mkdir(parents=True, exist_ok=True)

    best = (-1.0, 0.5, None)
    stale = 0
    history = []
    for epoch in range(1, 31):
        model.train()
        loss_sum = 0.0
        for x, y in train_loader:
            optimizer.zero_grad()
            loss = loss_fn(model(x.to(device)), y.to(device))
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(y)
        val_f1, threshold, val_metrics = best_validation_threshold(model, split["val"], device)
        history.append({"epoch": epoch, "train_loss": loss_sum / len(train_loader.dataset),
                        "threshold": threshold, "val": val_metrics})
        if val_f1 > best[0]:
            best = (val_f1, threshold, val_metrics)
            stale = 0
            torch.save(model.state_dict(), output / "acoustic_cnn_fp32_corrected.pt")
        else:
            stale += 1
            if stale >= 5:
                break

    model.load_state_dict(torch.load(output / "acoustic_cnn_fp32_corrected.pt", map_location=device))
    test_probabilities, test_labels = probs(model, split["test"], device)
    test_metrics, _ = metrics(test_labels, test_probabilities, best[1])
    model.cpu().eval()
    torch.onnx.export(
        model,
        torch.zeros(1, 1, 64, 313),
        str(output / "acoustic_cnn_fp32_corrected.onnx"),
        export_params=True,
        opset_version=18,
        do_constant_folding=True,
        input_names=["mel"],
        output_names=["logit"],
        dynamic_axes={"mel": {0: "batch"}, "logit": {0: "batch"}},
    )
    result = {
        "seed": SEED,
        "epochs_ran": len(history),
        "validation_selected_threshold": best[1],
        "validation_metrics": best[2],
        "test_metrics": test_metrics,
        "history": history,
    }
    (output / "corrected_training.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
