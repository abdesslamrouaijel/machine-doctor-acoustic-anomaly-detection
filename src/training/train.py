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
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
import onnx

from model import AcousticCNN
from src.data.dataset import machine_split, summarize_split


SEED = 42


class FeatureDataset(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        x = np.load(row["feature"]).astype(np.float32)
        return torch.from_numpy(x).unsqueeze(0), torch.tensor(row["label"], dtype=torch.float32)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def evaluate(model, loader, device):
    model.eval()
    labels, probabilities = [], []
    with torch.no_grad():
        for x, y in loader:
            logits = model(x.to(device))
            probabilities.extend(torch.sigmoid(logits).cpu().numpy().tolist())
            labels.extend(y.numpy().tolist())
    pred = [1 if p >= 0.5 else 0 for p in probabilities]
    labels = np.asarray(labels).astype(int)
    pred = np.asarray(pred).astype(int)
    probabilities = np.asarray(probabilities)
    return {
        "accuracy": float(accuracy_score(labels, pred)),
        "precision": float(precision_score(labels, pred, zero_division=0)),
        "recall": float(recall_score(labels, pred, zero_division=0)),
        "f1": float(f1_score(labels, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, probabilities)) if len(np.unique(labels)) > 1 else None,
        "confusion_matrix": confusion_matrix(labels, pred, labels=[0, 1]).tolist(),
    }


def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processed = Path("data/processed")
    records = json.loads((processed / "records.json").read_text(encoding="utf-8"))
    split = machine_split(records, SEED)
    (processed / "split_summary.json").write_text(
        json.dumps(summarize_split(split), indent=2), encoding="utf-8"
    )

    train_loader = DataLoader(FeatureDataset(split["train"]), batch_size=32, shuffle=True)
    val_loader = DataLoader(FeatureDataset(split["val"]), batch_size=32)
    test_loader = DataLoader(FeatureDataset(split["test"]), batch_size=32)

    model = AcousticCNN().to(device)
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    baseline_dir = Path("models/baseline")
    baseline_dir.mkdir(parents=True, exist_ok=True)
    best_val_f1 = -1.0
    patience = 5
    stale = 0
    history = []

    for epoch in range(1, 31):
        model.train()
        train_loss = 0.0
        for x, y in train_loader:
            optimizer.zero_grad()
            loss = loss_fn(model(x.to(device)), y.to(device))
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(y)
        train_loss /= len(train_loader.dataset)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                val_loss += loss_fn(model(x.to(device)), y.to(device)).item() * len(y)
        val_loss /= len(val_loader.dataset)
        val_metrics = evaluate(model, val_loader, device)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "val": val_metrics})

        if val_metrics["f1"] > best_val_f1:
            best_val_f1 = val_metrics["f1"]
            stale = 0
            torch.save(model.state_dict(), baseline_dir / "acoustic_cnn_fp32.pt")
        else:
            stale += 1
            if stale >= patience:
                print(f"Early stopping at epoch {epoch}")
                break
        print(f"Epoch {epoch:02d}: train={train_loss:.4f} val={val_loss:.4f} f1={val_metrics['f1']:.4f}")

    model.load_state_dict(torch.load(baseline_dir / "acoustic_cnn_fp32.pt", map_location=device))
    test_metrics = evaluate(model, test_loader, device)
    (baseline_dir / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (baseline_dir / "test_metrics.json").write_text(json.dumps(test_metrics, indent=2), encoding="utf-8")

    model.cpu().eval()
    dummy = torch.zeros(1, 1, 64, 313)
    torch.onnx.export(
        model, dummy, "models/exported/acoustic_cnn_fp32.onnx",
        input_names=["mel"], output_names=["logit"], opset_version=13,
        dynamic_axes={"mel": {0: "batch"}, "logit": {0: "batch"}},
    )
    onnx.checker.check_model("models/exported/acoustic_cnn_fp32.onnx")
    print(json.dumps(test_metrics, indent=2))


if __name__ == "__main__":
    main()
