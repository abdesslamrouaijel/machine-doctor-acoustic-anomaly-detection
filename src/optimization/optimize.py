from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import json
import torch
import torch.nn.utils.prune as prune
from torch.utils.data import DataLoader
import onnx
from onnxruntime.quantization import quantize_dynamic, quantize_static, CalibrationDataReader, QuantType
import numpy as np
from pathlib import Path

from src.training.model import AcousticCNN
from src.data.dataset import machine_split


class FeatureDataset(torch.utils.data.Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        feature = np.load(row["feature"]).astype(np.float32)
        return torch.from_numpy(feature).unsqueeze(0), torch.tensor(row["label"], dtype=torch.float32)


class FeatureCalibrationReader(CalibrationDataReader):
    def __init__(self, records, limit=64):
        self.samples = records[:limit]
        self.index = 0

    def get_next(self):
        if self.index >= len(self.samples):
            return None
        feature = np.load(self.samples[self.index]["feature"]).astype(np.float32)[None, None, :, :]
        self.index += 1
        return {"mel": feature}


def fp16_export():
    import onnx
    from onnxconverter_common import float16
    source = onnx.load("models/exported/acoustic_cnn_fp32.onnx")
    converted = float16.convert_float_to_float16(source)
    target = Path("models/optimized/acoustic_cnn_fp16.onnx")
    target.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(converted, target)
    return target


def complete_artifact_size(path: Path):
    path = Path(path)
    paths = [path]
    if path.suffix.lower() == ".onnx":
        model = onnx.load(str(path), load_external_data=False)
        for tensor in model.graph.initializer:
            for attr in tensor.external_data:
                if attr.key == "location":
                    external = path.parent / attr.value
                    if external.exists():
                        paths.append(external)
    return sum(p.stat().st_size for p in set(paths))


def prune_model(amount=0.30):
    model = AcousticCNN()
    model.load_state_dict(torch.load("models/baseline/acoustic_cnn_fp32.pt", map_location="cpu"))
    parameters = []
    for module in model.modules():
        if isinstance(module, torch.nn.Conv2d) or isinstance(module, torch.nn.Linear):
            parameters.append((module, "weight"))
    prune.global_unstructured(
        parameters,
        pruning_method=prune.L1Unstructured,
        amount=amount,
    )
    # Mask pruned values during short fine-tuning; the mask is removed after serialization.
    masks = [(module, module.weight_mask) for module, _ in parameters]
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    processed = Path("data/processed")
    records = json.loads((processed / "records.json").read_text(encoding="utf-8"))
    train_rows = [r for r in records if r["machine_id"] in ("00", "02")]
    loader = DataLoader(FeatureDataset(train_rows), batch_size=32, shuffle=True)
    for _ in range(3):
        for x, y in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            for module, mask in masks:
                weight_orig = getattr(module, "weight_orig", None)
                if weight_orig is not None and weight_orig.grad is not None:
                    weight_orig.grad.mul_(mask)
            optimizer.step()
    for module, name in parameters:
        prune.remove(module, name)
    model.eval()
    target = Path("models/optimized/acoustic_cnn_pruned_30.pt")
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), target)
    sparsity = sum(torch.count_nonzero(p == 0).item() for p in model.parameters()) / sum(p.numel() for p in model.parameters())
    model.eval()
    torch.onnx.export(
        model,
        torch.zeros(1, 1, 64, 313),
        "models/optimized/acoustic_cnn_pruned_30.onnx",
        export_params=True,
        opset_version=18,
        do_constant_folding=True,
        input_names=["mel"],
        output_names=["logit"],
        dynamic_axes={"mel": {0: "batch"}, "logit": {0: "batch"}},
    )
    return target, sparsity


def int8_export(records):
    source = "models/exported/acoustic_cnn_fp32.onnx"
    target = "models/optimized/acoustic_cnn_int8.onnx"
    quantize_static(
        source,
        target,
        FeatureCalibrationReader(records),
        quant_format="QDQ",
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
    )
    return target


def combined(records):
    # Export the pruned checkpoint to ONNX, then calibrate and quantize it.
    model = AcousticCNN()
    model.load_state_dict(torch.load("models/optimized/acoustic_cnn_pruned_30.pt", map_location="cpu"))
    model.eval()
    source = "models/optimized/acoustic_cnn_pruned_30.onnx"
    target = "models/optimized/acoustic_cnn_pruned30_int8.onnx"
    quantize_static(
        source,
        target,
        FeatureCalibrationReader(records),
        quant_format="QDQ",
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
    )
    return target


def main():
    processed = Path("data/processed")
    records = json.loads((processed / "records.json").read_text(encoding="utf-8"))
    calibration_records = [r for r in records if r["machine_id"] in ("00", "02")]
    fp16 = fp16_export()
    pruned, sparsity = prune_model()
    int8_target = int8_export(calibration_records)
    combined_target = combined(calibration_records)
    from src.optimization.sparse_store import save_sparse_pruned
    sparse_path, sparse_summary = save_sparse_pruned(pruned, Path("models/optimized/sparse"))
    summary = {
        "fp16": {"path": str(fp16)},
        "pruned": {"path": str(pruned), "sparsity": sparsity},
        "int8": {"path": int8_target},
        "pruned_int8": {"path": combined_target},
        "sparse_pruned": sparse_summary,
    }
    Path("experiments/results").mkdir(parents=True, exist_ok=True)
    (Path("experiments/results") / "optimization_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
