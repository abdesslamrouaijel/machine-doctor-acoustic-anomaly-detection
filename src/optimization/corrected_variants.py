from pathlib import Path
import sys
ROOT_BEFORE = Path(__file__).resolve().parents[2]
if str(ROOT_BEFORE) not in sys.path:
    sys.path.insert(0, str(ROOT_BEFORE))
import json
import random
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
import onnx
from onnxconverter_common import float16
from onnxruntime.quantization import quantize_static, CalibrationDataReader, QuantType
import torch.nn.utils.prune as prune

from src.training.model import AcousticCNN

ROOT = Path(__file__).resolve().parents[2]
CORRECTED = ROOT / "models/corrected/acoustic_cnn_fp32_corrected.onnx"
CHECKPOINT = ROOT / "models/corrected/acoustic_cnn_fp32_corrected.pt"
OUTPUT = ROOT / "models/corrected"


class Records(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        feature = np.load(row["feature"]).astype(np.float32)
        return torch.from_numpy(feature).unsqueeze(0), torch.tensor(row["label"], dtype=torch.float32)


class CalibrationReader(CalibrationDataReader):
    def __init__(self, records, limit=64):
        self.records = records[:limit]
        self.index = 0

    def get_next(self):
        if self.index >= len(self.records):
            return None
        feature = np.load(self.records[self.index]["feature"]).astype(np.float32)[None, None, :, :]
        self.index += 1
        return {"mel": feature}


def calibration_records():
    records = json.loads((ROOT / "data/processed/records.json").read_text(encoding="utf-8"))
    return [r for r in records if r["machine_id"] in ("00", "02")]


def fp16():
    model = onnx.load(str(CORRECTED))
    converted = float16.convert_float_to_float16(model)
    target = OUTPUT / "acoustic_cnn_fp16_corrected.onnx"
    onnx.save(converted, str(target))
    return target


def int8(records):
    target = OUTPUT / "acoustic_cnn_int8_corrected.onnx"
    quantize_static(
        str(CORRECTED),
        str(target),
        CalibrationReader(records),
        quant_format="QDQ",
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
    )
    return target


def pruned(records):
    model = AcousticCNN()
    model.load_state_dict(torch.load(CHECKPOINT, map_location="cpu"))
    parameters = [(m, "weight") for m in model.modules()
                  if isinstance(m, (torch.nn.Conv2d, torch.nn.Linear))]
    prune.global_unstructured(parameters, pruning_method=prune.L1Unstructured, amount=0.30)
    masks = [(m, m.weight_mask) for m, _ in parameters]
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    loader = DataLoader(Records(records), batch_size=32, shuffle=True)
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
    pt_target = OUTPUT / "acoustic_cnn_pruned30_corrected.pt"
    torch.save(model.state_dict(), pt_target)
    onnx_target = OUTPUT / "acoustic_cnn_pruned30_corrected.onnx"
    torch.onnx.export(
        model,
        torch.zeros(1, 1, 64, 313),
        str(onnx_target),
        export_params=True,
        opset_version=18,
        do_constant_folding=True,
        input_names=["mel"],
        output_names=["logit"],
        dynamic_axes={"mel": {0: "batch"}, "logit": {0: "batch"}},
    )
    float_values = sum(p.numel() for p in model.parameters())
    zero_values = sum(torch.count_nonzero(p == 0).item() for p in model.parameters())
    sparsity = zero_values / float_values
    return pt_target, onnx_target, sparsity


def pruned_int8(pruned_onnx, records):
    target = OUTPUT / "acoustic_cnn_pruned30_int8_corrected.onnx"
    quantize_static(
        str(pruned_onnx),
        str(target),
        CalibrationReader(records),
        quant_format="QDQ",
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
    )
    return target


def main():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    records = calibration_records()
    fp16_path = fp16()
    int8_path = int8(records)
    pt_path, pruned_path, sparsity = pruned(records)
    combined_path = pruned_int8(pruned_path, records)
    summary = {
        "fp16": str(fp16_path),
        "int8": str(int8_path),
        "pruned": str(pruned_path),
        "pruned_pt": str(pt_path),
        "pruned_int8": str(combined_path),
        "pruned_sparsity": sparsity,
        "calibration_machine_ids": ["00", "02"],
    }
    (OUTPUT / "corrected_optimization_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
