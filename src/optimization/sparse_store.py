from pathlib import Path
import json
import numpy as np
import torch


def save_sparse_pruned(model_path: Path, output_dir: Path):
    state = torch.load(model_path, map_location="cpu")
    output_dir.mkdir(parents=True, exist_ok=True)
    npz_values = {}
    metadata = {}
    for name, tensor in state.items():
        array = tensor.detach().cpu().numpy()
        if np.issubdtype(array.dtype, np.floating) and array.size:
            dense_count = int(array.size)
            nonzero = array != 0
            indices = np.flatnonzero(nonzero.ravel()).astype(np.int64)
            values = array.ravel()[indices].astype(np.float32)
            npz_values[name + "_indices"] = indices
            npz_values[name + "_values"] = values
            metadata[name] = {
                "dtype": str(array.dtype),
                "shape": list(array.shape),
                "dense_count": dense_count,
                "sparse_count": int(len(values)),
                "format": "COO-flat",
            }
        else:
            npz_values[name] = array
            metadata[name] = {
                "dtype": str(array.dtype),
                "shape": list(array.shape),
                "dense_count": int(array.size),
                "sparse_count": int(array.size),
                "format": "dense",
            }
    npz_path = output_dir / "acoustic_cnn_pruned_sparse.npz"
    np.savez_compressed(npz_path, **npz_values)
    metadata_path = output_dir / "acoustic_cnn_pruned_sparse.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    total = npz_path.stat().st_size + metadata_path.stat().st_size
    summary = {
        "npz_bytes": npz_path.stat().st_size,
        "metadata_bytes": metadata_path.stat().st_size,
        "total_bytes": total,
        "total_mib": total / 1024 / 1024,
        "total_mb_decimal": total / 1_000_000,
    }
    (output_dir / "acoustic_cnn_pruned_sparse_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return npz_path, summary
