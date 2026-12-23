from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import heapq
import json
import time
import numpy as np
import torch

from src.training.model import AcousticCNN


class Node:
    def __init__(self, symbol=None, frequency=0, left=None, right=None):
        self.symbol = symbol
        self.frequency = frequency
        self.left = left
        self.right = right

    def __lt__(self, other):
        return self.frequency < other.frequency


def build_codes(root, prefix="", codes=None):
    codes = {} if codes is None else codes
    if root.symbol is not None:
        codes[root.symbol] = prefix or "0"
    else:
        build_codes(root.left, prefix + "0", codes)
        build_codes(root.right, prefix + "1", codes)
    return codes


def encode_int8():
    model = AcousticCNN()
    model.load_state_dict(torch.load("models/baseline/acoustic_cnn_fp32.pt", map_location="cpu"))
    values = []
    names = []
    shapes = {}
    for name, tensor in model.state_dict().items():
        if tensor.is_floating_point():
            quantized = torch.round(tensor * 127.0 / max(tensor.abs().max().item(), 1e-12)).to(torch.int8)
        else:
            quantized = tensor.to(torch.int8)
        values.extend(quantized.flatten().tolist())
        names.append(name)
        shapes[name] = list(quantized.shape)

    start = time.perf_counter()
    frequency = {}
    for value in values:
        frequency[value] = frequency.get(value, 0) + 1
    heap = [Node(symbol=v, frequency=f) for v, f in frequency.items()]
    heapq.heapify(heap)
    if len(heap) > 1:
        while len(heap) > 1:
            left = heapq.heappop(heap)
            right = heapq.heappop(heap)
            heapq.heappush(heap, Node(frequency=left.frequency + right.frequency, left=left, right=right))
    codes = build_codes(heap[0])
    encoded = "".join(codes[v] for v in values)
    padded = (len(encoded) + 7) // 8
    bit_string = encoded + ("0" * (padded * 8 - len(encoded)))
    packed = bytes(int(bit_string[i:i+8], 2) for i in range(0, len(bit_string), 8))
    encoding_time = time.perf_counter() - start

    output = Path("models/encoded")
    output.mkdir(parents=True, exist_ok=True)
    (output / "huffman_int8.bin").write_bytes(packed)
    (output / "huffman_int8_metadata.json").write_text(json.dumps({
        "names": names,
        "shapes": shapes,
        "codes": {str(k): v for k, v in codes.items()},
        "encoded_length": len(encoded),
        "frequency": {str(k): v for k, v in frequency.items()},
        "encoding_time_seconds": encoding_time,
        "quantization_scale_method": "per_tensor_tensor_max_127",
    }, indent=2), encoding="utf-8")

    original_size = sum(tensor.numel() for tensor in model.state_dict().values() if tensor.dtype == torch.float32)
    original_size *= 1
    return packed, names, shapes, codes, len(encoded), original_size


def decode_int8():
    output = Path("models/encoded")
    metadata = json.loads((output / "huffman_int8_metadata.json").read_text(encoding="utf-8"))
    packed = (output / "huffman_int8.bin").read_bytes()
    bit_string = "".join(f"{byte:08b}" for byte in packed)[:metadata["encoded_length"]]
    reverse = {code: int(value) for value, code in metadata["codes"].items()}
    start = time.perf_counter()
    decoded = []
    current = ""
    for bit in bit_string:
        current += bit
        if current in reverse:
            decoded.append(reverse[current])
            current = ""
    decoding_time = time.perf_counter() - start

    model = AcousticCNN()
    baseline = torch.load("models/baseline/acoustic_cnn_fp32.pt", map_location="cpu")
    state = model.state_dict()
    cursor = 0
    reconstruction = {}
    for name in metadata["names"]:
        shape = metadata["shapes"][name]
        numel = int(np.prod(shape))
        if name in baseline and baseline[name].is_floating_point():
            q = torch.tensor(decoded[cursor:cursor + numel], dtype=torch.int8).reshape(shape)
            reconstruction[name] = q.to(torch.float32) * (baseline[name].abs().max().item() / 127.0)
        else:
            reconstruction[name] = torch.tensor(decoded[cursor:cursor + numel], dtype=torch.float32).reshape(shape)
        cursor += numel
    model.load_state_dict(reconstruction, strict=True)

    quantized_original = []
    for name, tensor in baseline.items():
        if tensor.is_floating_point():
            quantized_original.extend(torch.round(tensor * 127.0 / max(tensor.abs().max().item(), 1e-12)).to(torch.int8).flatten().tolist())
        else:
            quantized_original.extend(tensor.to(torch.int8).flatten().tolist())
    correct = all(a == b for a, b in zip(quantized_original, decoded))
    summary = {
        "correct": correct,
        "decoded_values": len(decoded),
        "decoded_storage_bytes": len(packed),
        "quantized_parameter_bytes": len(quantized_original),
        "compression_ratio": len(packed) / max(len(quantized_original), 1),
        "payload_plus_metadata_bytes": (
            len(packed) + (output / "huffman_int8_metadata.json").stat().st_size
        ),
        "payload_plus_metadata_mib": (
            len(packed) + (output / "huffman_int8_metadata.json").stat().st_size
        ) / 1024 / 1024,
        "payload_plus_metadata_mb_decimal": (
            len(packed) + (output / "huffman_int8_metadata.json").stat().st_size
        ) / 1_000_000,
        "encoding_time_seconds": metadata["encoding_time_seconds"],
        "decoding_time_seconds": decoding_time,
    }
    (output / "huffman_validation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    torch.save(model.state_dict(), output / "huffman_decoded_fp32.pt")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    encode_int8()
    decode_int8()
