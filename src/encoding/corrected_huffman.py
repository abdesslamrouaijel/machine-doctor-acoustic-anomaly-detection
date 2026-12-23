from pathlib import Path
import sys
import heapq
import json
import time
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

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


def encode_decode():
    output = ROOT / "models/corrected/encoded"
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = ROOT / "models/corrected/acoustic_cnn_fp32_corrected.pt"
    baseline = torch.load(checkpoint, map_location="cpu")
    model = AcousticCNN()

    values = []
    names = []
    shapes = {}
    for name, tensor in baseline.items():
        if tensor.is_floating_point():
            scale = max(tensor.abs().max().item(), 1e-12)
            quantized = torch.round(tensor * 127.0 / scale).to(torch.int8)
        else:
            quantized = tensor.to(torch.int8)
        values.extend(quantized.flatten().tolist())
        names.append(name)
        shapes[name] = list(quantized.shape)

    started = time.perf_counter()
    frequency = {}
    for value in values:
        frequency[value] = frequency.get(value, 0) + 1
    heap = [Node(symbol=v, frequency=f) for v, f in frequency.items()]
    heapq.heapify(heap)
    while len(heap) > 1:
        left = heapq.heappop(heap)
        right = heapq.heappop(heap)
        heapq.heappush(heap, Node(frequency=left.frequency + right.frequency, left=left, right=right))
    codes = build_codes(heap[0])
    encoded = "".join(codes[v] for v in values)
    padded_length = (len(encoded) + 7) // 8 * 8
    padded = encoded + "0" * (padded_length - len(encoded))
    packed = bytes(int(padded[i:i+8], 2) for i in range(0, len(padded), 8))
    encoding_time = time.perf_counter() - started

    payload = output / "huffman_int8_corrected.bin"
    payload.write_bytes(packed)
    metadata = output / "huffman_int8_corrected_metadata.json"
    metadata.write_text(json.dumps({
        "names": names,
        "shapes": shapes,
        "codes": {str(k): v for k, v in codes.items()},
        "encoded_length": len(encoded),
        "frequency": {str(k): v for k, v in frequency.items()},
    }, indent=2), encoding="utf-8")

    metadata_json = json.loads(metadata.read_text(encoding="utf-8"))
    reverse = {code: int(value) for value, code in metadata_json["codes"].items()}
    bit_string = "".join(f"{byte:08b}" for byte in packed)[:metadata_json["encoded_length"]]
    started = time.perf_counter()
    decoded = []
    current = ""
    for bit in bit_string:
        current += bit
        if current in reverse:
            decoded.append(reverse[current])
            current = ""
    decoding_time = time.perf_counter() - started

    quantized_original = []
    state = model.state_dict()
    cursor = 0
    reconstructed = {}
    for name, tensor in baseline.items():
        shape = metadata_json["shapes"][name]
        numel = int(np.prod(shape))
        if tensor.is_floating_point():
            scale = max(tensor.abs().max().item(), 1e-12)
            q = torch.tensor(decoded[cursor:cursor + numel], dtype=torch.int8).reshape(shape)
            reconstructed[name] = q.to(torch.float32) * (scale / 127.0)
            quantized_original.extend(
                torch.round(tensor * 127.0 / scale).to(torch.int8).flatten().tolist()
            )
        else:
            reconstructed[name] = torch.tensor(decoded[cursor:cursor + numel], dtype=torch.float32).reshape(shape)
            quantized_original.extend(tensor.to(torch.int8).flatten().tolist())
        cursor += numel
    model.load_state_dict(reconstructed, strict=True)
    torch.save(model.state_dict(), output / "huffman_decoded_fp32_corrected.pt")

    correct = decoded == quantized_original
    summary = {
        "correct": correct,
        "decoded_values": len(decoded),
        "payload_bytes": payload.stat().st_size,
        "metadata_bytes": metadata.stat().st_size,
        "payload_plus_metadata_bytes": payload.stat().st_size + metadata.stat().st_size,
        "quantized_parameter_bytes": len(quantized_original),
        "payload_compression_ratio": payload.stat().st_size / max(len(quantized_original), 1),
        "payload_plus_metadata_compression_ratio":
            (payload.stat().st_size + metadata.stat().st_size) / max(len(quantized_original), 1),
        "encoding_time_seconds": encoding_time,
        "decoding_time_seconds": decoding_time,
    }
    (output / "huffman_corrected_validation.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    encode_decode()
