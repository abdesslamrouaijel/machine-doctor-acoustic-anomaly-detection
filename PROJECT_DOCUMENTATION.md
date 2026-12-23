# Machine Doctor — Project Documentation

## 1. Project overview

Machine Doctor is a local acoustic anomaly-monitoring application for industrial fan sounds. It is implemented as a FastAPI web application with a PyTorch training pipeline and ONNX Runtime inference.

## 2. Problem statement and motivation

The project detects whether an industrial fan recording is normal or abnormal. It does not identify a specific fault such as bearing damage or leakage. The application is suitable for industrial monitoring prototypes and academic evaluation.

## 3. Dataset

The primary dataset is MIMII public 1.0 from Zenodo record 3384388 (DOI 10.5281/zenodo.3384388), licensed under CC BY-SA 4.0.

- Archive: `0_dB_fan.zip`
- Verified MD5: `6354D1CC2165C52168F9EF1BCD9C7C52`
- Machine category: fan
- Machine IDs: 00, 02, 04, 06
- Selected recordings: 320
- Normal recordings: 160
- Abnormal recordings: 160
- Split: machine-ID split
  - Training: IDs 00 and 02, 160 recordings
  - Validation: ID 04, 80 recordings
  - Test: ID 06, 80 recordings

The same machine ID cannot occur across training, validation, and test sets, preventing source-machine leakage.

## 4. Preprocessing

Every WAV is converted to mono, resampled to 16 kHz, padded or truncated to 10 seconds, and converted to a 64-bin log-Mel spectrogram. The spectrogram is normalized to 0–1 using a fixed 80 dB floor:

```text
log_mel = clip((power_to_db(mel, ref=max) + 80) / 80, 0, 1)
```

The resulting feature shape is 64×313.

## 5. Baseline model

The PyTorch model uses:

- Conv2d 1→16, BatchNorm, ReLU, 2×2 max pooling
- Conv2d 16→32, BatchNorm, ReLU, 2×2 max pooling
- Conv2d 32→64, BatchNorm, ReLU, adaptive average pooling to 4×4
- Flatten, Linear 1024→64, ReLU, dropout 0.25, Linear 64→1

Training used seed 42, Adam learning rate 0.001, batch size 32, BCEWithLogitsLoss, and validation-F1 early stopping for 30 epochs.

The original fixed-threshold FP32 experiment produced 50.0% accuracy, 0.0 precision, 0.0 recall, 0.0 F1 and ROC-AUC 0.405. The separate corrected experiment selected a threshold of 0.4102123975753784 using validation machine ID 04 and preserved the test split. The corrected FP32 test result was 68.75% accuracy, 1.0 precision, 0.375 recall, 0.545455 F1 and ROC-AUC 0.715625.

## 6. Optimization

### FP32

The original checkpoint is preserved in `models/baseline/acoustic_cnn_fp32.pt`. ONNX export is in `models/exported/acoustic_cnn_fp32.onnx`.

### FP16

ONNX weights were converted to FP16 with `onnxconverter_common.float16.convert_float_to_float16`. The runtime must provide FP16-compatible operators. ONNX Runtime CPU support was measured by evaluating the model.

### INT8

Static QDQ quantization was implemented with ONNX Runtime using 64 representative feature arrays and QInt8 activation/weight types.

### Pruning

Global unstructured L1 magnitude pruning was applied to Conv2d and Linear weights at 30%. The targeted tensors contain 88,784 weights and 26,635 zeros, giving 29.99955% sparsity for targeted weights (approximately 30.0%).

Unstructured pruning does not automatically accelerate a dense model. This project reports sparsity separately from file size and latency.

### Pruned + INT8

The 30%-pruned model was exported to ONNX and statically QDQ-quantized to INT8.

### Huffman encoding

All quantized parameter values were converted to signed INT8, frequencies were counted, a Huffman tree was built, a variable-length binary stream was produced, and metadata/codes were stored. The decoder reconstructs the values and loaded them into the PyTorch architecture.

Measured results:

- Huffman payload: 81,284 bytes
- Metadata: 12,544 bytes
- Payload plus metadata: 93,828 bytes
- Quantized source value count: 89,412
- Payload compression ratio: 0.909095
- Payload plus metadata ratio: 1.049389
- Reconstruction correctness: true

Huffman primarily reduces parameter storage; decoding is required before inference.

## 7. Experimental comparison

| Configuration | Size (MB) | Accuracy | Precision | Recall | F1 | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Original FP32 | 402,910 bytes | 0.500 | 0.000 | 0.000 | 0.000 | 0.405 |
| Corrected FP32 | 402,990 bytes | 0.6875 | 1.000 | 0.375 | 0.545455 | 0.715625 |
| FP16 | 224,434 bytes | 0.6875 | 1.000 | 0.375 | 0.545455 | 0.716250 |
| INT8 | 137,921 bytes | 0.7125 | 0.904762 | 0.475 | 0.622951 | 0.728438 |
| Pruned FP32 | 403,021 bytes | 0.6875 | 0.692308 | 0.675 | 0.683544 | 0.720625 |
| Pruned + INT8 | 137,921 bytes | 0.675 | 0.659091 | 0.725 | 0.690476 | 0.768750 |

The table, JSON and graphs are in `experiments/results/` and `experiments/plots/`.

## 8. Final model selection

The corrected pruned + INT8 configuration achieved the highest F1, 0.690476, and the smallest corrected artifact size among executable configurations, 137,921 bytes. This result was not caused solely by pruning and remains limited to the machine-ID 06 test split. It is the final web interface model, but broader validation is required.

## 9. Important commands

```powershell
python src\data\extract_subset.py
python src\data\preprocess.py --raw data\raw\fan --output data\processed
python src\training\train.py
python src\optimization\optimize.py
python src\encoding\huffman.py
python src\evaluation\evaluate.py
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

## 10. Web application

FastAPI serves the dashboard and `/api/analyze`. Browser uploads or MediaRecorder audio are sent to the backend, converted to 64×313 log-Mel features, and inferred with ONNX Runtime CPU or CUDA providers if available.

The UI explicitly reports normal/abnormal only and states that no specific mechanical fault is diagnosed.

## 11. Jetson Nano

Physical Jetson Nano testing was not performed. Deployment instructions are in `deployment/jetson_nano/README.md`. The application detects ONNX Runtime execution providers and falls back to CPU.

## 12. Limitations

- Small representative subset: 320 recordings.
- Machine-ID generalization was poor.
- The test set had no anomalies predicted.
- Microphone and real industrial conditions need separate field testing.
- The Huffman stream requires decoding before inference.
- Pruning was unstructured and not hardware-accelerated.
- Jetson TensorRT testing remains future work.

## 13. References

- Purohit et al., MIMII Dataset, arXiv:1909.09347
- Purohit et al., DCASE 2019: https://dcase.community/workshop2019/
- Zenodo record: https://zenodo.org/record/3384388
- License: https://creativecommons.org/licenses/by-sa/4.0/
- ONNX Runtime: https://onnxruntime.ai/
