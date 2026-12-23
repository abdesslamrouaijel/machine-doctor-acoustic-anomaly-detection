from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PYTHON = ROOT / ".venv/Scripts/python.exe"

commands = [
    ["src/training/corrected_baseline.py"],
    ["src/optimization/corrected_variants.py"],
    ["src/encoding/corrected_huffman.py"],
    ["src/evaluation/final_comparison.py"],
]

for command in commands:
    result = subprocess.run([str(PYTHON), str(ROOT / command[0])], cwd=ROOT)
    if result.returncode != 0:
        raise SystemExit(f"Failed: {command[0]} (exit {result.returncode})")
