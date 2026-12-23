from pathlib import Path
from zipfile import ZipFile
from collections import Counter


def extract_subset(archive: Path, output: Path, per_kind_per_id=40):
    output.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    extracted = 0
    with ZipFile(archive) as zf:
        for info in zf.infolist():
            if info.is_dir() or not info.filename.lower().endswith(".wav"):
                continue
            name = info.filename.replace("\\", "/")
            lower = name.lower()
            kind = "normal" if "/normal/" in lower else "abnormal" if "/abnormal/" in lower else None
            if kind is None:
                continue
            parts = [part for part in name.split("/") if part]
            machine_id = next((part for part in parts if part.startswith("id_")), None)
            if machine_id is None:
                continue
            key = (kind, machine_id)
            if counts[key] >= per_kind_per_id:
                continue
            counts[key] += 1
            relative = Path(*parts[-3:])
            target = output / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as source, target.open("wb") as dest:
                dest.write(source.read())
            extracted += 1
    print(f"Extracted {extracted} WAV files")
    print(dict(counts))


if __name__ == "__main__":
    extract_subset(
        Path("data/raw/0_dB_fan.zip"),
        Path("data/raw/fan"),
        per_kind_per_id=40,
    )
