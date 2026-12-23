from pathlib import Path
import struct
import zlib
import requests

URL = "https://zenodo.org/records/3384388/files/0_dB_fan.zip?download=1"
EOCD = b"PK\x05\x06"
CENTRAL = b"PK\x01\x02"


def range_get(url, start=None, end=None):
    headers = {}
    if start is not None:
        headers["Range"] = f"bytes={start}-{end}"
    else:
        headers["Range"] = f"bytes=-65536"
    response = requests.get(url, headers=headers, timeout=120)
    response.raise_for_status()
    return response.content


def find_entries(url):
    tail = range_get(url)
    pos = tail.rfind(EOCD)
    if pos < 0:
        raise RuntimeError("Could not find ZIP end-of-central-directory record")
    fields = struct.unpack_from("<4H2LH", tail, pos + 4)
    _, _, entries_disk, entries, central_size, central_offset, _ = fields
    central = range_get(url, central_offset, central_offset + central_size - 1)
    entries_data = []
    cursor = 0
    for _ in range(entries):
        if central[cursor:cursor + 4] != CENTRAL:
            raise RuntimeError("Invalid ZIP central directory")
        fields = struct.unpack_from("<6H3L5H2L", central, cursor + 4)
        version_made, version_needed, flags, method, mod_time, mod_date, crc, csize, usize, fnlen, extralen, commentlen, disk, attrs, extattrs, local_offset = fields
        name = central[cursor + 46:cursor + 46 + fnlen].decode("utf-8", "replace")
        entries_data.append({"name": name, "method": method, "csize": csize, "usize": usize, "local_offset": local_offset})
        cursor += 46 + fnlen + extralen + commentlen
    return entries_data


def download_selected(output_dir: Path, max_normal=30, max_anomaly=30):
    output_dir.mkdir(parents=True, exist_ok=True)
    entries = find_entries(URL)
    selected = []
    counts = {}
    for entry in entries:
        name = entry["name"].replace("\\", "/")
        if not name.lower().endswith(".wav"):
            continue
        if "/normal/" not in name.lower() and "/anomaly/" not in name.lower():
            continue
        kind = "normal" if "/normal/" in name.lower() else "anomaly"
        machine_id = name.split("id_")[-1].split("/")[0] if "id_" in name.lower() else ""
        key = (kind, machine_id)
        limit = max_normal if kind == "normal" else max_anomaly
        if counts.get(key, 0) >= limit:
            continue
        counts[key] = counts.get(key, 0) + 1
        selected.append(entry)

    for entry in selected:
        name = entry["name"].replace("\\", "/")
        local_header = range_get(URL, entry["local_offset"], entry["local_offset"] + 29)
        fnlen, extralen = struct.unpack_from("<HH", local_header, 26)
        header_end = entry["local_offset"] + 30 + fnlen + extralen
        data_start = header_end
        data = range_get(URL, data_start, data_start + entry["csize"] - 1)
        if entry["method"] == 8:
            decompressor = zlib.decompressobj(-zlib.MAX_WBITS)
            wav = decompressor.decompress(data) + decompressor.flush()
        elif entry["method"] == 0:
            wav = data
        else:
            raise RuntimeError(f"Unsupported ZIP method {entry['method']}")
        if len(wav) != entry["usize"]:
            raise RuntimeError(f"Size mismatch for {name}")
        relative = name.split("/", 1)[1] if "/" in name else name
        target = output_dir / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(wav)
    print(f"Downloaded {len(selected)} MIMII WAV files")


if __name__ == "__main__":
    download_selected(Path("data/raw/fan"))
