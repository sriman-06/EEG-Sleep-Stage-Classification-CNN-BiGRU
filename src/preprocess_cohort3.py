from pathlib import Path
import numpy as np
from scipy.signal import butter, sosfiltfilt
import json
import csv
import gc

ROOT = Path(r"D:\sleep")
DATA = ROOT / "dataset"
OUTDIR = ROOT / "preprocessed_v1"
OUTDIR.mkdir(parents=True, exist_ok=True)

CHANNELS = [
    "LOC-A2", "ROC-A1", "F3-A2", "C3-A2",
    "O1-A2", "F4-A1", "C4-A1", "O2-A1"
]
LABEL_MAP = {"0": 0, "1": 1, "2": 2, "3": 3, "5": 4}
FS = 200
EPOCH_SECONDS = 30
SAMPLES_PER_EPOCH = FS * EPOCH_SECONDS
LOW_HZ, HIGH_HZ = 0.3, 35.0

def read_field(data, start, width):
    return data[start:start + width].decode(
        "ascii", errors="replace"
    ).strip()

def parse_header(path):
    with path.open("rb") as f:
        fixed = f.read(256)

    header_bytes = int(read_field(fixed, 184, 8))
    num_records = int(read_field(fixed, 236, 8))
    record_duration = float(read_field(fixed, 244, 8))
    num_signals = int(read_field(fixed, 252, 4))

    with path.open("rb") as f:
        header = f.read(header_bytes)
    if len(header) != header_bytes:
        raise RuntimeError("Incomplete EDF header")

    offset = 256

    def fields(width):
        nonlocal offset
        vals = [
            read_field(header, offset + i * width, width)
            for i in range(num_signals)
        ]
        offset += width * num_signals
        return vals

    labels = fields(16)
    fields(80)
    units = fields(8)
    pmin = np.array([float(x) for x in fields(8)])
    pmax = np.array([float(x) for x in fields(8)])
    dmin = np.array([float(x) for x in fields(8)])
    dmax = np.array([float(x) for x in fields(8)])
    fields(80)
    samples = np.array([int(x) for x in fields(8)])
    fields(32)

    if offset != header_bytes:
        raise RuntimeError("EDF header layout mismatch")
    if not np.isclose(record_duration, 2.0):
        raise RuntimeError(f"Unexpected record duration: {record_duration}")

    expected_size = header_bytes + num_records * int(samples.sum()) * 2
    if path.stat().st_size != expected_size:
        raise RuntimeError("EDF file-size validation failed")

    return {
        "header_bytes": header_bytes,
        "num_records": num_records,
        "record_duration": record_duration,
        "num_signals": num_signals,
        "labels": labels,
        "units": units,
        "pmin": pmin, "pmax": pmax,
        "dmin": dmin, "dmax": dmax,
        "samples": samples,
    }

def load_continuous_eeg(path, h):
    selected = []
    for name in CHANNELS:
        if name not in h["labels"]:
            raise RuntimeError(f"Missing channel: {name}")
        i = h["labels"].index(name)
        fs = h["samples"][i] / h["record_duration"]
        if not np.isclose(fs, FS):
            raise RuntimeError(f"{name}: unexpected sampling rate {fs}")
        if h["units"][i].lower() != "uv":
            raise RuntimeError(f"{name}: unexpected unit {h['units'][i]!r}")
        if h["dmax"][i] == h["dmin"][i]:
            raise RuntimeError(f"{name}: invalid digital range")
        selected.append(i)

    samples_per_channel = h["num_records"] * FS * int(h["record_duration"])
    raw = np.empty((len(CHANNELS), samples_per_channel), dtype=np.float32)
    bytes_per_record = 2 * int(h["samples"].sum())

    with path.open("rb") as f:
        f.seek(h["header_bytes"])
        for record_index in range(h["num_records"]):
            record = f.read(bytes_per_record)
            if len(record) != bytes_per_record:
                raise RuntimeError("Truncated EDF data record")

            record_offset = 0
            for i, count in enumerate(h["samples"]):
                nbytes = 2 * int(count)
                if i in selected:
                    slot = selected.index(i)
                    digital = np.frombuffer(
                        record[record_offset:record_offset+nbytes],
                        dtype="<i2"
                    ).astype(np.float64)

                    physical = (
                        (digital - h["dmin"][i])
                        * (h["pmax"][i] - h["pmin"][i])
                        / (h["dmax"][i] - h["dmin"][i])
                        + h["pmin"][i]
                    )
                    start = record_index * int(count)
                    raw[slot, start:start+int(count)] = physical.astype(np.float32)
                record_offset += nbytes

    if not np.isfinite(raw).all():
        raise RuntimeError("Raw EEG contains non-finite values")
    return raw

sos = butter(
    4, [LOW_HZ, HIGH_HZ],
    btype="bandpass", fs=FS, output="sos"
)

manifest = []
print("COHORT 3 PREPROCESSING")
print("=" * 76)

for sid in range(1, 11):
    rec = DATA / str(sid) / f"{sid}.rec"
    ann = DATA / str(sid) / f"{sid}_1.txt"
    dest = OUTDIR / f"subject_{sid:02d}.npz"

    try:
        h = parse_header(rec)
        labels_text = [
            x.strip()
            for x in ann.read_text(encoding="utf-8-sig").splitlines()
            if x.strip()
        ]
        unknown = sorted(set(labels_text) - set(LABEL_MAP))
        if unknown:
            raise RuntimeError(f"Unexpected labels: {unknown}")

        y = np.array([LABEL_MAP[x] for x in labels_text], dtype=np.int64)
        expected_samples = len(y) * SAMPLES_PER_EPOCH
        actual_samples = h["num_records"] * int(
            FS * h["record_duration"]
        )
        if actual_samples != expected_samples:
            raise RuntimeError(
                f"Signal/label length mismatch: {actual_samples} vs {expected_samples}"
            )

        raw = load_continuous_eeg(rec, h)

        # Filter each continuous channel before cutting epochs.
        for ch in range(len(CHANNELS)):
            raw[ch] = sosfiltfilt(sos, raw[ch]).astype(np.float32)

        if not np.isfinite(raw).all():
            raise RuntimeError("Filtered EEG contains non-finite values")

        # Exact reshape: (channels, epochs, samples) -> (epochs, channels, samples)
        X = raw.reshape(
            len(CHANNELS), len(y), SAMPLES_PER_EPOCH
        ).transpose(1, 0, 2).copy()

        if X.shape != (len(y), len(CHANNELS), SAMPLES_PER_EPOCH):
            raise RuntimeError(f"Unexpected output shape: {X.shape}")

        np.savez_compressed(
            dest,
            X=X,
            y=y,
            channels=np.array(CHANNELS),
            sampling_rate=np.array(FS),
            epoch_seconds=np.array(EPOCH_SECONDS),
            filter_band_hz=np.array([LOW_HZ, HIGH_HZ]),
            subject=np.array(sid),
        )

        size_mb = dest.stat().st_size / (1024 * 1024)
        print(
            f"Subject {sid:2d}: X={X.shape}, y={y.shape}, "
            f"finite={bool(np.isfinite(X).all())}, "
            f"file={size_mb:.1f} MB, PASS"
        )
        manifest.append({
            "subject": sid,
            "epochs": len(y),
            "channels": len(CHANNELS),
            "samples_per_epoch": SAMPLES_PER_EPOCH,
            "output_file": str(dest),
            "size_mb": round(size_mb, 2),
            "result": "PASS",
            "error": "",
        })

        del raw, X, y
        gc.collect()

    except Exception as exc:
        print(f"Subject {sid:2d}: FAIL — {type(exc).__name__}: {exc}")
        manifest.append({
            "subject": sid,
            "epochs": "",
            "channels": "",
            "samples_per_epoch": "",
            "output_file": str(dest),
            "size_mb": "",
            "result": "FAIL",
            "error": f"{type(exc).__name__}: {exc}",
        })

manifest_path = OUTDIR / "preprocessing_manifest.csv"
with manifest_path.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(manifest[0].keys()))
    writer.writeheader()
    writer.writerows(manifest)

config = {
    "filter": "4th-order Butterworth bandpass, applied with sosfiltfilt",
    "filter_band_hz": [LOW_HZ, HIGH_HZ],
    "sampling_rate_hz": FS,
    "epoch_seconds": EPOCH_SECONDS,
    "channels": CHANNELS,
    "label_map": LABEL_MAP,
    "normalization": "Not applied yet; must be fitted on training subjects only",
    "source_annotations": "_1.txt",
    "source_data_modified": False,
}
(OUTDIR / "preprocessing_config.json").write_text(
    json.dumps(config, indent=2), encoding="utf-8"
)

failed = [m for m in manifest if m["result"] != "PASS"]
print("=" * 76)
print("OVERALL:", "FAIL" if failed else "PASS")
print("Subjects passed:", len(manifest) - len(failed), "/ 10")
print("Manifest:", manifest_path)
print("Output directory:", OUTDIR)
print("Normalization has NOT been applied.")
print("Original recordings and annotations were not modified.")
