import argparse
import csv
from bisect import bisect_left
from pathlib import Path

from estimate_labels import MAX_SAMPLE_GAP, find_taps, load, locate, sibling

LABELS = {"tap", "air", "hand", "check", "invalid"}
AFTER_TAPS = 0.3  # s: also drop this much after the third tap
MIN_PIECE = 1.0   # s: shorter leftover pieces are dropped


def number(row, key):
    text = (row.get(key) or "").strip()
    return float(text) if text else None


def nearest(t, x):
    i = bisect_left(t, x)
    if i == 0:
        return 0
    if i == len(t):
        return len(t) - 1
    return i if t[i] - x < x - t[i - 1] else i - 1


def read_intervals(est, t, tap_sensor):
    """Checked, sorted (first index, index after last, label) tuples."""
    with open(est, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        rows = [(reader.line_num, r) for r in reader if any(v for v in r.values() if v)]
    for _, r in rows:
        r["label"] = (r["label"] or "").strip().lower()

    tap_rows = [r for _, r in rows if r["label"] == "tap"]
    if len(tap_rows) != 1:
        raise SystemExit(f"{est.name}: expected exactly one row labeled tap, found {len(tap_rows)}")
    tap_video = number(tap_rows[0], "video_start_s")
    if tap_video is None:
        raise SystemExit(f"{est.name}: no video times yet, run estimate_labels.py with --tap-video first")
    shift = tap_video - tap_sensor

    errors, spans = [], []
    for line, r in rows:
        if r["label"] not in LABELS:
            errors.append(f"line {line}: unknown label '{r['label']}'")
        a, b = number(r, "video_start_s"), number(r, "video_end_s")
        if a is None or b is None:
            errors.append(f"line {line}: video_start_s or video_end_s is empty")
        elif b <= a:
            errors.append(f"line {line}: end {b} is not after start {a}")
        elif a - shift < t[0] - 0.05 or b - shift > t[-1] + 0.05:
            errors.append(f"line {line}: {a} to {b} is outside the sensor recording")
        else:
            i, j = nearest(t, a - shift), nearest(t, b - shift)
            if i == j:
                errors.append(f"line {line}: too short to contain a sensor reading")
            spans.append((i, j, r["label"], line))
    spans.sort()
    for p, q in zip(spans, spans[1:]):
        if q[0] < p[1]:
            errors.append(f"lines {p[3]} and {q[3]} overlap")
    if errors:
        raise SystemExit(f"{est.name}: nothing written, please fix:\n  " + "\n  ".join(errors))
    return [s[:3] for s in spans]


def label(path, force):
    path = locate(path)
    _, t, mag = load(path)
    taps = find_taps(t, mag)
    if taps is None:
        raise SystemExit(f"{path.name}: no taps found in the sensor data")
    spans = read_intervals(sibling(path, "estimated_data", path.stem + "_estimate.csv"), t, taps[0])

    labels = ["hand"] * len(t)
    for i, j, name in spans:
        labels[i:j] = [name] * (j - i)

    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        fields, rows = reader.fieldnames + ["label"], list(reader)

    pieces, dropped = [], {}
    for i in range(len(rows)):
        why = "start/taps" if t[i] <= taps[2] + AFTER_TAPS else labels[i]
        if why not in ("air", "hand"):
            dropped[why] = dropped.get(why, 0) + 1
        elif pieces and pieces[-1][-1] == i - 1 and t[i] - t[i - 1] <= MAX_SAMPLE_GAP:
            pieces[-1].append(i)
        else:
            pieces.append([i])
    short = [p for p in pieces if t[p[-1]] - t[p[0]] < MIN_PIECE]
    if short:
        dropped["in short pieces"] = sum(map(len, short))
    pieces = [p for p in pieces if p not in short]

    letters = [chr(ord("a") + n) for n in range(len(pieces))] if len(pieces) > 1 else [""]
    outs = [sibling(path, "final_data", f"{path.stem}{x}_labeled.csv") for x in letters]
    existing = [o.name for o in outs if o.exists()]
    if existing and not force:
        print(f"{path.name}: {', '.join(existing)} already exists, nothing written (--force overwrites)")
        return

    print(f"{path.name}: {sum(s[2] == 'air' for s in spans)} throws")
    for out, piece in zip(outs, pieces):
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fields)
            w.writeheader()
            w.writerows({**rows[i], "label": labels[i]} for i in piece)
        air = sum(labels[i] == "air" for i in piece)
        print(f"  {out.name}: {t[piece[0]]:.2f}s to {t[piece[-1]]:.2f}s, "
              f"{len(piece)} readings, {air / len(piece):.0%} air")
    print("  left out:", ", ".join(f"{n} {k}" for k, n in dropped.items()))
    if "check" in dropped:
        print("  WARNING: check rows were left out; decide them in the estimate file")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--force", action="store_true", help="overwrite existing labeled files")
    args = p.parse_args()
    for file in args.files:
        label(file, args.force)
