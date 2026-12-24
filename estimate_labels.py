"""Make rough in-air intervals from a recording, for a human to correct with the video.

    python3 estimate_labels.py 1.csv 3.csv
    python3 estimate_labels.py 1.csv --tap-video 7.12

--tap-video is the video time (seconds) of the FIRST of the three sync taps.
It adds video_start_s / video_end_s columns, so you can jump straight to each throw.

Reads N.csv from "original_data" (never modifies it) and writes N_estimate.csv to
"estimated_data", one row per interval:
    tap    the three sync taps (first to third); do not edit this row
    air    long free-fall dip, probably a throw
    check  short dip, probably not a throw; decide from the video
Anything not covered by a row is in hand.
"""
import argparse
import csv
import math
from pathlib import Path

FREE_FALL = 4.0      # m/s^2: below this counts as falling
LOOSE = 5.0          # looser threshold, only used to find "check" rows
MIN_AIR = 0.25       # s: free fall at least this long is "air"
MIN_CHECK = 0.10     # s: shorter dips are ignored
MERGE_GAP = 0.05     # s: join dips split by a brief blip
MAX_SAMPLE_GAP = 0.10  # s: a longer hole means missing data
TAP_LEVEL = 20.0     # m/s^2: a sync tap spikes above this
TAP_SPACING = (0.2, 0.7)  # s between consecutive taps
TAP_SEARCH = 10.0    # s: taps must be this early in the recording


HERE = Path(__file__).resolve().parent


def locate(path):
    """Find a recording given as 3.csv, looking in "original_data" too."""
    for p in (path, HERE / "original_data" / path.name):
        if p.exists():
            return p
    raise SystemExit(f"{path.name} not found here or in 'original_data'")


def sibling(path, folder, name):
    """Recordings in "original_data" use the folders beside it; others use their own folder."""
    if path.resolve().parent.name == "original_data":
        return path.resolve().parent.parent / folder / name
    return path.with_name(name)


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    us = [int(r["timestamp_us"]) for r in rows]
    t = [(u - us[0]) / 1e6 for u in us]
    mag = [math.sqrt(sum(float(r[f"total_acc_{a}"]) ** 2 for a in "xyz")) for r in rows]
    return us, t, mag


def find_dips(t, mag, threshold):
    """Index pairs (first low sample, first sample after the dip)."""
    dips, start = [], None
    for i, m in enumerate(mag):
        hole = i > 0 and t[i] - t[i - 1] > MAX_SAMPLE_GAP
        if start is not None and (m >= threshold or hole):
            dips.append([start, i - 1 if hole else i])
            start = None
        if start is None and m < threshold:
            start = i
    if start is not None:
        dips.append([start, len(mag) - 1])
    merged = []
    for d in dips:
        if merged and t[d[0]] - t[merged[-1][1]] <= MERGE_GAP:
            merged[-1][1] = d[1]
        else:
            merged.append(d)
    return merged


def find_taps(t, mag):
    """Times of the first three evenly spaced spikes, or None."""
    peaks = []
    for i in range(1, len(mag) - 1):
        if t[i] > TAP_SEARCH:
            break
        if mag[i] > TAP_LEVEL and mag[i] >= mag[i - 1] and mag[i] > mag[i + 1]:
            if peaks and t[i] - t[peaks[-1]] < TAP_SPACING[0]:
                if mag[i] > mag[peaks[-1]]:
                    peaks[-1] = i
            else:
                peaks.append(i)
    for a, b, c in zip(peaks, peaks[1:], peaks[2:]):
        if all(TAP_SPACING[0] <= d <= TAP_SPACING[1] for d in (t[b] - t[a], t[c] - t[b])):
            return [t[a], t[b], t[c]]
    return None


def estimate(path, tap_video, force):
    path = locate(path)
    out = sibling(path, "estimated_data", path.stem + "_estimate.csv")
    if out.exists() and not force:
        print(f"{out.name} already exists, skipped so your corrections are safe (--force overwrites)")
        return
    us, t, mag = load(path)
    taps = find_taps(t, mag)
    if tap_video is not None and taps is None:
        raise SystemExit(f"{path.name}: no taps found, cannot line up the video")

    found = [(a, b, "air") for a, b in find_dips(t, mag, FREE_FALL) if t[b] - t[a] >= MIN_AIR]
    air = list(found)
    for a, b in find_dips(t, mag, LOOSE):
        in_taps = taps and t[a] <= taps[2] + 0.3
        overlaps = any(a < y and x < b for x, y, _ in air)
        if t[b] - t[a] >= MIN_CHECK and not in_taps and not overlaps:
            found.append((a, b, "check"))
    found.sort()
    if taps:
        found.insert(0, (t.index(taps[0]), t.index(taps[2]), "tap"))

    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "label", "start_s", "end_s", "duration_s", "after_tap_start_s",
                    "after_tap_end_s", "video_start_s", "video_end_s",
                    "start_timestamp_us", "end_timestamp_us", "notes"])
        for n, (a, b, label) in enumerate(found, 0 if taps else 1):
            rel = [f"{t[i] - taps[0]:.3f}" for i in (a, b)] if taps else ["", ""]
            vid = ([f"{t[i] - taps[0] + tap_video:.3f}" for i in (a, b)]
                   if tap_video is not None else ["", ""])
            w.writerow([n, label, f"{t[a]:.3f}", f"{t[b]:.3f}", f"{t[b] - t[a]:.3f}",
                        *rel, *vid, us[a], us[b], ""])

    print(f"{path.name} -> {out.name}: {sum(x[2] == 'air' for x in found)} air, "
          f"{sum(x[2] == 'check' for x in found)} check")
    print("  taps at", ", ".join(f"{x:.3f}s" for x in taps) if taps else "NOT FOUND")
    for i in range(1, len(t)):
        if t[i] - t[i - 1] > MAX_SAMPLE_GAP:
            print(f"  missing data: {t[i - 1]:.2f}s to {t[i]:.2f}s")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--tap-video", type=float, help="video time in seconds of the first tap (one file only)")
    p.add_argument("--force", action="store_true", help="overwrite an existing estimate")
    args = p.parse_args()
    if args.tap_video is not None and len(args.files) != 1:
        p.error("--tap-video works with one file at a time")
    for file in args.files:
        estimate(file, args.tap_video, args.force)
