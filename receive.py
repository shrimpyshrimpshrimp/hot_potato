"""Show AIR or HAND live in the terminal.

    python3 receive.py

Then scan the QR code on the page that opens and start sending from the phone.
Prints a line whenever the state changes. Ctrl+C stops it.
"""
import argparse
from collections import deque
from pathlib import Path

import joblib
import numpy as np

from features import FEATURES, WINDOW, window_features
from receiver import Receiver

CUTOFF = 0.8    # how sure the model must be to say AIR; higher is more conservative
MAX_GAP = 0.1   # s: start a new window if readings are missing for longer than this

model = joblib.load(Path(__file__).resolve().parent / "model.joblib")
AIR = list(model.classes_).index("air")

window = deque(maxlen=WINDOW)
last = {"run": None, "ts": None}
state = None


def predict(window):
    """Probability that the newest reading is in the air."""
    f = window_features(np.array(window))
    return model.predict_proba([[f[name] for name in FEATURES]])[0][AIR]


def on_sample(sample):
    """Called for every reading from the phone."""
    global state
    acc = sample["sensors"].get("totalAcc")  # includes gravity, like the training data
    if acc is None:
        return

    if sample["run"] != last["run"] or sample["ts"] - last["ts"] > MAX_GAP * 1e6:
        window.clear()
    last.update(run=sample["run"], ts=sample["ts"])

    window.append(acc)
    if len(window) < WINDOW:
        return

    proba = predict(window)
    new_state = "AIR" if proba >= CUTOFF else "HAND"
    if new_state != state:
        state = new_state
        print(f"{sample['timestamp_jst'][11:23]}  {state:4}  ({proba:.0%} air)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8765, help="use 0 to pick a free port")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    try:
        with Receiver(port=args.port, open_browser=not args.no_browser) as receiver:
            print(f"Open {receiver.origin}, scan the QR code and start sending. Ctrl+C stops.", flush=True)
            for sample in receiver.samples():
                on_sample(sample)
    except KeyboardInterrupt:
        print("\nstopped")
    except OSError as error:
        parser.exit(1, f"{error}\nIf the port is in use, add --port 0\n")


if __name__ == "__main__":
    main()
