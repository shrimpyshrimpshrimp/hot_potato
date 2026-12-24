import numpy as np
import pandas as pd

WINDOW = 10  # readings, about 0.2 s at 50 Hz
CHANNELS = ["total_acc_x", "total_acc_y", "total_acc_z"]
FEATURES = ["last", "mean", "max", "change"]


def window_features(xyz):
    acc = np.sqrt((xyz ** 2).sum(axis=1))      # strength, the same at any rotation
    step = np.diff(xyz, axis=0)                # change in (x, y, z) between readings
    return {
        "last": acc[-1],
        "mean": acc.mean(),
        "max": acc.max(),
        "change": np.sqrt((step ** 2).sum(axis=1)).mean(),
    }


def extract_features(df):
    xyz = df[CHANNELS].to_numpy(dtype=float)
    ends = range(WINDOW - 1, len(df))
    out = pd.DataFrame([window_features(xyz[i - WINDOW + 1:i + 1]) for i in ends]) #sliding window
    out["timestamp_us"] = df["timestamp_us"].to_numpy()[WINDOW - 1:]
    out["label"] = df["label"].to_numpy()[WINDOW - 1:]
    return out
