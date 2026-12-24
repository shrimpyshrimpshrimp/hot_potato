from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

from features import FEATURES, extract_features

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
THRESHOLD = 4.0  # m/s^2, the simple rule to compare against (same as in estimate_labels.py)


def logistic_regression():
    return LogisticRegression(max_iter=1000)


def random_forest():
    return RandomForestClassifier(n_estimators=100, min_samples_leaf=3, random_state=0, n_jobs=-1)


# name: (model, features)
METHODS = {
    "logistic regression, last only": (logistic_regression, ["last"]),
    "logistic regression": (logistic_regression, FEATURES),
    "random forest": (random_forest, FEATURES),
}


def load_groups():
    paths = sorted((HERE / "data").glob("group*.csv"), key=lambda p: int(p.stem[5:]))
    if not paths:
        raise SystemExit("no groups in data/, run split_data.py first")
    groups = []
    for path in paths:
        f = extract_features(pd.read_csv(path))
        f.insert(0, "group", int(path.stem[5:]))
        groups.append(f)
    return pd.concat(groups, ignore_index=True)


def cross_validate(data, make_model, features):
    """Probability of air for every window, always from a model that never saw its group."""
    proba = pd.Series(0.0, index=data.index)
    for g in data["group"].unique():
        train, test = data[data["group"] != g], data[data["group"] == g]
        mean, std = train[features].mean(), train[features].std(ddof=0)
        model = make_model()
        model.fit((train[features] - mean) / std, train["label"] == "air")
        proba[test.index] = model.predict_proba((test[features] - mean) / std)[:, 1]
    return proba


def score(true, pred):
    (_, false_air), (missed_air, _) = confusion_matrix(true, pred)
    return {"precision": precision_score(true, pred), "recall": recall_score(true, pred),
            "f1": f1_score(true, pred), "false_air": false_air, "missed_air": missed_air}


def main():
    data = load_groups()
    true = data["label"] == "air"
    print(f"{len(data)} windows, {true.mean():.0%} air, {data['group'].nunique()} groups\n")

    predictions = data[["group", "timestamp_us", "label"]].copy()
    predicted = {f"threshold < {THRESHOLD:g}": data["last"] < THRESHOLD}
    for name, (make_model, features) in METHODS.items():
        predictions[name] = cross_validate(data, make_model, features)
        predicted[name] = predictions[name] >= 0.5

    scores = pd.DataFrame({name: score(true, p) for name, p in predicted.items()}).T
    scores = scores.astype({"false_air": int, "missed_air": int})
    print(scores.round(3).to_string())

    per_group = pd.DataFrame({
        name: {g: f1_score(true[i], p[i]) for g, i in data.groupby("group").groups.items()}
        for name, p in predicted.items()})
    print("\nF1 per group")
    print(per_group.round(3).to_string())

    RESULTS.mkdir(exist_ok=True)
    scores.to_csv(RESULTS / "scores.csv", index_label="method")
    per_group.to_csv(RESULTS / "f1_per_group.csv", index_label="group")
    predictions.to_csv(RESULTS / "predictions.csv", index=False)


if __name__ == "__main__":
    main()
