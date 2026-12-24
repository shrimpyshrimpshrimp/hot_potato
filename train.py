"""Train the final random forest on all nine groups and save it.

    python3 train.py

Writes model.joblib, which receive.py loads. This gives no score: evaluate.py
does that. Run it again after changing the data, features.py or the forest.
"""
import joblib

from evaluate import HERE, load_groups, random_forest
from features import FEATURES


def main():
    data = load_groups()
    model = random_forest()  # the same settings that evaluate.py scored
    model.fit(data[FEATURES].to_numpy(), data["label"])
    model.set_params(n_jobs=1)  # faster when predicting one window at a time
    joblib.dump(model, HERE / "model.joblib")
    print(f"trained on {len(data)} windows from {data['group'].nunique()} groups")
    print("saved model.joblib")


if __name__ == "__main__":
    main()
