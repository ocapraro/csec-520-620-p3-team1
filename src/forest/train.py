from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd

if __package__:
    from .Forest import Forest
else:
    from Forest import Forest


def load_features(data):
    """Encode CloudTrail event attributes for Isolation Forest training."""
    categorical_columns = [
        "eventName",
        "eventSource",
        "awsRegion",
        "userIdentitytype",
        "eventType",
        "userAgent",
        "errorCode",
        "requestParametersinstanceType",
    ]
    categories = data[categorical_columns].astype("string").fillna("unknown")
    # Keep the client family rather than thousands of version/OS combinations.
    categories["userAgent"] = categories["userAgent"].str.split().str[0].str.split("/").str[0]
    features = pd.get_dummies(categories, dtype="float32", sparse=True)
    event_time = pd.to_datetime(data["eventTime"], utc=True, errors="raise")
    features["event_hour"] = pd.arrays.SparseArray(event_time.dt.hour, fill_value=0)
    features["event_day_of_week"] = pd.arrays.SparseArray(
        event_time.dt.day_of_week, fill_value=0
    )
    # Retrospective features: these describe completed sessions, not live alerts.
    context = data[["session_id", "userIdentityarn", "eventSource", "eventName",
                    "sourceIPAddress"]].copy()
    context["event_time"] = event_time
    context["has_error"] = data["errorCode"].notna().astype(float)
    # Do not merge different callers that happen to share a session identifier.
    missing_session = pd.Series(
        [f"missing-{i}" for i in range(len(data))], index=data.index
    )
    context["session_id"] = context["session_id"].fillna(missing_session)
    groups = context.groupby(["userIdentityarn", "session_id"], dropna=False)
    numeric = pd.DataFrame(index=data.index)
    numeric["session_event_count"] = groups["eventName"].transform("size")
    numeric["session_service_count"] = groups["eventSource"].transform("nunique")
    numeric["session_action_count"] = groups["eventName"].transform("nunique")
    numeric["session_ip_count"] = groups["sourceIPAddress"].transform("nunique")
    duration = (groups["event_time"].transform("max")
                - groups["event_time"].transform("min")).dt.total_seconds()
    numeric["session_duration_seconds"] = duration
    for column in numeric:
        features[column] = pd.arrays.SparseArray(
            np.log1p(numeric[column]).astype("float32"), fill_value=0
        )
    features["session_error_fraction"] = pd.arrays.SparseArray(
        groups["has_error"].transform("mean").astype("float32"), fill_value=0
    )
    for column in (
        "previous_failed_requests",
        "previous_successful_requests",
        "num_different_requests_made",
        "avg_seconds_between_events",
    ):
        if column not in data:
            raise ValueError(f"Training data is missing {column}")
        values = pd.to_numeric(data[column], errors="raise")
        if values.isna().any() or (values < 0).any():
            raise ValueError(f"{column} must contain nonnegative values without blanks")
        features[column] = pd.arrays.SparseArray(
            np.log1p(values.to_numpy(dtype="float32")), fill_value=0
        )
    return features


def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Fit Isolation Forest on the session-aware training split")
    parser.add_argument("--data", type=Path, default=root / "data/session_splits/train.csv")
    parser.add_argument("--output-dir", type=Path, default=root / "results/forest_train")
    args = parser.parse_args()
    data = pd.read_csv(args.data, low_memory=False)
    features = load_features(data)

    forest = Forest(data, n_estimators=200, contamination=0.01, sample_size=1024)
    forest.train(features)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    forest.data.to_csv(args.output_dir / "scored_training_events.csv", index=False)
    forest.data.nsmallest(100, "anomaly_score").to_csv(
        args.output_dir / "top_100_unusual_training_events.csv", index=False
    )
    metadata = {
        "input": str(args.data),
        "training_events": len(data),
        "feature_count": len(features.columns),
        "flagged_events": int((forest.data["anomaly"] == -1).sum()),
        "n_estimators": 200,
        "contamination": 0.01,
        "sample_size": 1024,
        "random_state": 42,
        "score_direction": "lower is more unusual",
    }
    (args.output_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
