from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd

if __package__:
    from .Forest import Forest
    from .weight_sessions import HIGH_IMPACT_ACTIONS, SECURITY_DISCOVERY_ACTIONS
else:
    from Forest import Forest
    from weight_sessions import HIGH_IMPACT_ACTIONS, SECURITY_DISCOVERY_ACTIONS


# Isolation Forest is invariant to positive scaling of a single column. Repeated
# columns instead increase the chance that a split uses the selected signal.
EVENT_FEATURE_REPEATS = {
    "high_impact_action": 24,
    "denied_high_impact_action": 24,
    "backup_high_impact_action": 16,
    "security_tool_agent": 12,
    "cross_region_sweep": 16,
    "security_discovery_sweep": 12,
    "repeated_dry_run": 8,
    "high_error_fraction": 8,
    "multi_service_probe": 6,
}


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
    action = data["eventName"].fillna("").astype(str)
    error = data["errorCode"].fillna("").astype(str)
    high_impact = action.isin(HIGH_IMPACT_ACTIONS)
    context["high_impact_action"] = high_impact.astype("int8")
    context["denied_high_impact_action"] = (
        high_impact & error.str.contains("Denied|Unauthorized", case=False)
    ).astype("int8")
    context["backup_high_impact_action"] = (
        high_impact & data["userIdentityuserName"].fillna("").eq("backup")
    ).astype("int8")
    context["security_tool_agent"] = data["userAgent"].fillna("").str.contains(
        "kali|parrot", case=False
    ).astype("int8")
    context["security_discovery"] = action.isin(SECURITY_DISCOVERY_ACTIONS).astype("int8")
    context["dry_run"] = error.str.contains("DryRun", case=False).astype("int8")
    context["awsRegion"] = data["awsRegion"]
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
    region_count = groups["awsRegion"].transform("nunique")
    action_count = groups["eventName"].transform("nunique")
    service_count = groups["eventSource"].transform("nunique")
    sweep = (region_count >= 4) & (action_count >= 8)
    signals = {
        "high_impact_action": context["high_impact_action"],
        "denied_high_impact_action": context["denied_high_impact_action"],
        "backup_high_impact_action": context["backup_high_impact_action"],
        "security_tool_agent": context["security_tool_agent"],
        "cross_region_sweep": sweep.astype("int8"),
        "security_discovery_sweep": (
            sweep & groups["security_discovery"].transform("max").eq(1)
        ).astype("int8"),
        "repeated_dry_run": groups["dry_run"].transform("sum").ge(3).astype("int8"),
        "high_error_fraction": (
            groups["has_error"].transform("mean").ge(.3)
            & numeric["session_event_count"].ge(5)
        ).astype("int8"),
        "multi_service_probe": service_count.ge(4).astype("int8"),
    }
    for name, count in EVENT_FEATURE_REPEATS.items():
        values = pd.arrays.SparseArray(signals[name].astype("float32"), fill_value=0)
        for i in range(count):
            features[f"{name}__weight{i}"] = values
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
    parser.add_argument("--contamination", type=float, default=0.01)
    args = parser.parse_args()
    data = pd.read_csv(args.data, low_memory=False)
    features = load_features(data)

    if not 0 < args.contamination <= 0.5:
        raise ValueError("contamination must be in (0, 0.5]")
    forest = Forest(data, n_estimators=200, contamination=args.contamination, sample_size=1024)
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
        "contamination": args.contamination,
        "sample_size": 1024,
        "random_state": 42,
        "score_direction": "lower is more unusual",
        "event_feature_repeats": EVENT_FEATURE_REPEATS,
    }
    (args.output_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
