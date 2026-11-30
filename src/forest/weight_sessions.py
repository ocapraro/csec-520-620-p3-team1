"""Apply fixed, review-informed weights to existing forest session scores.

This does not fit a classifier or refit the Isolation Forest. Higher weighted
scores mean higher review priority; they are not probabilities.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


HIGH_IMPACT_ACTIONS = {
    "CopySnapshot", "ModifySnapshotAttribute", "RegisterImage",
    "CreateVolume", "CreateKeyPair", "RunInstances",
    "StopConfigurationRecorder", "DeleteBucket", "PutBucketPolicy",
    "PutBucketAcl", "PutBucketWebsite", "CreateBucket",
    "AuthorizeSecurityGroupIngress", "CreateSecurityGroup",
}
SECURITY_DISCOVERY_ACTIONS = {
    "DescribeSecurityGroups", "DescribeNetworkAcls", "DescribeRouteTables",
    "DescribeVpcEndpoints", "DescribeVpcs", "GetAccountAuthorizationDetails",
    "ListPolicies", "ListRoles", "ListUsers", "GetPolicy",
}

# Deliberately fixed from the review themes, not optimized against labels.
WEIGHTS = {
    "forest_novelty": 0.15,
    "high_impact_action": 0.25,
    "denied_high_impact_action": 0.20,
    "security_tool_agent": 0.15,
    "cross_region_sweep": 0.15,
    "security_discovery_sweep": 0.10,
    "backup_high_impact_action": 0.10,
    "high_error_fraction": 0.10,
    "multi_service_probe": 0.08,
    "repeated_dry_run": 0.10,
}


def weight_sessions(events: pd.DataFrame, sessions: pd.DataFrame,
                    reference_sessions: pd.DataFrame | None = None) -> pd.DataFrame:
    if events["eventID"].duplicated().any() or sessions["session_id"].duplicated().any():
        raise ValueError("Expected unique event IDs and session IDs")
    if set(events["session_id"]) != set(sessions["session_id"]):
        raise ValueError("Event and session score files cover different sessions")

    action = events["eventName"].fillna("").astype(str)
    error = events["errorCode"].fillna("").astype(str)
    agent = events["userAgent"].fillna("").astype(str)
    high_impact = action.isin(HIGH_IMPACT_ACTIONS)
    denied = error.str.contains("Denied|Unauthorized", case=False, regex=True)
    rows = events[["session_id", "eventName", "eventSource", "awsRegion"]].copy()
    rows["high_impact_action"] = high_impact.astype("int8")
    rows["backup_high_impact_action"] = (
        high_impact & events["userIdentityuserName"].fillna("").eq("backup")
    ).astype("int8")
    rows["security_discovery"] = action.isin(SECURITY_DISCOVERY_ACTIONS).astype("int8")
    rows["denied_high_impact_action"] = (high_impact & denied).astype("int8")
    rows["security_tool_agent"] = agent.str.contains(
        r"kali|parrot", case=False, regex=True
    ).astype("int8")
    rows["has_error"] = error.ne("").astype("int8")
    rows["dry_run"] = error.str.contains("DryRun", case=False).astype("int8")
    groups = rows.groupby("session_id", sort=False)
    signals = groups.agg(
        event_count_check=("eventName", "size"),
        action_count=("eventName", "nunique"),
        service_count=("eventSource", "nunique"),
        region_count=("awsRegion", "nunique"),
        high_impact_action=("high_impact_action", "max"),
        backup_high_impact_action=("backup_high_impact_action", "max"),
        security_discovery=("security_discovery", "max"),
        denied_high_impact_action=("denied_high_impact_action", "max"),
        security_tool_agent=("security_tool_agent", "max"),
        error_count=("has_error", "sum"),
        dry_run_count=("dry_run", "sum"),
    ).reset_index()
    result = sessions.merge(signals, on="session_id", validate="one_to_one")
    if not result["event_count"].eq(result["event_count_check"]).all():
        raise ValueError("Event counts do not match existing session scores")
    result = result.drop(columns="event_count_check")
    if reference_sessions is None:
        result["forest_novelty"] = result["session_score"].rank(
            pct=True, ascending=False
        )
    else:
        reference = np.sort(reference_sessions["session_score"].to_numpy(dtype=float))
        if not len(reference):
            raise ValueError("Reference sessions cannot be empty")
        result["forest_novelty"] = (
            len(reference) - np.searchsorted(reference, result["session_score"], side="left")
        ) / len(reference)
    result["cross_region_sweep"] = (
        (result["region_count"] >= 4) & (result["action_count"] >= 8)
    ).astype("int8")
    result["security_discovery_sweep"] = (
        result["cross_region_sweep"].eq(1) & result["security_discovery"].eq(1)
    ).astype("int8")
    result["high_error_fraction"] = (
        (result["error_count"] / result["event_count"] >= 0.3)
        & (result["event_count"] >= 5)
    ).astype("int8")
    result["multi_service_probe"] = (result["service_count"] >= 4).astype("int8")
    result["repeated_dry_run"] = (result["dry_run_count"] >= 3).astype("int8")
    result["weighted_score"] = sum(
        result[name] * weight for name, weight in WEIGHTS.items()
    )
    result = result.sort_values(
        ["weighted_score", "session_id"], ascending=[False, True]
    ).reset_index(drop=True)
    result["weighted_rank"] = result.index + 1
    return result


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    base = root / "results/forest_train"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", type=Path, default=base / "scored_training_events.csv")
    parser.add_argument("--sessions", type=Path, default=base / "scored_training_sessions.csv")
    parser.add_argument("--output", type=Path, default=base / "weighted_training_sessions.csv")
    args = parser.parse_args()
    events = pd.read_csv(args.events, low_memory=False)
    sessions = pd.read_csv(args.sessions)
    ranked = weight_sessions(events, sessions)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    ranked.to_csv(args.output, index=False)
    ranked.head(100).to_csv(args.output.with_name("top_100_weighted_training_sessions.csv"), index=False)
    args.output.with_name("weighted_score_metadata.json").write_text(
        json.dumps({
            "source_event_scores": str(args.events),
            "source_session_scores": str(args.sessions),
            "weights": WEIGHTS,
            "score_direction": "higher is higher review priority",
            "score_type": "fixed weighted ranking, not a probability or trained classifier",
            "high_impact_actions": sorted(HIGH_IMPACT_ACTIONS),
            "security_discovery_actions": sorted(SECURITY_DISCOVERY_ACTIONS),
            "signal_definitions": {
                "forest_novelty": "Percentile of original mean session score, reversed",
                "high_impact_action": "At least one action in high_impact_actions",
                "backup_high_impact_action": "Backup identity attempts a high-impact action",
                "denied_high_impact_action": "At least one high-impact action denied or unauthorized",
                "security_tool_agent": "User agent mentions Kali or Parrot",
                "cross_region_sweep": "At least 4 regions and 8 distinct actions",
                "security_discovery_sweep": "Cross-region sweep includes security or IAM discovery",
                "high_error_fraction": "At least 30% errors in a session of at least 5 events",
                "multi_service_probe": "At least 4 AWS services",
                "repeated_dry_run": "At least 3 DryRun errors",
            },
        }, indent=2) + "\n"
    )
    print(f"Ranked {len(ranked):,} training sessions: {args.output}")


if __name__ == "__main__":
    main()
