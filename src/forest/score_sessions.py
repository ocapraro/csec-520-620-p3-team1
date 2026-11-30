"""Aggregate training event anomaly scores into ranked session scores."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def score_sessions(events: pd.DataFrame) -> pd.DataFrame:
    required = {"session_id", "eventID", "eventTime", "anomaly_score", "anomaly"}
    missing = required - set(events.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if events["session_id"].isna().any() or events["eventID"].duplicated().any():
        raise ValueError("Expected nonempty sessions and unique event IDs")

    scores = pd.to_numeric(events["anomaly_score"], errors="raise")
    if scores.isna().any():
        raise ValueError("Event scores cannot be blank")
    rows = events.assign(anomaly_score=scores, flagged=events["anomaly"].eq(-1))
    sessions = rows.groupby("session_id", sort=False).agg(
        event_count=("eventID", "size"),
        first_event_time=("eventTime", "min"),
        last_event_time=("eventTime", "max"),
        session_score=("anomaly_score", "mean"),
        lowest_event_score=("anomaly_score", "min"),
        median_event_score=("anomaly_score", "median"),
        flagged_event_count=("flagged", "sum"),
    ).reset_index()
    sessions["flagged_event_fraction"] = (
        sessions["flagged_event_count"] / sessions["event_count"]
    )
    return sessions.sort_values(
        ["session_score", "session_id"], ascending=[True, True]
    ).reset_index(drop=True).assign(suspicion_rank=lambda frame: frame.index + 1)


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", type=Path,
                        default=root / "results/forest_train/scored_training_events.csv")
    parser.add_argument("--output", type=Path,
                        default=root / "results/forest_train/scored_training_sessions.csv")
    args = parser.parse_args()
    events = pd.read_csv(args.events, low_memory=False)
    sessions = score_sessions(events)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sessions.to_csv(args.output, index=False)
    print(f"Scored {len(sessions):,} sessions from {len(events):,} training events: {args.output}")


if __name__ == "__main__":
    main()
