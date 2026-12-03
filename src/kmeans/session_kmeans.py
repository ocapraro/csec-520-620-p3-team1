"""Fit K-means on CloudTrail sessions and export one score per session."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
API_COLUMNS = ["eventSource", "eventName"]
EVENT_COLUMNS = [
    "eventID",
    "eventTime",
    "session_id",
    "eventName",
    "eventSource",
    "awsRegion",
    "errorCode",
]
FEATURES = [
    "event_count",
    "failed_call_count",
    "failure_rate",
    "distinct_api_count",
    "distinct_service_count",
    "distinct_region_count",
    "duration_seconds",
    "mean_gap_seconds",
    "mean_api_rarity",
    "max_api_rarity",
]

HISTORY_COLUMNS = [
    "previous_failed_requests",
    "previous_successful_requests",
    "num_different_requests_made",
    "avg_seconds_between_events",
]

EVENT_COLUMNS = EVENT_COLUMNS + HISTORY_COLUMNS
FEATURES = FEATURES + HISTORY_COLUMNS

def fingerprint(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_events(path):
    events = pd.read_csv(
        path, dtype=str, keep_default_na=False, usecols=EVENT_COLUMNS
    )
    for column in events.columns:
        events[column] = events[column].str.strip()

    if events.empty or events.eventID.eq("").any() or events.eventID.duplicated().any():
        raise ValueError(f"Empty input or blank/duplicate event IDs in {path}")
    if events.session_id.eq("").any():
        raise ValueError(f"Missing session IDs in {path}")

    events["eventTime"] = pd.to_datetime(events.eventTime, utc=True, errors="raise")
    if events.eventTime.isna().any():
        raise ValueError(f"Missing event timestamps in {path}")

    for column in HISTORY_COLUMNS:
        events[column] = pd.to_numeric(events[column], errors="raise")

    return events


def session_features(events, action_counts, n_train_sessions):
    events = events.copy()
    events["failed"] = events.errorCode.ne("").astype(int)

    actions = pd.MultiIndex.from_frame(events[API_COLUMNS])
    counts = action_counts.reindex(actions, fill_value=0).to_numpy()
    events["api_rarity"] = -np.log((counts + 1) / (n_train_sessions + 1))

    sessions = events.groupby("session_id", sort=True).agg(
        session_start=("eventTime", "min"),
        session_end=("eventTime", "max"),
        event_count=("eventID", "size"),
        failed_call_count=("failed", "sum"),
        distinct_api_count=("eventName", "nunique"),
        distinct_service_count=("eventSource", "nunique"),
        distinct_region_count=("awsRegion", "nunique"),
        mean_api_rarity=("api_rarity", "mean"),
        max_api_rarity=("api_rarity", "max"),
    ).reset_index()

    sessions["failure_rate"] = sessions.failed_call_count / sessions.event_count
    sessions["duration_seconds"] = (
        sessions.session_end - sessions.session_start
    ).dt.total_seconds()
    sessions["mean_gap_seconds"] = (
        sessions.duration_seconds / (sessions.event_count - 1).clip(lower=1)
    )

    last_event_history = (
    events.sort_values(["session_id", "eventTime", "eventID"])
    .drop_duplicates("session_id", keep="last")
    [["session_id", *HISTORY_COLUMNS]]
)

    if not np.isfinite(last_event_history[HISTORY_COLUMNS].to_numpy(dtype=float)).all():
        raise ValueError("A session's last event has missing or invalid history values.")

    sessions = sessions.merge(
        last_event_history, on="session_id", how="left", validate="one_to_one"
    )
    return sessions


def scored_sessions(model, sessions):
    distances = model.transform(sessions[FEATURES])
    result = sessions.copy()
    result["cluster_id"] = distances.argmin(axis=1)
    result["distance_to_centroid"] = distances.min(axis=1)
    result["score"] = result.distance_to_centroid ** 2
    if not np.isfinite(result.score).all():
        raise ValueError("Nonfinite session scores")
    return result


def save_cluster_plot(model, scores, seed, output_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    scaled = model[0].transform(scores[FEATURES])
    pca = PCA(n_components=2, random_state=seed).fit(scaled)
    points = pca.transform(scaled)
    centers = pca.transform(model[-1].cluster_centers_)

    fig, ax = plt.subplots(figsize=(9, 6))
    for cluster in sorted(scores.cluster_id.unique()):
        mask = scores.cluster_id.eq(cluster).to_numpy()
        ax.scatter(
            points[mask, 0], points[mask, 1],
            s=12, alpha=0.5, label=f"Cluster {cluster}",
        )
    ax.scatter(
        centers[:, 0], centers[:, 1],
        marker="X", s=100, c="black", label="Centroids",
    )
    ax.set(
        title="Training sessions and K-means centroids",
        xlabel=f"PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)",
        ylabel=f"PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)",
    )
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=ROOT / "data/train.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "results/kmeans_sessions")
    parser.add_argument("--clusters", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-init", type=int, default=10)
    args = parser.parse_args()

    if args.out.exists():
        parser.error("Choose a fresh --out directory for this run.")

    events = load_events(args.train)
    n_train_sessions = events.session_id.nunique()
    if not 1 <= args.clusters <= n_train_sessions or args.n_init < 1:
        parser.error(
            "Clusters must be between 1 and the number of sessions, "
            "and n-init must be positive."
        )

    train_actions = events[["session_id", *API_COLUMNS]].drop_duplicates()
    action_counts = train_actions.groupby(API_COLUMNS).size()
    sessions = session_features(events, action_counts, n_train_sessions)

    model = make_pipeline(
        StandardScaler(),
        KMeans(n_clusters=args.clusters, random_state=args.seed, n_init=args.n_init),
    )
    start = time.perf_counter()
    model.fit(sessions[FEATURES])
    fit_seconds = time.perf_counter() - start

    start = time.perf_counter()
    scores = scored_sessions(model, sessions)
    score_seconds = time.perf_counter() - start

    args.out.mkdir(parents=True)
    scores.to_csv(args.out / "train_session_scores.csv", index=False)
    joblib.dump(model, args.out / "session_model.joblib")
    joblib.dump(
        {"action_counts": action_counts, "n_train_sessions": n_train_sessions},
        args.out / "api_rarity_lookup.joblib",
    )

    metadata = {
        "evaluation_unit": "complete_session",
        "prediction_time": "after the session is complete",
        "features": FEATURES,
        "training_events": len(events),
        "training_sessions": len(sessions),
        "train_time_min": str(events.eventTime.min()),
        "train_time_max": str(events.eventTime.max()),
        "parameters": model[-1].get_params(),
        "fit_seconds": fit_seconds,
        "training_score_seconds": score_seconds,
        "input_sha256": {str(args.train): fingerprint(args.train)},
    }
    (args.out / "training_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )

    if len(scores) >= 2:
        save_cluster_plot(
            model, scores, args.seed, args.out / "training_session_clusters.png"
        )

    print(f"Trained on and scored {len(scores):,} sessions from {len(events):,} events.")
    print(f"Saved results to {args.out.resolve()}")


if __name__ == "__main__":
    main()