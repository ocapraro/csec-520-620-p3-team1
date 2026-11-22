"""Fit K-means on complete sessions and export one score per session."""
import argparse
import hashlib
import json
import platform
import time
import tracemalloc
from pathlib import Path
from importlib.metadata import version

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
FEATURES = [
    "event_count", "failed_call_count", "failure_rate", "distinct_api_count",
    "distinct_service_count", "distinct_region_count", "duration_seconds",
    "mean_gap_seconds",
]


def fingerprint(path):
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load_events(path):
    events = pd.read_csv(path, dtype=str, keep_default_na=False, usecols=[
        "eventID", "eventTime", "session_id", "eventName", "eventSource",
        "awsRegion", "errorCode",
    ])
    for column in events.columns:
        events[column] = events[column].str.strip()
    if events.empty or events.eventID.eq("").any() or events.eventID.duplicated().any():
        raise ValueError(f"Empty input or blank/duplicate event IDs in {path}")
    if events.session_id.eq("").any():
        raise ValueError(f"Missing session IDs in {path}. Resolve the session membership upstream.")
    events["eventTime"] = pd.to_datetime(events.eventTime, utc=True, errors="raise")
    if events.eventTime.isna().any():
        raise ValueError(f"Missing event timestamps in {path}")
    return events


def session_features(events):
    events = events.copy()
    events["failed"] = events.errorCode.ne("").astype(int)
    sessions = events.groupby("session_id", sort=True).agg(
        session_start=("eventTime", "min"), session_end=("eventTime", "max"),
        event_count=("eventID", "size"), failed_call_count=("failed", "sum"),
        distinct_api_count=("eventName", "nunique"),
        distinct_service_count=("eventSource", "nunique"),
        distinct_region_count=("awsRegion", "nunique"),
    ).reset_index()
    sessions["failure_rate"] = sessions.failed_call_count / sessions.event_count
    sessions["duration_seconds"] = (sessions.session_end - sessions.session_start).dt.total_seconds()
    sessions["mean_gap_seconds"] = sessions.duration_seconds / (sessions.event_count - 1).clip(lower=1)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=ROOT / "data/train.csv")
    parser.add_argument("--validation", type=Path, default=ROOT / "data/validation.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "results/kmeans_sessions")
    parser.add_argument("--clusters", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-init", type=int, default=10)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh --out directory for this run.")
    train_events, validation_events = load_events(args.train), load_events(args.validation)
    if set(train_events.eventID) & set(validation_events.eventID):
        raise ValueError("Train and validation share event IDs")
    if set(train_events.session_id) & set(validation_events.session_id):
        raise ValueError("Train and validation share session IDs")
    chronological = bool(train_events.eventTime.max() < validation_events.eventTime.min())
    train, validation = session_features(train_events), session_features(validation_events)
    if not 1 <= args.clusters <= len(train) or args.n_init < 1:
        parser.error("Cluster count must fit the training population and n-init must be positive.")
    model = make_pipeline(StandardScaler(), KMeans(
        n_clusters=args.clusters, random_state=args.seed, n_init=args.n_init,
    ))
    tracemalloc.start()
    start, cpu_start = time.perf_counter(), time.process_time()
    model.fit(train[FEATURES])
    fit_seconds, cpu_seconds = time.perf_counter() - start, time.process_time() - cpu_start
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    start = time.perf_counter()
    validation_scores = scored_sessions(model, validation)
    score_seconds = time.perf_counter() - start
    train_scores = scored_sessions(model, train)
    args.out.mkdir(parents=True)
    train_scores.to_csv(args.out / "train_session_scores.csv", index=False)
    validation_scores.to_csv(args.out / "validation_session_scores.csv", index=False)
    joblib.dump(model, args.out / "session_model.joblib")
    metadata = {
        "evaluation_unit": "complete_session", "features": FEATURES,
        "training_events": len(train_events), "training_sessions": len(train),
        "validation_events": len(validation_events), "validation_sessions": len(validation),
        "parameters": model[-1].get_params(), "fit_seconds": fit_seconds,
        "fit_cpu_seconds": cpu_seconds, "validation_score_seconds": score_seconds,
        "python_traced_peak_mib": peak / 1048576,
        "memory_scope": "Python-traced allocations during preprocessing and fit",
        "strict_chronological_boundary": chronological,
        "train_time_min": str(train_events.eventTime.min()), "train_time_max": str(train_events.eventTime.max()),
        "validation_time_min": str(validation_events.eventTime.min()), "validation_time_max": str(validation_events.eventTime.max()),
        "shared_event_ids": 0, "shared_session_ids": 0,
        "python": platform.python_version(), "platform": platform.platform(),
        "versions": {name: version(name) for name in ["numpy", "pandas", "scikit-learn", "joblib"]},
        "input_sha256": {str(path): fingerprint(path) for path in [args.train, args.validation]},
        "prediction_time": "after the session is complete",
    }
    (args.out / "training_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    scaled = model[0].transform(train[FEATURES])
    pca = PCA(n_components=2, random_state=args.seed).fit(scaled)
    points, centers = pca.transform(scaled), pca.transform(model[-1].cluster_centers_)
    fig, ax = plt.subplots(figsize=(9, 6))
    for cluster in sorted(train_scores.cluster_id.unique()):
        mask = train_scores.cluster_id.eq(cluster).to_numpy()
        ax.scatter(points[mask, 0], points[mask, 1], s=12, alpha=.5, label=f"Cluster {cluster}")
    ax.scatter(centers[:, 0], centers[:, 1], marker="X", s=100, c="black", label="Centroids")
    ax.set(title="Training sessions and K-means centroids",
           xlabel=f"PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)",
           ylabel=f"PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.out / "training_session_clusters.png", dpi=200)
    plt.close(fig)
    print(f"Trained on {len(train):,} sessions; scored {len(validation):,} validation sessions.")
    print(f"Strict chronological boundary: {chronological}. Recorded in training_metadata.json.")
    print(f"Saved results to {args.out.resolve()}")


if __name__ == "__main__":
    main()
