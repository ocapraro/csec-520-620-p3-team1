"""Fit K-means on individual CloudTrail events and export event scores."""

import argparse
import math
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import TruncatedSVD

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

CATEGORICAL = ["eventSource", "eventName", "awsRegion", "failed"]
REQUIRED = ["eventID", "eventSource", "eventName", "awsRegion", "errorCode"]


def load_events(path):
    events = pd.read_csv(path, usecols=REQUIRED, dtype=str, keep_default_na=False)
    for column in REQUIRED:
        events[column] = events[column].str.strip()

    if events.empty or events["eventID"].eq("").any():
        raise ValueError(f"{path} must contain events with nonblank event IDs.")
    if events["eventID"].duplicated().any():
        raise ValueError(f"{path} contains duplicate event IDs.")

    events["failed"] = events["errorCode"].ne("").map(
        {True: "failed", False: "no_error"}
    )
    return events


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--score", type=Path, help="Optional held-out event CSV")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--clusters", type=int, default=10)
    parser.add_argument("--budget", type=float, default=0.01)
    args = parser.parse_args()

    if not 0 < args.budget <= 1:
        parser.error("--budget must be a fraction in (0, 1].")

    train = load_events(args.train)
    if not 1 <= args.clusters <= len(train):
        parser.error("--clusters must be between 1 and the number of training events.")

    scored = train if args.score is None else load_events(args.score)
    if args.score is not None and train["eventID"].isin(scored["eventID"]).any():
        parser.error("Training and held-out files share event IDs.")

    preprocessing = ColumnTransformer([
        ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    model = make_pipeline(
        preprocessing,
        KMeans(n_clusters=args.clusters, n_init=10, random_state=42),
    )
    model.fit(train[CATEGORICAL])

    distances = model.transform(scored[CATEGORICAL])
    results = scored[["eventID"]].copy()
    results["cluster_id"] = distances.argmin(axis=1)
    results["score"] = distances.min(axis=1) ** 2

    results = results.sort_values(
        ["score", "eventID"], ascending=[False, True]
    ).reset_index(drop=True)
    results["rank"] = results.index + 1
    cutoff = math.ceil(len(results) * args.budget)
    results["predicted_suspicious"] = results["rank"].le(cutoff).astype(int)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.out, index=False)
        # Fit the 2D projection on training events, then project the test events.
    encoder = model.named_steps["columntransformer"]
    kmeans = model.named_steps["kmeans"]

    train_encoded = encoder.transform(train[CATEGORICAL])
    test_encoded = encoder.transform(scored[CATEGORICAL])

    projection = TruncatedSVD(n_components=2, random_state=42)
    projection.fit(train_encoded)
    points = projection.transform(test_encoded)
    centers = projection.transform(kmeans.cluster_centers_)

    # Keep cluster assignments in the same order as scored, before CSV sorting.
    cluster_ids = distances.argmin(axis=1)

    fig, ax = plt.subplots(figsize=(9, 6))
    for cluster_id in np.unique(cluster_ids):
        mask = cluster_ids == cluster_id
        ax.scatter(
            points[mask, 0], points[mask, 1],
            s=28, alpha=0.65, label=f"Cluster {cluster_id}",
        )

    ax.scatter(
        centers[:, 0], centers[:, 1],
        s=110, marker="X", color="black", label="Training centroids",
    )

    ax.set(
        title="Held-out CloudTrail events by K-means cluster",
        xlabel="SVD component 1",
        ylabel="SVD component 2",
    )
    ax.legend()
    fig.tight_layout()

    plot_path = args.out.with_name(f"{args.out.stem.removesuffix('_scores')}_clusters.png")
    fig.savefig(plot_path, dpi=200)
    plt.close(fig)
    print(f"Saved cluster plot to {plot_path}")
    print(f"Scored {len(results):,} events and flagged {cutoff:,} for review.")


if __name__ == "__main__":
    main()