from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from pathlib import Path
from .data_pipeline import CATEGORICAL, NUMERIC, normalize, read_events

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"

train = normalize(read_events(str(DATA_DIR / "train.csv"), "train"), "train")
validation = normalize(
    read_events(str(DATA_DIR / "validation.csv"), "validation"),
    "validation",
)

train_sample = (
    train.sort_values("event_id")
    .sample(n=min(4000, len(train)), random_state=42)
    .sort_values("event_id")
)
preprocessor = ColumnTransformer([("numeric", StandardScaler(), NUMERIC),
    ("categorical",
     OneHotEncoder(handle_unknown="ignore", max_categories=50),
     CATEGORICAL),
])

X_train = preprocessor.fit_transform(train_sample)
X_validation = preprocessor.transform(validation)

kmeans = KMeans(n_clusters = 10, random_state = 42, n_init=10)
kmeans.fit(X_train)

distances = kmeans.transform(X_train)

results = train_sample.copy()

results["cluster_id"] = distances.argmin(axis=1)
results["distance_to_centroid"] = distances.min(axis=1)

results["score"] = results["distance_to_centroid"] ** 2
output_dir = Path("results/kmeans")
output_dir.mkdir(parents=True, exist_ok=True)

output_file = output_dir / "train_scores.csv"
results.to_csv(output_file, index=False)
print(f"Saved {len(results):,} training scores to {output_file.resolve()}")
print(f"Saved {len(results)} events to {output_file.resolve()}")

# PCA needs a dense matrix for this small training sample.
train_dense = (
    X_train.toarray()
    if hasattr(X_train, "toarray")
    else X_train
)

validation_dense = (
    X_validation.toarray()
    if hasattr(X_validation, "toarray")
    else X_validation
)

# Learn the projection from training data only.
pca = PCA(n_components=2, random_state=42)
pca.fit(train_dense)

points = pca.transform(train_dense)
centers = pca.transform(kmeans.cluster_centers_)

fig, ax = plt.subplots(figsize=(10, 7))
cmap = plt.get_cmap("tab10")

for cluster_id in sorted(results["cluster_id"].unique()):
    mask = results["cluster_id"].to_numpy() == cluster_id

    ax.scatter(
        points[mask, 0],
        points[mask, 1],
        color=cmap(int(cluster_id)),
        label=f"Cluster {cluster_id}",
        s=18,
        alpha=0.5,
    )

# Show all ten training centroids.
ax.scatter(
    centers[:, 0],
    centers[:, 1],
    color="black",
    marker="X",
    s=160,
    label="Training centroids",
)

variance = pca.explained_variance_ratio_

ax.set_xlabel(f"Principal component 1 ({variance[0]:.1%} variance)")
ax.set_ylabel(f"Principal component 2 ({variance[1]:.1%} variance)")
ax.set_title("K-means: training sample and centroids")
ax.legend()
fig.tight_layout()

plot_file = output_dir / "kmeans_training_clusters.png"
fig.savefig(plot_file, dpi=300, bbox_inches="tight")
print(f"Saved plot to {plot_file.resolve()}")
plt.show()
