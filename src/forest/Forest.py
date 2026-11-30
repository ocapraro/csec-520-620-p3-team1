from sklearn.ensemble import IsolationForest
import numpy as np

class Forest:
  def __init__(self, data, n_estimators=100, contamination:float|str=0.01, sample_size=256) -> None:
    self.n_estimators = n_estimators  # Number of trees
    self.contamination = contamination  # Expected proportion of anomalies
    self.sample_size = sample_size  # Number of samples used to train each tree
    self.data = data

  def train(self, features):
    self.iso_forest = IsolationForest(
      n_estimators=self.n_estimators,
      contamination=self.contamination,
      max_samples=self.sample_size,
      random_state=42
    )
    self.iso_forest.fit(features)

    self.data = self.data.loc[features.index].copy()
    self.data['anomaly_score'] = self.iso_forest.decision_function(features)
    self.data['anomaly'] = np.where(self.data['anomaly_score'] < 0, -1, 1)

    print(self.data['anomaly'].value_counts().rename(index={1: "Not flagged", -1: "Flagged"}))

  def visualize(self):
    import matplotlib.pyplot as plt

    normal = self.data[self.data['anomaly'] == 1]
    anomalies = self.data[self.data['anomaly'] == -1]
    fig, ax = plt.subplots()
    ax.scatter(normal.index, normal['anomaly_score'], s=6, alpha=0.3,
               label=f"Not flagged ({len(normal):,})", rasterized=True)
    ax.scatter(anomalies.index, anomalies['anomaly_score'], s=12,
               color="red", label=f"Flagged ({len(anomalies):,})")
    ax.axhline(0, color="black", linestyle="--", label="Decision threshold")
    ax.set_xlabel("Instance")
    ax.set_ylabel("Decision score (lower = more unusual)")
    ax.set_title(f"Isolation Forest — contamination={self.contamination}")
    ax.legend()
    fig.tight_layout()
    plt.show()
