"""Evaluate one score and adjudicated label per validation session."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from .session_bootstrap import grouped_bootstrap
from .session_kmeans import load_events
from .session_metrics import metric_values, ranked_indices, tie_keys


def read_unique(path, identifier):
    frame = pd.read_csv(path, dtype={identifier: str}, keep_default_na=False)
    frame[identifier] = frame[identifier].str.strip()
    if frame[identifier].eq("").any() or frame[identifier].duplicated().any():
        raise ValueError(f"Blank or duplicate {identifier} in {path}")
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="checkpoint_sessions.json")
    parser.add_argument("--out", type=Path, default=Path("results/session_evaluation"))
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    if args.out.exists():
        parser.error("Choose a fresh --out directory.")
    sessions = read_unique(cfg["sessions"], "session_id").sort_values("session_id").reset_index(drop=True)
    labels = read_unique(cfg["labels"], "session_id")
    if sessions.empty:
        raise ValueError("Empty validation session export")
    allowed = {"SUSPICIOUS": 1, "BENIGN": 0, "BENIGN_NOVEL": 0}
    text = labels["label"].str.strip().str.upper()
    mapped = text.map(allowed)
    numeric = pd.to_numeric(labels["label"], errors="coerce")
    labels["label"] = mapped.fillna(numeric)
    if "benign_novel" in labels:
        labels["benign_novel"] = pd.to_numeric(labels["benign_novel"].replace("", np.nan), errors="raise")
    else:
        labels["benign_novel"] = text.map({"BENIGN": 0, "BENIGN_NOVEL": 1, "SUSPICIOUS": 0})
    if not labels.benign_novel.dropna().isin([0, 1]).all():
        raise ValueError("benign_novel must be 0, 1, or blank")
    if (labels.benign_novel.eq(1) & ~labels.label.eq(0)).any():
        raise ValueError("benign_novel=1 requires a benign label")
    if not labels.label_status.isin(["verified", "unresolved", "unlabeled"]).all():
        raise ValueError("label_status must be verified, unresolved, or unlabeled")
    verified = labels.label_status.eq("verified")
    if not labels.loc[verified, "label"].isin([0, 1]).all():
        raise ValueError("Verified rows need SUSPICIOUS, BENIGN, BENIGN_NOVEL, 0, or 1.")
    validation_labels = labels[labels.session_id.isin(sessions.session_id)]
    evaluation = sessions[["session_id"]].merge(
        validation_labels.loc[validation_labels.label_status.eq("verified"), ["session_id", "label", "benign_novel"]],
        on="session_id", how="inner", validate="one_to_one",
    )
    if evaluation.empty:
        raise ValueError("No verified labels match validation sessions. Check the labeled split.")
    # Reuse the existing ranking/bootstrap implementation with session IDs as ranking keys.
    evaluation["event_id"] = evaluation.session_id
    evaluation["label"] = evaluation.label.astype(int)
    budgets = cfg.get("budgets", [.005, .01])
    if not budgets or any(not 0 < b <= 1 for b in budgets):
        raise ValueError("Review budgets must be fractions in (0,1]")
    full_scores, score_map, policies = {}, {}, {}
    for entry in cfg["scores"]:
        name = entry["model"]
        if name in full_scores:
            raise ValueError("Duplicate model name")
        score_column = entry.get("score_column", "score")
        if entry.get("unit", "session") == "event":
            events = load_events(cfg["validation_events"])
            if set(events.session_id) != set(sessions.session_id):
                raise ValueError("Validation event/session exports have different sessions")
            scored = read_unique(entry["path"], "event_id")
            scored[score_column] = pd.to_numeric(scored[score_column], errors="raise")
            event_scores = events[["eventID", "session_id"]].merge(
                scored[["event_id", score_column]], left_on="eventID", right_on="event_id",
                how="left", validate="one_to_one",
            )
            if not np.isfinite(event_scores[score_column]).all():
                raise ValueError(f"{name} has missing or nonfinite validation event scores")
            if not entry.get("higher_is_suspicious", True):
                event_scores[score_column] *= -1
            scored = event_scores.groupby("session_id", as_index=False)[score_column].max()
            policies[name] = "maximum suspiciousness-oriented event score in session"
        else:
            scored = read_unique(entry["path"], "session_id")
            scored[score_column] = pd.to_numeric(scored[score_column], errors="raise")
            if not entry.get("higher_is_suspicious", True):
                scored[score_column] *= -1
            policies[name] = "provided session score"
        if set(scored.session_id) != set(sessions.session_id):
            raise ValueError(f"{name} needs exactly the validation session IDs")
        series = scored.set_index("session_id")[score_column]
        values = series.reindex(sessions.session_id).to_numpy(float)
        if not np.isfinite(values).all():
            raise ValueError(f"{name} contains nonfinite scores")
        full_scores[name] = values
        score_map[name] = series.reindex(evaluation.session_id).to_numpy(float)
    if not full_scores:
        raise ValueError("Configure at least one model score export")
    points = {
        name: metric_values(evaluation.label, values, evaluation.session_id,
                            evaluation.benign_novel, budgets)
        for name, values in score_map.items()
    }
    if len(evaluation) < 2:
        intervals = {"models": {}, "status": "unavailable with fewer than two verified sessions"}
    else:
        intervals = grouped_bootstrap(evaluation, score_map, budgets,
                                      cfg.get("bootstrap_repeats", 2000), 42)
    rows, queues, thresholds = [], [], {}
    for name, values in full_scores.items():
        order = ranked_indices(values, sessions.session_id)
        thresholds[name] = []
        for budget in budgets:
            k = math.ceil(len(sessions) * budget)
            selected = sessions.iloc[order[:k]][["session_id"]].copy()
            selected["model"], selected["budget"] = name, budget
            selected["score"] = values[order[:k]]
            queues.append(selected)
            cut = order[k - 1]
            thresholds[name].append({
                "budget": budget, "k": k, "population_sessions": len(sessions),
                "score_cutoff": float(values[cut]),
                "tie_hash_cutoff": str(tie_keys(sessions.session_id)[cut]),
                "selection_rule": "score descending, sha256(42:session_id) ascending",
                "score_policy": policies[name],
            })
            tag = f"{100 * budget:g}pct"
            row = {"model": name, "budget": budget,
                   "verified_validation_sessions": len(evaluation),
                   "k_verified_subset": math.ceil(len(evaluation) * budget),
                   "k_full_validation": k, "scope": "verified_validation_session_subset"}
            for label, key in [("precision_at_k", f"precision_at_{tag}"),
                               ("recall_at_k", f"recall_at_{tag}"),
                               ("pr_auc", "pr_auc_trapezoidal"),
                               ("benign_novel_share", f"benign_novel_share_at_{tag}")]:
                row[label] = points[name][key]
                ci = intervals["models"].get(name, {}).get(key, {})
                row[label + "_ci_low"], row[label + "_ci_high"] = ci.get("low"), ci.get("high")
            rows.append(row)
    args.out.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(args.out / "comparison.csv", index=False)
    pd.concat(queues).to_csv(args.out / "review_queues.csv", index=False)
    evaluation.to_csv(args.out / "verified_validation_sessions.csv", index=False)
    outputs = {"metrics.json": points, "bootstrap_95ci.json": intervals,
               "validation_thresholds.json": thresholds, "config_used.json": cfg,
               "label_audit.json": {
                   "provided_label_rows": len(labels), "validation_label_rows": len(validation_labels),
                   "labels_outside_validation": len(labels) - len(validation_labels),
                   "verified_validation_sessions": len(evaluation),
                   "verified_suspicious": int(evaluation.label.sum()),
                   "verified_benign": int(evaluation.label.eq(0).sum()),
                   "metric_scope": "verified validation sessions; document sampling bias",
               }}
    for filename, value in outputs.items():
        (args.out / filename).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    print(f"Evaluated {len(evaluation)} verified validation sessions. Saved to {args.out.resolve()}")


if __name__ == "__main__":
    main()
