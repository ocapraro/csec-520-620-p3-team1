"""Rank CloudTrail sessions by their highest-scoring event."""

import argparse
import csv
import math
from pathlib import Path


def read_rows(path, required):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = set(required) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} is missing columns: {', '.join(sorted(missing))}")
        yield from reader


def aggregate(events_path, scores_path):
    event_sessions = {}
    for row in read_rows(events_path, ("eventID", "session_id")):
        event_id, session_id = row["eventID"].strip(), row["session_id"].strip()
        if not event_id or event_id in event_sessions:
            raise ValueError(f"Blank or duplicate eventID in {events_path}: {event_id!r}")
        event_sessions[event_id] = session_id

    best = {}
    seen = set()
    for row in read_rows(scores_path, ("eventID", "score")):
        event_id = row["eventID"].strip()
        session_id = event_sessions.get(event_id)
        if not session_id:
            raise ValueError(f"Scored event has no matching session_id: {event_id!r}")
        if event_id in seen:
            raise ValueError(f"Duplicate scored event: {event_id!r}")
        seen.add(event_id)
        score = float(row["score"])
        if not math.isfinite(score):
            raise ValueError(f"Invalid score for event {event_id!r}")

        previous = best.get(session_id)
        if previous is None or (-score, event_id) < (-previous[0], previous[1]):
            best[session_id] = (score, event_id)

    if not best:
        raise ValueError("The score file contains no events.")
    if len(seen) != len(event_sessions):
        raise ValueError(
            f"{len(event_sessions) - len(seen):,} input events lack scores. "
            "Use the same event CSV that was scored."
        )
    return sorted(best.items(), key=lambda item: (-item[1][0], item[0]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", type=Path, default=Path("data/train.csv"))
    parser.add_argument(
        "--scores", type=Path,
        default=Path("results/event_kmeans/train_event_scores.csv"),
    )
    parser.add_argument(
        "--out", type=Path,
        default=Path("results/event_kmeans/max_event_session_scores.csv"),
    )
    parser.add_argument("--budget", type=float, default=0.01)
    args = parser.parse_args()
    if not 0 < args.budget <= 1:
        parser.error("--budget must be a fraction in (0, 1].")

    try:
        sessions = aggregate(args.events, args.scores)
        cutoff = math.ceil(len(sessions) * args.budget)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow([
                "session_id", "highest_scoring_event_id", "score",
                "rank", "predicted_suspicious",
            ])
            for rank, (session_id, (score, event_id)) in enumerate(sessions, 1):
                writer.writerow([session_id, event_id, score, rank, int(rank <= cutoff)])
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")

    print(f"Ranked {len(sessions):,} sessions and flagged {cutoff:,} ({args.budget:.1%} budget).")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
