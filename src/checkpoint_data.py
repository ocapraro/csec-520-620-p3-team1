"""Strict event-ID contracts. Unknown labels are never converted to benign."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd



def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path):
    return pd.read_csv(path, dtype={'event_id': 'string', 'session_id': 'string'})


def require(frame, columns, name):
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(f'{name}: missing columns {sorted(missing)}')


def unique_ids(frame, name):
    require(frame, ['event_id'], name)
    if frame.event_id.isna().any() or frame.event_id.str.strip().eq('').any():
        raise ValueError(f'{name}: blank event_id')
    if frame.event_id.duplicated().any():
        raise ValueError(f'{name}: duplicate event_id; adjudicate labels before export')


def load_validation(events_path, labels_path):
    events, labels = read_csv(events_path), read_csv(labels_path)
    unique_ids(events, 'events')
    unique_ids(labels, 'labels')
    require(events, ['event_time', 'session_id', 'split'], 'events')
    if events.empty or not events['split'].eq('validation').fillna(False).all():
        raise ValueError('Provide a nonempty validation-only event export.')
    if set(events.columns) & {'label', 'label_status', 'benign_novel'}:
        raise ValueError('Put ground-truth fields in the labels file.')
    require(labels, ['label', 'label_status'], 'labels')
    if set(labels.event_id) - set(events.event_id):
        raise ValueError('Labels contain IDs outside validation. Export validation labels only.')
    events['event_time'] = pd.to_datetime(events.event_time, utc=True, errors='raise')
    if events.event_time.isna().any():
        raise ValueError('Missing validation event timestamp.')
    events['session_id'] = events.session_id.str.strip().replace('', pd.NA)
    labels['label'] = pd.to_numeric(labels.label, errors='raise')
    if 'benign_novel' not in labels:
        labels['benign_novel'] = np.nan
    labels['benign_novel'] = pd.to_numeric(labels.benign_novel, errors='raise')
    if not labels.label.dropna().isin([0, 1]).all():
        raise ValueError('Labels must be 0, 1, or blank.')
    if not labels.benign_novel.dropna().isin([0, 1]).all():
        raise ValueError('benign_novel must be 0, 1, or blank.')
    if not labels.label_status.isin(['verified', 'unresolved', 'unlabeled']).all():
        raise ValueError('Unknown label_status.')
    if labels.loc[labels.label_status.eq('verified'), 'label'].isna().any():
        raise ValueError('Verified labels require a numeric class.')
    if (labels.benign_novel.eq(1) & ~labels.label.eq(0)).any():
        raise ValueError('benign_novel=1 requires label=0.')
    joined = events.merge(
        labels[['event_id', 'label', 'label_status', 'benign_novel']],
        on='event_id', how='left', validate='one_to_one',
    )
    joined['label_status'] = joined.label_status.fillna('unlabeled')
    return joined.sort_values('event_id').reset_index(drop=True)


def align_scores(frame, validation, score_column='score', higher=True):
    unique_ids(frame, 'scores'); require(frame, [score_column], 'scores')
    if set(frame.event_id) != set(validation.event_id):
        raise ValueError('Scores must cover exactly all checkpoint validation event IDs. Do not silently intersect.')
    values = pd.to_numeric(frame.set_index('event_id')[score_column], errors='raise').reindex(validation.event_id).to_numpy(float)
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite/missing score')
    return values if higher else -values
