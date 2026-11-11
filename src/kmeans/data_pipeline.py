import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
import time
import uuid
import joblib
import numpy as np
import pandas as pd
from .data import save_json, sha256
from .model import train_kmeans

REQUIRED = ['eventID', 'eventTime', 'session_id', 'eventName', 'eventSource',
            'awsRegion', 'userIdentitytype', 'eventType', 'errorCode']
NUMERIC = ['hour_sin', 'hour_cos', 'weekday_sin', 'weekday_cos', 'is_error']
CATEGORICAL = ['eventName', 'eventSource', 'awsRegion', 'userIdentitytype', 'eventType', 'errorCode']


def read_events(path, split):
    """Read only event metadata and chosen current-event fields, always as strings."""
    columns = pd.read_csv(path, nrows=0).columns.tolist()
    missing = set(REQUIRED) - set(columns)
    if missing:
        raise ValueError(f'{split}: missing columns {sorted(missing)}')
    frame = pd.read_csv(path, usecols=REQUIRED, dtype=str, keep_default_na=False)
    if not len(frame):
        raise ValueError(f'{split}: empty file')
    frame['eventID'] = frame.eventID.str.strip()
    if frame.eventID.eq('').any() or frame.eventID.duplicated().any():
        raise ValueError(f'{split}: blank or duplicated eventID; do not silently deduplicate.')
    frame['eventTime'] = pd.to_datetime(frame.eventTime, utc=True, errors='raise')
    if frame.eventTime.isna().any():
        raise ValueError(f'{split}: missing eventTime')
    frame['session_id'] = frame.session_id.str.strip()
    return frame


def audit_pair(train, validation):
    """Audit raw membership without inventing groups or changing the split."""
    def summary(frame):
        return {'rows': len(frame), 'unique_event_ids': int(frame.eventID.nunique()),
                'duplicate_event_ids': int(frame.eventID.duplicated().sum()),
                'time_min': frame.eventTime.min().isoformat(), 'time_max': frame.eventTime.max().isoformat(),
                'missing_session_ids': int(frame.session_id.eq('').sum()),
                'nonempty_session_count': int(frame.loc[frame.session_id.ne(''), 'session_id'].nunique())}
    overlap_ids = set(train.eventID) & set(validation.eventID)
    train_groups = set(train.loc[train.session_id.ne(''), 'session_id'])
    val_groups = set(validation.loc[validation.session_id.ne(''), 'session_id'])
    late_train = train.eventTime.ge(validation.eventTime.min())
    return {'train': summary(train), 'validation': summary(validation),
            'shared_event_ids': len(overlap_ids), 'shared_nonempty_session_ids': len(train_groups & val_groups),
            'strict_chronological_boundary': bool(train.eventTime.max() < validation.eventTime.min()),
            'training_events_at_or_after_validation_start': int(late_train.sum()),
            'training_events_before_validation_start': int((~late_train).sum()),
            'reserved_test': 'Not opened or scored.',
            'session_note': 'Missing IDs are preserved as missing. Agree dependence groups with Oscar before session bootstrap; no row-wise fallback is invented.'}


def normalize(frame, split):
    """Only event-time features; no historical fitting, labels or identifier predictors."""
    out = pd.DataFrame({'event_id': frame.eventID, 'event_time': frame.eventTime,
                        'session_id': frame.session_id, 'split': split}).reset_index(drop=True)
    time_values = frame.eventTime.reset_index(drop=True)
    hours = time_values.dt.hour + time_values.dt.minute / 60 + time_values.dt.second / 3600
    days = time_values.dt.dayofweek
    out['hour_sin'] = np.sin(2*np.pi*hours/24); out['hour_cos'] = np.cos(2*np.pi*hours/24)
    out['weekday_sin'] = np.sin(2*np.pi*days/7); out['weekday_cos'] = np.cos(2*np.pi*days/7)
    out['is_error'] = frame.errorCode.reset_index(drop=True).str.strip().ne('').astype(float)
    for col in CATEGORICAL:
        values = frame[col].reset_index(drop=True).str.strip()
        # Distinguish no recorded error from a missing category in other fields.
        out[col] = values.mask(values.eq(''), 'NO_RECORDED_ERROR' if col == 'errorCode' else 'MISSING')
    return out


def prepare_training(train, validation, audit, policy):
    if audit['shared_event_ids']:
        raise ValueError('Event IDs cross train/validation. Ask Oscar for a corrected export.')
    if audit['shared_nonempty_session_ids']:
        raise ValueError('Nonempty sessions cross train/validation. Ask Oscar to fix group membership.')
    if policy not in ['error', 'exclude_training_at_or_after_validation_start']:
        raise ValueError('Unknown boundary_policy')
    used = train
    if not audit['strict_chronological_boundary']:
        if policy == 'error':
            raise ValueError('Training timestamps overlap validation. Audit saved. Obtain a corrected common chronological split from Oscar; no model was fit. An explicit, team-agreed exclusion policy is documented as an alternative.')
        used = train.loc[train.eventTime.lt(validation.eventTime.min())].copy()
    if not len(used):
        raise ValueError('No training events remain before validation starts.')
    return used


def run(config_path, output_path=None, audit_only=False):
    cfg = json.loads(Path(config_path).read_text())
    if 'test' in cfg or 'test_csv' in cfg:
        raise ValueError('This checkpoint command accepts train and validation only; remove test input.')
    if Path(cfg['train_csv']).resolve() == Path(cfg['validation_csv']).resolve():
        raise ValueError('Train and validation must be different files.')
    output = Path(output_path or Path('results/train_score') /
                  (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:8]))
    if output.exists():
        raise ValueError('Output exists; choose a fresh path.')
    started = time.perf_counter()
    train = read_events(cfg['train_csv'], 'train'); validation = read_events(cfg['validation_csv'], 'validation')
    audit = audit_pair(train, validation)
    audit['dataset_version'] = cfg.get('dataset_version', 'not supplied')
    audit['source_sha256'] = {name: sha256(cfg[name]) for name in ['train_csv', 'validation_csv']}
    audit['source_column_names'] = REQUIRED
    audit['source_note'] = 'Input fields are normalized event values, not a supplied numeric feature matrix; new preprocessing is fit inside the model on training only.'
    output.mkdir(parents=True)
    save_json(output/'input_audit.json', audit); save_json(output/'config_used.json', cfg)
    print(f'Audit saved: {output.resolve()}', flush=True)
    if audit_only:
        print(f"Chronological boundary valid: {audit['strict_chronological_boundary']}; missing train/validation sessions: {audit['train']['missing_session_ids']}/{audit['validation']['missing_session_ids']}")
        return output
    policy = cfg.get('boundary_policy', 'error')
    used = prepare_training(train, validation, audit, policy)
    audit['boundary_policy'] = policy
    audit['training_rows_excluded_by_boundary_policy'] = len(train)-len(used)
    audit['training_rows_eligible'] = len(used)
    save_json(output/'input_audit.json', audit)
    train_ready = normalize(used, 'train'); val_ready = normalize(validation, 'validation')
    model_cfg = {'numeric_features': NUMERIC, 'categorical_features': CATEGORICAL, 'kmeans': cfg['kmeans']}
    seeds = cfg.get('seeds', [42,43,44])
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError('Provide unique, nonempty seeds.')
    (output/'models').mkdir()
    metadata = {}
    for seed in seeds:
        print(f'Training k-means seed {seed}...', flush=True)
        ranker, scores, meta = train_kmeans(train_ready, val_ready, model_cfg, seed)
        pd.DataFrame({'event_id': val_ready.event_id, 'score': scores}).to_csv(output/f'kmeans_seed{seed}_validation.csv', index=False)
        joblib.dump(ranker, output/'models'/f'kmeans_seed{seed}.joblib')
        metadata[str(seed)] = meta
    val_ready[['event_id','event_time','session_id','split']].to_csv(output/'validation_metadata.csv', index=False)
    save_json(output/'training_metadata.json', metadata)
    save_json(output/'feature_contract.json', {'numeric_features': NUMERIC, 'categorical_features': CATEGORICAL,
          'timestamp_encoding': 'UTC hour and weekday sine/cosine; is_error indicates nonempty errorCode',
          'excluded_predictors': ['eventID','session_id','requestID','userIdentityaccountId','userIdentityprincipalId',
                                 'userIdentityarn','userIdentityaccessKeyId','userIdentityuserName','sourceIPAddress','userAgent','errorMessage'],
          'reason': 'Predeclared compact event-only baseline; identifiers/free text/high-cardinality sources are not included. Agree representation with Oscar for model-only comparisons.',
          'labels_used': False, 'test_opened': False})
    audit['elapsed_seconds'] = time.perf_counter()-started
    audit['status'] = 'validation_scores_only_no_detection_metrics'
    save_json(output/'input_audit.json', audit)
    (output/'README_RESULTS.md').write_text('# Training/scoring results\n\nNo labels were used and no detection metrics are claimed. Higher score means greater centroid distance, not confirmed maliciousness.\n\nAll validation events have per-seed score rows. Join by event_id to verified labels/Sigma/IF scores later. Missing session IDs are still blank: agree the grouping policy before bootstrap.\n\nSee input_audit.json for boundary exclusions and training_metadata.json for sample IDs/settings/cost. Exclusion policies and the 4,000-row training cap must be matched or disclosed in other methods. Reserved test was not opened.\n')
    print(f'Training and validation scoring complete: {output.resolve()}')
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='config/oscar_splits.json')
    parser.add_argument('--out')
    parser.add_argument('--audit-only', action='store_true')
    args = parser.parse_args()
    try:
        run(args.config, args.out, args.audit_only)
    except (ValueError, FileNotFoundError, KeyError) as error:
        parser.exit(2, f'Cannot train/score: {error}\n')


if __name__=='__main__': main()
