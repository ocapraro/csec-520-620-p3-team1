import numpy as np
import pandas as pd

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

