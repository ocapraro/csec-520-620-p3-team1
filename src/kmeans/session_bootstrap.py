"""Paired session bootstrap: repeated groups retain multiplicity; no row bootstrap."""
import numpy as np
from .session_metrics import metric_values


def grouped_bootstrap(frame, score_map, budgets, repeats=2000, seed=42):
    if repeats < 20:
        raise ValueError('Use at least 20 resamples (2000 recommended for checkpoint).')
    groups = frame.session_id.to_numpy()
    unique = np.unique(groups)
    if len(unique) < 2:
        raise ValueError('At least two independent groups needed; CI cannot be estimated.')
    indices = [np.flatnonzero(groups == g) for g in unique]
    rng = np.random.default_rng(seed)
    samples = {name: {} for name in score_map}
    differences = {name: {} for name in score_map if name != 'sigma'} if 'sigma' in score_map else {}
    for _ in range(repeats):
        # Same groups for all methods: paired comparisons.
        ix = np.concatenate([indices[i] for i in rng.integers(len(unique), size=len(unique))])
        f = frame.iloc[ix]
        current = {}
        for name, scores in score_map.items():
            values = metric_values(f.label, scores[ix], f.event_id, f.benign_novel, budgets, seed)
            current[name] = values
            for key, value in values.items():
                samples[name].setdefault(key, []).append(value)
        for name in differences:
            for key in current[name]:
                a, b = current[name][key], current['sigma'][key]
                differences[name].setdefault(key, []).append(a - b if a is not None and b is not None else None)
    def summarize(values):
        valid = np.array([x for x in values if x is not None], float)
        return {'low': float(np.quantile(valid, .025)) if len(valid) >= 20 else None,
                'high': float(np.quantile(valid, .975)) if len(valid) >= 20 else None,
                'valid_resamples': len(valid), 'undefined_resamples': repeats - len(valid)}
    return {'method': 'session_cluster_percentile', 'groups': len(unique), 'repeats': repeats, 'seed': seed,
            'warning': 'Few groups: intervals may be unstable.' if len(unique) < 30 else None,
            'models': {n: {k: summarize(v) for k, v in vals.items()} for n, vals in samples.items()},
            'paired_differences_vs_sigma': {n: {k: summarize(v) for k, v in vals.items()} for n, vals in differences.items()}}
