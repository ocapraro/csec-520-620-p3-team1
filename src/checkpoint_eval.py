"""Evaluate model score exports on shared verified validation records."""
import argparse
import json
import math
from pathlib import Path
import time
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve
from .bootstrap import grouped_bootstrap
from .checkpoint_data import load_validation, align_scores, read_csv, save_json, sha256
from .metrics import metric_values, ranked_indices, tie_keys, classified_metrics


def plot_results(frame, score_map, summary, output, demo):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    title = 'SYNTHETIC DEMO — ' if demo else ''
    fig, ax = plt.subplots(figsize=(8, 5))
    if frame.label.nunique() == 2:
        for name, scores in score_map.items():
            p, r, _ = precision_recall_curve(frame.label.astype(int), scores)
            ax.step(r, p, where='post', label=name)
        ax.axhline(frame.label.mean(), color='gray', linestyle='--', label='Subset prevalence')
        ax.legend(fontsize=7)
    ax.set(xlabel='Recall', ylabel='Precision', title=title + 'PR curves: verified validation subset', xlim=(0, 1), ylim=(0, 1.05))
    fig.tight_layout(); fig.savefig(output / 'pr_curves.png', dpi=160); plt.close(fig)
    for column in ['precision_at_k', 'recall_at_k']:
        pivot = summary.pivot(index='model', columns='budget', values=column)
        ax = pivot.plot.bar(figsize=(9, 5), ylim=(0, 1.05), rot=40)
        ax.set(ylabel=column, title=title + 'Verified validation subset')
        ax.figure.tight_layout(); ax.figure.savefig(output / f'{column}.png', dpi=160); plt.close(ax.figure)


def run(config_path, out):
    started = time.perf_counter()
    cfg = json.loads(Path(config_path).read_text())
    output = Path(out)
    if output.exists():
        raise ValueError('Output directory already exists. Choose a new --out to preserve previous evidence.')
    budgets = cfg.get('budgets', [.005, .01])
    if budgets != [.005, .01]:
        raise ValueError('Checkpoint requires budgets [0.005, 0.01].')
    if not cfg.get('dataset_version') or not cfg.get('label_sampling_description'):
        raise ValueError('Set dataset_version and label_sampling_description.')
    if any('REPLACE' in cfg[k] for k in ['dataset_version', 'label_sampling_description']):
        raise ValueError('Replace dataset_version and label_sampling_description placeholders in the config.')
    val = load_validation(cfg['events'], cfg['labels'])
    verified = val.label_status.eq('verified').to_numpy()
    evaluation = val.loc[verified].reset_index(drop=True)
    if evaluation.empty:
        raise ValueError('No verified validation labels.')

    scores_full = {}
    input_paths = [str(config_path), cfg['events'], cfg['labels']]
    for item in cfg['scores']:
        name = item['model']
        if name in scores_full or not name:
            raise ValueError('Model names must be nonempty and unique.')
        higher = item.get('higher_is_suspicious', True)
        if not isinstance(higher, bool):
            raise ValueError('higher_is_suspicious must be a JSON boolean.')
        scores_full[name] = align_scores(
            read_csv(item['path']), val, item.get('score_column', 'score'), higher
        )
        input_paths.append(item['path'])
    if not scores_full:
        raise ValueError('Configure at least one score export.')
    score_map = {name: scores[verified] for name, scores in scores_full.items()}
    points = {
        name: metric_values(evaluation.label, scores, evaluation.event_id,
                            evaluation.benign_novel, budgets)
        for name, scores in score_map.items()
    }
    if evaluation.session_id.isna().any() or evaluation.session_id.nunique() < 2:
        bootstrap = {
            'status': 'unavailable',
            'reason': 'Verified records need complete, agreed dependence groups and at least two groups.',
            'models': {},
        }
    else:
        bootstrap = grouped_bootstrap(
            evaluation, score_map, budgets,
            cfg.get('bootstrap_repeats', 2000), cfg.get('bootstrap_seed', 42),
        )
    output.mkdir(parents=True)
    save_json(output / 'config_used.json', cfg)
    save_json(output / 'bootstrap_95ci.json', bootstrap)
    save_json(output / 'metrics.json', points)
    score_rows, top_rows, threshold_records, classification, rows = [], [], {}, {}, []
    for name, full_scores in scores_full.items():
        score_rows.append(pd.DataFrame({'event_id': val.event_id, 'model': name, 'score': full_scores}))
        threshold_records[name] = []
        classification[name] = {}
        subset_scores = score_map[name]
        for budget in budgets:
            tag = f'{100 * budget:g}pct'
            full_k = math.ceil(len(val) * budget)
            full_order = ranked_indices(full_scores, val.event_id)
            cut = full_order[full_k - 1]
            cutoff = {'budget': budget, 'validation_population_n': len(val), 'k': full_k,
                      'score_cutoff': float(full_scores[cut]), 'tie_hash_cutoff': str(tie_keys(val.event_id)[cut]),
                      'tie_seed': 42, 'selection_rule': 'score > cutoff OR (score == cutoff AND sha256(42:event_id) <= tie_hash_cutoff)',
                      'boundary_tie_size': int((full_scores == full_scores[cut]).sum()),
                      'scope': 'all validation events; no test application in checkpoint'}
            threshold_records[name].append(cutoff)
            for scope, pop, values in [('full_validation', val, full_scores), ('verified_subset', evaluation, subset_scores)]:
                k = math.ceil(len(pop) * budget)
                order = ranked_indices(values, pop.event_id)
                alerts = pop.iloc[order[:k]][['event_id', 'session_id', 'event_time', 'label', 'label_status', 'benign_novel']].copy()
                alerts['score'] = values[order[:k]]; alerts['model'] = name
                alerts['budget'] = budget; alerts['scope'] = scope
                top_rows.append(alerts)
            k = math.ceil(len(evaluation) * budget)
            pred = np.zeros(len(evaluation), int)
            pred[ranked_indices(subset_scores, evaluation.event_id)[:k]] = 1
            classification[name][tag] = classified_metrics(evaluation.label.astype(int), pred)
            row = {'model': name, 'budget': budget, 'k': k, 'n_verified_validation': len(evaluation),
                   'suspicious_support': int(evaluation.label.sum()), 'scope': 'verified_validation_subset',
                   'dataset_version': cfg['dataset_version'], 'is_synthetic_demo': cfg.get('is_synthetic_demo', False),
                   'pr_auc_trapezoidal': points[name]['pr_auc_trapezoidal'], 'average_precision': points[name]['average_precision'],
                   'false_positive_rate': classification[name][tag]['false_positive_rate']}
            for short, key in [('precision_at_k', f'precision_at_{tag}'), ('recall_at_k', f'recall_at_{tag}'), ('benign_novel_share', f'benign_novel_share_at_{tag}'), ('pr_auc_trapezoidal', 'pr_auc_trapezoidal')]:
                row[short] = points[name][key]
                ci = bootstrap['models'].get(name, {}).get(key, {})
                row[f'{short}_ci_low'] = ci.get('low'); row[f'{short}_ci_high'] = ci.get('high')
                row[f'{short}_ci_valid'] = ci.get('valid_resamples')
            rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(output / 'comparison.csv', index=False)
    table_columns = ['model', 'budget', 'k', 'precision_at_k', 'recall_at_k', 'pr_auc_trapezoidal', 'benign_novel_share']
    table = ['| ' + ' | '.join(table_columns) + ' |', '| ' + ' | '.join(['---'] * len(table_columns)) + ' |']
    for _, row in summary.iterrows():
        table.append('| ' + ' | '.join('undefined' if pd.isna(row[c]) else (f'{row[c]:.4f}' if isinstance(row[c], float) else str(row[c])) for c in table_columns) + ' |')
    (output / 'comparison.md').write_text('\n'.join(table) + '\n')
    pd.concat(score_rows).to_csv(output / 'all_validation_scores.csv', index=False)
    pd.concat(top_rows).to_csv(output / 'top_alerts.csv', index=False)
    save_json(output / 'validation_operating_points.json', threshold_records)
    save_json(output / 'classification_metrics.json', classification)
    plot_results(evaluation, score_map, summary, output, cfg.get('is_synthetic_demo', False))
    audit = {
        'dataset_version': cfg['dataset_version'],
        'validation_events': len(val),
        'verified_validation_events': len(evaluation),
        'verified_suspicious_events': int(evaluation.label.sum()),
        'verified_benign_events': int(evaluation.label.eq(0).sum()),
        'verified_validation_groups': int(evaluation.session_id.nunique()),
        'verified_records_missing_group': int(evaluation.session_id.isna().sum()),
        'label_sampling_description': cfg['label_sampling_description'],
        'metric_scope': 'common verified validation subset',
        'input_sha256': {p: sha256(p) for p in input_paths},
        'elapsed_seconds': time.perf_counter() - started,
    }
    save_json(output / 'audit.json', audit)
    print(f'Saved checkpoint evaluation to {output.resolve()}')
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--out', help='Optional fresh output folder; default is a new timestamped results/runs folder.')
    args = parser.parse_args()
    if args.out is None:
        from datetime import datetime, timezone
        import uuid
        args.out = str(Path('results/runs') / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid.uuid4().hex[:8]))
    try:
        run(args.config, args.out)
    except (ValueError, FileNotFoundError, KeyError) as error:
        parser.exit(2, f'Cannot run checkpoint: {error}\n')


if __name__ == '__main__':
    main()
