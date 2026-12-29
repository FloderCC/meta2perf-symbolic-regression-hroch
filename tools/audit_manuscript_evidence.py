"""Read-only independent arithmetic checks for the manuscript's collected evidence."""
from pathlib import Path
from decimal import Decimal, localcontext
import argparse
import json
import math
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[1]
O = ROOT / 'src/outputs'
GROUPED = O / 'grouped_cv/job2_revision/derived_evaluations/outer_training_mean_fallback_v1'
JOB1 = O / 'mcc_all/job1_revision/results'
CODES = O / 'codes/descriptor_robustness_revision/results'
LEAK = O / 'leakage/train_only_revision/results'
RANK = O / 'ranking/revision/results'
PARETO = O / 'pareto/operon_array_layout_v1/results'


def require_close(actual, expected, context, tolerance=2e-10):
    if np.isscalar(actual) and pd.isna(actual) and pd.isna(expected):
        return
    a, e = Decimal(str(actual)), Decimal(str(expected))
    if not (a.is_finite() and e.is_finite()):
        raise AssertionError((context, actual, expected))
    if abs(a - e) > Decimal(str(tolerance)) * max(Decimal(1), abs(e)):
        raise AssertionError((context, actual, expected))


def regression(y, pred):
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    assert len(y) > 1 and np.isfinite(y).all() and np.isfinite(pred).all()
    err = np.abs(y - pred)
    d = np.abs(y) + np.abs(pred)
    smape = np.mean(np.divide(err, d, out=np.zeros_like(d), where=d > 0) * 2)
    var = np.sum((y - y.mean()) ** 2)
    scale = max(float(np.max(err)), 1.0)
    # Scale the SSE before squaring, then use an arbitrary-exponent decimal
    # to recover R2 even for the finite DEAP extrapolation beyond binary64.
    normalized_sse = float(np.sum((err / scale) ** 2))
    with localcontext() as ctx:
        ctx.prec = 40
        sse = Decimal(str(normalized_sse)) * Decimal(str(scale)) ** 2
        r2 = Decimal(1) - sse / Decimal(str(var)) if var else Decimal(int(sse == 0))
    return {'R2': r2, 'MAE': float(err.mean()), 'sMAPE': float(smape), 'rows': len(y)}


def pooled_regression(frame, records, keys, label):
    groups = {k if isinstance(k, tuple) else (k,): v for k, v in frame.groupby(keys, sort=False)}
    count = 0
    for row in records.itertuples(index=False):
        key = tuple(getattr(row, k) for k in keys)
        subset = groups[key]
        if getattr(row, 'optimistic_finite_only', False):
            subset = subset.loc[~subset.fallback_used]
        values = regression(subset.y_true, subset[getattr(row, 'prediction')])
        for field, value in values.items():
            require_close(value, getattr(row, field), (label, key, row.prediction, field))
        count += 1
    return count


def audit():
    result = {}
    grouped = pd.read_csv(GROUPED / 'oof_predictions.csv')
    result['job2_pooled_metric_records'] = sum(pooled_regression(grouped,
        pd.read_csv(GROUPED / file, dtype={'R2': str}).query('scope == "pooled"'),
        ['population', 'method', 'descriptor'], file)
        for file in ('metrics_primary_fallback.csv', 'metrics_secondary_finite_only_optimistic.csv'))
    # Cross-check actual per-task regret from the selected winners, rather
    # than reproducing the ranking-summary implementation.
    ranked = grouped.copy()
    is_h = ranked.method.eq('HROCH')
    ranked.loc[is_h, 'method'] = ranked.loc[is_h, 'method'] + '_' + ranked.loc[is_h, 'descriptor']
    keys = ['population', 'method', 'dataset', 'size', 'seed']
    winners = ranked.sort_values(['y_pred', 'classifier'], ascending=[False, True]).drop_duplicates(keys)
    best = ranked.groupby(keys).y_true.max().rename('best_actual')
    winners = winners.set_index(keys).join(best)
    tasks = pd.read_csv(RANK / 'per_task.csv')
    recorded = tasks.query('protocol == "grouped_5fold" and prediction == "clipped"').set_index(keys)
    joined = winners.join(recorded[['chosen_classifier', 'top1_regret']], how='left', validate='one_to_one')
    assert joined.classifier.eq(joined.chosen_classifier).all()
    np.testing.assert_allclose(joined.best_actual - joined.y_true, joined.top1_regret, rtol=0, atol=1e-12)
    result['job2_ranked_tasks_recomputed'] = len(joined)
    # Summary means and medians for every published candidate cohort.
    summary = pd.read_csv(RANK / 'summary.csv')
    rank_groups = dict(tuple(tasks.groupby(['protocol', 'population', 'method', 'prediction'])))
    for row in summary.itertuples(index=False):
        subset = rank_groups[(row.protocol, row.population, row.method, row.prediction)]
        if row.candidate_subset == 'complete_16':
            subset = subset.loc[subset.n_candidates.eq(16)]
        values = subset[row.metric].dropna()
        assert len(values) == row.finite_tasks and len(subset) == row.tasks
        require_close(values.mean(), row.mean, ('rank mean', row))
        require_close(values.median(), row.median, ('rank median', row))
    result['ranking_summary_records'] = len(summary)
    del grouped, ranked, winners, joined, recorded, tasks, rank_groups, summary

    j1 = pd.read_csv(JOB1 / 'metrics.csv', dtype={'R2': str})
    nonpos = pd.read_csv(JOB1 / 'nonpositive_diagnostics.csv')
    result['job1_pooled_metric_records'] = 0
    result['job1_nonpositive_records'] = 0
    for eval_name in ('rowwise', 'lodo'):
        p = pd.read_csv(JOB1 / f'{eval_name}_predictions.csv')
        if eval_name == 'rowwise':
            p = p.loc[p.split.eq('test')]
        m = j1.loc[j1.scope.eq('pooled') & j1.evaluation.eq(eval_name)]
        result['job1_pooled_metric_records'] += pooled_regression(p, m, ['method'], eval_name)
        by_method = dict(tuple(p.loc[p.y_true.le(0)].groupby('method')))
        for row in nonpos.loc[nonpos.evaluation.eq(eval_name) & nonpos.outer_fold.eq('pooled')].itertuples(index=False):
            subset = by_method[row.method]
            assert len(subset) == row.nonpositive_rows and int(subset.fallback_used.sum()) == row.fallback_rows
            require_close((subset.y_true - subset[row.prediction]).abs().mean(), row.nonpositive_MAE, ('nonpositive MAE', row))
            require_close(subset[row.prediction].le(.1).mean(), row.nonpositive_share_predicted_le_0_1, ('nonpositive warning', row))
            result['job1_nonpositive_records'] += 1
        del p, by_method

    # All descriptor variants, including both raw and clipped scores. Read a
    # 1.27 GB prediction artifact in chunks, retaining only sufficient statistics.
    keys = ['population', 'method', 'variant']
    totals = []
    for chunk in pd.read_csv(CODES / 'test_predictions.csv', usecols=keys +
            ['y_true', 'y_pred', 'y_pred_raw', 'fallback_used'], chunksize=200_000):
        assert not chunk.fallback_used.any()
        y = chunk.y_true.to_numpy()
        chunk['y2'] = y*y
        stats = ['y_true', 'y2']
        for pred in ('y_pred', 'y_pred_raw'):
            diff = (chunk[pred] - y).abs().to_numpy()
            denom = np.abs(y) + chunk[pred].abs().to_numpy()
            chunk[pred + '_ae'] = diff
            chunk[pred + '_se'] = diff**2
            chunk[pred + '_smape'] = np.divide(2*diff, denom, out=np.zeros_like(diff), where=denom>0)
            stats += [pred + '_ae', pred + '_se', pred + '_smape']
        g = chunk.groupby(keys, sort=False)
        totals.append(g[stats].sum().join(g.size().rename('n')))
    totals = pd.concat(totals).groupby(level=[0,1,2], sort=False).sum()
    m = pd.read_csv(CODES / 'metrics.csv', dtype={'R2': str})
    for row in m.itertuples(index=False):
        a = totals.loc[(row.population,row.method,row.variant)]
        pred = row.prediction
        n = a.n
        values = {'R2': 1-a[pred+'_se']/(a.y2-a.y_true**2/n),
                  'MAE': a[pred+'_ae']/n, 'sMAPE': a[pred+'_smape']/n, 'rows': int(n)}
        for field, value in values.items():
            require_close(value, getattr(row, field), ('descriptor', row.population, row.method, row.variant, pred, field))
    result['descriptor_pooled_metric_records'] = len(m)
    result['descriptor_prediction_rows'] = int(totals.n.sum())
    del totals, m

    mcc = pd.read_csv(LEAK / 'preprocessing_mcc.csv')
    sums = pd.read_csv(LEAK / 'preprocessing_summary.csv')
    for row in sums.itertuples(index=False):
        p = mcc if row.scope == 'pooled' else mcc.loc[mcc[row.scope].eq(row.label)]
        y, z = p[row.reference], p.mcc_train_only
        delta = z-y
        values = {'rows': len(p), 'Pearson': pearsonr(y,z).statistic, 'Spearman': spearmanr(y,z).statistic,
                  'mean_absolute_change': delta.abs().mean(), 'mean_change': delta.mean(),
                  'share_sign_changed': np.mean(np.sign(y)!=np.sign(z)),
                  'share_positive_status_changed': np.mean((y>0)!=(z>0))}
        for field,value in values.items():
            require_close(value, getattr(row,field), ('leakage',row.scope,row.label,row.reference,field))
    result['leakage_paired_summary_records'] = len(sums)
    fp = pd.read_csv(LEAK / 'frozen_predictors.csv')
    fm = pd.read_csv(LEAK / 'frozen_predictor_metrics.csv', dtype={'R2': str})
    n = 0
    for row in fm.loc[fm.primary_heldout_meta_rows & ~fm.optimistic_finite_only].itertuples(index=False):
        p = fp.loc[fp.method.eq(row.method) & fp.descriptor_source.eq(row.descriptor_source) & fp.historical_meta_split.eq(row.historical_meta_split)]
        assert p.input_valid.all() and len(p) == row.requested_rows
        vals = regression(p[row.target], p[row.prediction])
        for field,value in vals.items():
            require_close(value, getattr(row,field), ('frozen',row.method,row.descriptor_source,row.target,row.prediction,field))
        n += 1
    result['frozen_predictor_primary_records'] = n

    p = pd.read_csv(PARETO / 'oof_predictions.csv', usecols=['population','search_seed','complexity_budget','y_true','y_pred','y_pred_raw','fallback_used'])
    m = pd.read_csv(PARETO / 'error_complexity.csv', dtype={'R2': str})
    result['pareto_pooled_metric_records'] = pooled_regression(p, m, ['population','search_seed','complexity_budget'], 'pareto')
    return {'ok': True, 'training': False, 'checks': result}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Preserve the previous audit record; select a new output.')
    result = audit()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(result, indent=2))
