"""Ranking metrics with explicit ties, candidate coverage and dataset resampling."""
from __future__ import annotations

import math
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from tools.evaluate_job2_fallback import safe_metric_values


def correlation(a,b):
    a,b=np.asarray(a,dtype=float),np.asarray(b,dtype=float)
    da,db=a-a.mean(),b-b.mean()
    denominator=np.linalg.norm(da)*np.linalg.norm(db)
    return float(np.dot(da,db)/denominator) if denominator>0 else np.nan


def selection_metrics(y,scores,classifiers):
    """Predicted ties break by classifier label only, never by held-out outcome."""
    from scipy.stats import kendalltau
    y,scores=np.asarray(y,dtype=float),np.asarray(scores,dtype=float)
    labels=np.asarray(classifiers,dtype=str)
    if not len(y) or len(set(labels))!=len(y) or not np.isfinite(y).all() or not np.isfinite(scores).all():
        raise ValueError("Ranking requires distinct classifier identities and finite complete values")
    order=np.lexsort((labels,-scores))
    best=y.max()
    return dict(Spearman=correlation(rankdata(y),rankdata(scores)),
        Kendall=float(kendalltau(y,scores,variant="b").statistic) if len(y)>1 else np.nan,
        top1_regret=float(best-y[order[0]]),top3_hit=float(np.any(y[order[:min(3,len(y))]]==best)),
        chosen_classifier=str(labels[order[0]]),best_actual_mcc=float(best),chosen_actual_mcc=float(y[order[0]]),
        top_score_ties=int(np.sum(scores==scores.max())),n_candidates=len(y))


def expected_random(y):
    y=np.asarray(y,dtype=float)
    n,k=len(y),min(3,len(y))
    best=int(np.sum(y==y.max()))
    chance=1.0-(math.comb(n-best,k)/math.comb(n,k) if n-best>=k else 0.0)
    return dict(Spearman=0.0 if np.ptp(y)>0 else np.nan,Kendall=0.0 if np.ptp(y)>0 else np.nan,
        top1_regret=float(y.max()-y.mean()),top3_hit=chance,chosen_classifier="expected_uniform_choice",
        best_actual_mcc=float(y.max()),chosen_actual_mcc=float(y.mean()),top_score_ties=0,n_candidates=n)


def cluster_intervals(values,datasets,replicates=1000):
    """Exact task-weighted mean/median after resampling entire datasets."""
    values=np.asarray(values,dtype=float)
    datasets=np.asarray(datasets,dtype=str)
    names,inverse=np.unique(datasets,return_inverse=True)
    finite=np.isfinite(values)
    if not finite.any():
        return dict(mean=np.nan,median=np.nan,mean_low=np.nan,mean_high=np.nan,median_low=np.nan,median_high=np.nan,finite_tasks=0)
    weights=np.random.default_rng(42).multinomial(len(names),np.full(len(names),1/len(names)),size=replicates)
    v,g=values[finite],inverse[finite]
    sums=np.bincount(g,weights=v,minlength=len(names))
    counts=np.bincount(g,minlength=len(names))
    denominator=weights@counts
    means=np.divide(weights@sums,denominator,out=np.full(replicates,np.nan),where=denominator>0)
    order=np.argsort(v,kind="stable")
    expanded=weights[:,g[order]]
    cumulative=np.cumsum(expanded,axis=1)
    totals=cumulative[:,-1]
    low=(totals-1)//2+1
    high=totals//2+1
    a=np.argmax(cumulative>=low[:,None],axis=1)
    b=np.argmax(cumulative>=high[:,None],axis=1)
    medians=(v[order][a]+v[order][b])/2
    medians[totals==0]=np.nan
    def limits(array):
        good=array[np.isfinite(array)]
        return np.quantile(good,[.025,.975]) if len(good) else [np.nan,np.nan]
    ml,mh=limits(means)
    dl,dh=limits(medians)
    return dict(mean=float(v.mean()),median=float(np.median(v)),mean_low=float(ml),mean_high=float(mh),
                median_low=float(dl),median_high=float(dh),finite_tasks=int(finite.sum()))


def stable_mean(values):
    values=np.asarray(values,dtype=float)
    scale=np.max(np.abs(values))
    return float(scale*np.mean(values/scale)) if scale else 0.0


def regression_metrics(frame,column):
    values,status=safe_metric_values(frame.y_true.to_numpy(),frame[column].to_numpy())
    actual,predicted=frame.y_true.to_numpy().copy(),frame[column].to_numpy().copy()
    for indices in frame.groupby("dataset",sort=False).indices.values():
        actual[indices]-=stable_mean(actual[indices])
        predicted[indices]-=stable_mean(predicted[indices])
    if not np.any(actual):
        within,within_status=np.nan,"undefined_zero_within_dataset_variance"
    else:
        within_values,within_status=safe_metric_values(actual,predicted)
        within=within_values["R2"]
    return {**values,"metric_status":status,"within_dataset_R2":within,"within_status":within_status,
            "within_definition":"Both targets and predictions centred within each held-out dataset for descriptive scoring only"}


def noise_reference(data,replicates=1000):
    """Empirical additive seed-variability reference; not a universal hard ceiling."""
    rows=data.loc[data["Sample Size"].eq(1.0)]
    names=sorted(data.Model.unique())
    seeds=sorted(data.Seed.unique())
    blocks,used=[],[]
    for dataset,part in rows.groupby("Dataset",sort=True):
        block=part.pivot(index="Seed",columns="Model",values="MCC").reindex(index=seeds,columns=names)
        if block.isna().any().any():
            continue
        blocks.append(block.to_numpy())
        used.append(dataset)
    if not blocks or len(seeds)<2:
        raise ValueError("Noise simulation requires complete repeated-seed classifier blocks")
    observations=np.stack(blocks)
    means=observations.mean(axis=1)
    noise=float(np.mean(np.var(observations,axis=1,ddof=1)))
    variance=float(np.var(means,ddof=1))
    signal=max(variance-noise/len(seeds),0.0)
    latent=means.mean()+(means-means.mean())*(math.sqrt(signal/variance) if variance else 0.)
    residual=(observations-means[:,None,:])*math.sqrt(len(seeds)/(len(seeds)-1))
    rng=np.random.default_rng(42)
    scores=[]
    for _ in range(replicates):
        chosen=rng.integers(len(seeds),size=len(blocks))
        actual=latent+residual[np.arange(len(blocks)),chosen,:]
        ranks_a,ranks_p=rankdata(actual,axis=1),rankdata(latent,axis=1)
        within=np.array([correlation(a,b) for a,b in zip(ranks_a,ranks_p)])
        total=float(np.sum((actual-actual.mean())**2))
        scores.append(dict(R2=1-float(np.sum((actual-latent)**2))/total if total else np.nan,
            Spearman=correlation(rankdata(actual.ravel()),rankdata(latent.ravel())),
            within_dataset_Spearman=float(np.nanmean(within)) if np.isfinite(within).any() else np.nan,
            simulated_outside_MCC_bounds=float(np.mean((actual < -1)|(actual > 1)))))
    table=pd.DataFrame(scores)
    result=[]
    for metric in table:
        values=table[metric].dropna()
        result.append(dict(metric=metric,mean=float(values.mean()),low=float(values.quantile(.025)),high=float(values.quantile(.975)),
            datasets=len(blocks),classifiers=len(names),seeds=len(seeds),simulations=replicates,
            excluded_incomplete_datasets=rows.Dataset.nunique()-len(blocks),noise_variance=noise,estimated_signal_variance=signal,
            variance_reference_R2=signal/(signal+noise) if signal+noise else np.nan,
            interpretation="Additive seed-invariant latent-score/resampled joint-seed residual reference; not a hard bound when inputs or configurations vary with seed"))
    return pd.DataFrame(result)
