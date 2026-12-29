"""Held-out sensitivity of the saved fitted Job-2 DEAP expressions, without refitting."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

from src.equations.hroch import FEATURE_NAMES
from src.experiments.grouped_cv.expressions import DeapExpression
from tools.evaluate_job2_fallback import safe_metric_values


def effective(raw,mean,lower,upper):
    raw=np.asarray(raw,dtype=float)
    result=np.where(np.isfinite(raw),raw,mean)
    return result,np.clip(result,lower,upper),int((~np.isfinite(raw)).sum())


def evaluate(study,data,mapping,saved,repeats=10,smoke=False):
    importance,derivatives=[],[]
    folds=mapping.set_index("Dataset").fold
    for population in ("positive","all"):
        rows=data.loc[data.MCC.gt(0)] if population=="positive" else data
        for fold in (range(1) if smoke else range(5)):
            name=f"select_deap_{population}_f{fold}"
            selected=json.loads((study/"tasks"/name/"selected_model.json").read_text(encoding="utf-8"))
            model=DeapExpression(selected["equation"])
            test=rows.loc[rows.Dataset.map(folds).eq(fold)]
            train=rows.loc[~rows.Dataset.map(folds).eq(fold)]
            X=test[list(FEATURE_NAMES)].to_numpy(dtype=float)
            y=test.MCC.to_numpy()
            mean,lower,upper=float(train.MCC.mean()),float(train.MCC.min()),float(train.MCC.max())
            raw=model.predict(X)
            original=saved.loc[saved.population.eq(population)&saved.method.eq("DEAP")&saved.outer_fold.eq(fold)].set_index("row_id")
            if set(original.index)!=set(test.row_id) or not np.allclose(raw,original.loc[test.row_id,"y_pred_original_raw"],rtol=1e-12,atol=1e-14,equal_nan=True):
                raise ValueError("Saved fitted DEAP expression does not reproduce original held-out predictions")
            base_raw,base_clip,base_failures=effective(raw,mean,lower,upper)
            baseline={mode:safe_metric_values(y,pred)[0]["MAE"] for mode,pred in (("raw",base_raw),("clipped",base_clip))}
            rng=np.random.default_rng(42+fold)
            training=train[list(FEATURE_NAMES)].to_numpy(dtype=float)
            for index,feature in enumerate(FEATURE_NAMES):
                for repetition in range(repeats):
                    perturbed=X.copy()
                    perturbed[:,index]=perturbed[rng.permutation(len(X)),index]
                    perm_raw,perm_clip,failures=effective(model.predict(perturbed),mean,lower,upper)
                    for mode,pred in (("raw",perm_raw),("clipped",perm_clip)):
                        score=safe_metric_values(y,pred)[0]["MAE"]
                        importance.append(dict(population=population,outer_fold=fold,feature=feature,repetition=repetition+1,
                            prediction=mode,baseline_MAE=baseline[mode],permuted_MAE=score,
                            MAE_increase=score-baseline[mode],baseline_fallback_rows=base_failures,
                            permuted_fallback_rows=failures,rows=len(test),scope="heldout_diagnostic_no_reselection"))
                nominal=index>=13
                h=1.0 if nominal else 1e-4*max(float(np.std(training[:,index])),1e-6)
                plus,minus=X.copy(),X.copy()
                plus[:,index]+=h
                minus[:,index]-=h
                a,b=model.predict(plus),model.predict(minus)
                with np.errstate(all="ignore"):
                    derivative=(a-b)/(2*h)
                valid=np.isfinite(raw)&np.isfinite(a)&np.isfinite(b)&np.isfinite(derivative)
                values=derivative[valid]
                absolute=np.abs(values)
                outside=0
                if nominal:
                    vocabulary=np.unique(training[:,index])
                    outside=int((~np.isin(plus[:,index],vocabulary)|~np.isin(minus[:,index],vocabulary)).sum())
                derivatives.append(dict(population=population,outer_fold=fold,feature=feature,step=h,
                    heldout_rows=len(test),finite_original_and_pair_rows=int(valid.sum()),finite_fraction=float(valid.mean()),
                    median_absolute_derivative=float(np.median(absolute)) if len(values) else np.nan,
                    p90_absolute_derivative=float(np.quantile(absolute,.9)) if len(values) else np.nan,
                    max_absolute_derivative=float(absolute.max()) if len(values) else np.nan,
                    fraction_positive=float(np.mean(values>0)) if len(values) else np.nan,
                    fraction_negative=float(np.mean(values<0)) if len(values) else np.nan,
                    perturbation_outside_training_vocabulary_rows=outside,
                    interpretation="arithmetic_extension_only_not_nominal_or_causal_effect" if nominal else "conditional_finite_difference_not_causal"))
    return pd.DataFrame(importance),pd.DataFrame(derivatives)
