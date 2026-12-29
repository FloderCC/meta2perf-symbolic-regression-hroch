"""Job 5: stored-prediction ranking, baselines, noise reference and DEAP sensitivity.

No estimator is trained. Use --submit for a single Slurm allocation, or run
locally with one numerical thread. Outputs preserve historical/grouped scope.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

for _variable in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[_variable]="1"
ROOT=Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.analysis.model_selection import metrics,sensitivity
from src.equations.hroch import FEATURE_NAMES
from src.utils.artifact_integrity import atomic_json,content_fingerprint,file_sha256,package_versions
from src.utils.pipeline_integrity import read_meta_dataset

STUDY=ROOT/"src/outputs/grouped_cv/job2_revision"
GROUPED=STUDY/"derived_evaluations/outer_training_mean_fallback_v1"
LEGACY=ROOT/"src/outputs/model_evaluation/final/positive"
DATA=ROOT/"src/outputs/metadataset/archived/meta_dataset.csv"
FOLDS=ROOT/"src/outputs/folds/folds.csv"
DEFAULT_ROOT=ROOT/"src/outputs/ranking/revision"
CODE_FILES=("src/analysis/model_selection/__init__.py","src/analysis/model_selection/evaluate_rankings.py",
    "src/analysis/model_selection/metrics.py","src/analysis/model_selection/sensitivity.py",
    "src/equations/hroch.py","src/utils/pipeline_integrity.py","src/utils/artifact_integrity.py",
    "src/experiments/grouped_cv/expressions.py","tools/evaluate_job2_fallback.py")
KEYS=["dataset","size","seed"]
IDENTITY=["protocol","population","method"]
RANK_METRICS=("Spearman","Kendall","top1_regret","top3_hit")


def source_paths():
    paths=[DATA,FOLDS,STUDY/"study.json",GROUPED/"completion.json",GROUPED/"oof_predictions.csv",
           LEGACY/"rowwise/predictions.csv",LEGACY/"rowwise/split.csv"]
    paths += [LEGACY/"lodo"/family/filename for family in ("hroch","deap","references") for filename in ("oof_predictions.csv","run_config.json")]
    paths += [STUDY/"tasks"/f"select_deap_{population}_f{fold}"/"selected_model.json" for population in ("positive","all") for fold in range(5)]
    return paths


def relocated(source):
    path=str(source).replace("\\","/")
    marker="/meta2perf-symbolic-regression-hroch/"
    if marker not in path:
        raise ValueError("Source is outside the recorded project: "+path)
    result=(ROOT/path.split(marker,1)[1]).resolve()
    if not result.is_relative_to(ROOT.resolve()):
        raise ValueError("Invalid project source relocation")
    return result


def verify_grouped_sources():
    record=json.loads((GROUPED/"completion.json").read_text(encoding="utf-8"))
    if record.get("complete") is not True or record.get("evaluation_policy")!="outer_training_mean_fallback_v1":
        raise ValueError("Complete approved grouped predictions are required")
    for name,digest in record["outputs"].items():
        if file_sha256(GROUPED/name)!=digest:
            raise ValueError("Grouped derived output changed: "+name)
    for name,digest in record["source_sha256"].items():
        if file_sha256(relocated(name))!=digest:
            raise ValueError("Original grouped source changed: "+name)
    return record


def config(root,bootstrap,permutations,noise,smoke):
    if bootstrap<20 or permutations<1 or noise<20:
        raise ValueError("Use at least 20 bootstrap/noise replicates and one permutation")
    missing=[path.relative_to(ROOT).as_posix() for path in source_paths() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Copy these existing source artifacts to the same server paths before running:\n"+"\n".join(missing))
    result=dict(kind="stored_prediction_selection_analysis",seed=42,bootstrap=bootstrap,permutations=permutations,
        noise_simulations=noise,smoke_test=smoke,
        source_sha256={str(path.relative_to(ROOT).as_posix()):file_sha256(path) for path in source_paths()},
        code_sha256={name:file_sha256(ROOT/name) for name in CODE_FILES},
        versions=package_versions(("numpy","pandas","scipy","scikit-learn","threadpoolctl")),
        python=sys.version,platform=sys.platform,
        protocol="Dataset-cluster bootstrap; label-only predicted tie breaking; no training or selection using analysis scores; source scopes/populations stay separate")
    result["fingerprint"]=content_fingerprint(result)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError("Existing ranking run is preserved; choose a fresh --output-dir")
    root.mkdir(parents=True,exist_ok=True)
    (root/"logs").mkdir()
    atomic_json(root/"run_config.json",result)
    return result


def verify_config(root):
    record=json.loads((root/"run_config.json").read_text(encoding="utf-8"))
    expected=record.pop("fingerprint")
    if content_fingerprint(record)!=expected:
        raise ValueError("Ranking configuration changed")
    record["fingerprint"]=expected
    for name,digest in {**record["source_sha256"],**record["code_sha256"]}.items():
        if file_sha256(ROOT/name)!=digest:
            raise ValueError("Ranking source/code changed: "+name)
    if record["versions"]!=package_versions(tuple(record["versions"])):
        raise ValueError("Ranking numerical package versions changed")
    return record


def normalized(rows,protocol,population,method,raw="y_pred_raw",clipped="y_pred_clipped"):
    result=rows[["row_id","dataset","size","seed","classifier","y_true",raw,clipped]].copy()
    result=result.rename(columns={raw:"raw",clipped:"clipped"})
    result["protocol"],result["population"],result["method"]=protocol,population,method
    return result


def load_predictions(data):
    tables=[]
    raw_bytes=DATA.read_bytes().replace(b"\r\n",b"\n")
    import hashlib
    allowed_data_hashes={file_sha256(DATA),hashlib.sha256(raw_bytes).hexdigest(),hashlib.sha256(raw_bytes.replace(b"\n",b"\r\n")).hexdigest()}
    legacy_names=dict(Dataset="dataset",**{"Sample Size":"size"},Seed="seed",Model="classifier")
    for family in ("hroch","deap","references"):
        lineage=json.loads((LEGACY/"lodo"/family/"run_config.json").read_text(encoding="utf-8"))
        if lineage["data_sha256"] not in allowed_data_hashes:
            raise ValueError("Historical LODO used a different metadataset: "+family)
        rows=pd.read_csv(LEGACY/"lodo"/family/"oof_predictions.csv",float_precision="round_trip").rename(columns=legacy_names)
        if rows.invalid_prediction.any():
            raise ValueError("Historical LODO contains an invalid prediction")
        for method,part in rows.groupby("method",sort=True):
            if method=="train_mean":
                if family=="deap":continue
                name="training_mean"
            else:name=family.upper()+"_"+method if family!="references" else method
            tables.append(normalized(part,"historical_LODO","positive",name))
    rows=pd.read_csv(LEGACY/"rowwise/predictions.csv",float_precision="round_trip").rename(columns=legacy_names)
    rows=rows.loc[rows.feature_set.eq("joint") & rows.partition.eq("test")]
    for name,part in rows.groupby("predictor",sort=True):
        tables.append(normalized(part,"historical_rowwise","positive","training_mean" if name=="TrainingMean" else name))
    grouped=pd.read_csv(GROUPED/"oof_predictions.csv",float_precision="round_trip")
    for (population,method,descriptor),part in grouped.groupby(["population","method","descriptor"],sort=True):
        name=method+"_"+descriptor if method=="HROCH" else method
        tables.append(normalized(part,"grouped_5fold",population,name,clipped="y_pred"))
    result=pd.concat(tables,ignore_index=True)
    if not np.isfinite(result[["y_true","raw","clipped"]]).all().all():
        raise ValueError("Ranking requires complete finite effective predictions")
    lookup=data.set_index("row_id")
    for column,source in (("dataset","Dataset"),("size","Sample Size"),("seed","Seed"),("classifier","Model"),("y_true","MCC")):
        expected=lookup.loc[result.row_id,source].to_numpy()
        actual=result[column].to_numpy()
        if column=="y_true":
            matches=np.allclose(actual,expected,rtol=0,atol=1e-14)
        else:matches=np.array_equal(actual,expected)
        if not matches:raise ValueError("Prediction rows differ from original identities/targets")
    split=pd.read_csv(LEGACY/"rowwise/split.csv")
    for (protocol,population,method),part in result.groupby(IDENTITY):
        eligible=data.loc[data.MCC.gt(0)] if population=="positive" else data
        expected=set(split.loc[split.partition.eq("test"),"row_id"]) if protocol=="historical_rowwise" else set(eligible.row_id)
        if part.row_id.duplicated().any() or set(part.row_id)!=expected:
            raise ValueError("Missing/duplicate candidate coverage for "+str((protocol,population,method)))
    return result,grouped,split


def similar_classifier(test,train,mean):
    columns=list(FEATURE_NAMES[12:])
    proc_range=float(train[columns[0]].max()-train[columns[0]].min())
    groups={key:part.sort_values("Model") for key,part in train.groupby(["Dataset","Sample Size","Seed"],sort=False)}
    predictions=[]
    for _,row in test.iterrows():
        peers=groups.get((row.Dataset,row["Sample Size"],row.Seed))
        if peers is None or peers.empty:
            predictions.append((int(row.row_id),mean,"no_training_peer"))
            continue
        values=peers[columns].to_numpy(dtype=float)
        target=row[columns].to_numpy(dtype=float)
        distance=(values[:,1:]!=target[1:]).sum(axis=1).astype(float)
        if proc_range:
            distance+=np.minimum(np.abs(values[:,0]-target[0])/proc_range,1.0)
        best=peers.iloc[int(np.argmin(distance))]
        predictions.append((int(row.row_id),float(best.MCC),str(best.Model)))
    return pd.DataFrame(predictions,columns=["row_id","score","training_peer"])


def add_baselines(predictions,data,mapping,split):
    extra,training_records=[],[]
    foldmap=mapping.set_index("Dataset").fold
    for (protocol,population),group in predictions.groupby(["protocol","population"],sort=True):
        eligible=data.loc[data.MCC.gt(0)] if population=="positive" else data
        testids=group.row_id.drop_duplicates().to_numpy()
        test=eligible.set_index("row_id",drop=False).loc[testids].copy()
        definitions=[]
        if protocol=="grouped_5fold":
            for fold in range(5):
                definitions.append((fold,test.Dataset.map(foldmap).eq(fold),eligible.loc[~eligible.Dataset.map(foldmap).eq(fold)]))
        elif protocol=="historical_LODO":
            for dataset in sorted(test.Dataset.unique()):
                definitions.append((dataset,test.Dataset.eq(dataset),eligible.loc[~eligible.Dataset.eq(dataset)]))
        else:
            trainids=split.loc[split.partition.eq("train"),"row_id"]
            definitions.append(("rowwise",np.ones(len(test),dtype=bool),eligible.loc[eligible.row_id.isin(trainids)]))
        classified,mean_scores=[],[]
        for fold,mask,train in definitions:
            part=test.loc[mask]
            if set(train.row_id)&set(part.row_id):raise ValueError("Baseline training includes held-out rows")
            if protocol!="historical_rowwise" and set(train.Dataset)&set(part.Dataset):raise ValueError("Dataset leakage in baseline")
            mean=float(train.MCC.mean())
            by_classifier=train.groupby("Model").MCC.mean()
            classified.extend(zip(part.row_id,part.Model.map(by_classifier).fillna(mean)))
            mean_scores.extend(zip(part.row_id,np.full(len(part),mean)))
            training_records.append(dict(protocol=protocol,population=population,heldout=fold,training_rows=len(train),
                training_datasets=train.Dataset.nunique(),test_rows=len(part),training_mean=mean,
                classifier_mean_definition="Pooled observations of that classifier in the applicable training partition"))
        def append(name,values):
            copied=test.rename(columns={"Dataset":"dataset","Sample Size":"size","Seed":"seed","Model":"classifier","MCC":"y_true"}).copy()
            lookup=dict(values)
            copied["raw"]=copied.row_id.map(lookup)
            copied["clipped"]=copied["raw"]
            extra.append(normalized(copied,protocol,population,name,raw="raw",clipped="clipped"))
        append("classifier_mean",classified)
        if "training_mean" not in set(group.method):
            append("training_mean",mean_scores)
        else:
            stored=group.loc[group.method.eq("training_mean")]
            expected=stored.row_id.map(dict(mean_scores)).to_numpy()
            if not np.allclose(stored["raw"],expected,rtol=0,atol=1e-14):
                raise ValueError("Saved training-mean baseline disagrees with its training partition")
        append("oracle",zip(test.row_id,test.MCC))
        if protocol=="historical_rowwise":
            train=definitions[0][2]
            peers=similar_classifier(test,train,float(train.MCC.mean()))
            append("similar_classifier",zip(peers.row_id,peers.score))
            training_records.append(dict(protocol=protocol,population=population,heldout="rowwise_similarity",
                no_training_peer=int(peers.training_peer.eq("no_training_peer").sum())))
    return pd.concat([predictions,*extra],ignore_index=True),pd.DataFrame(training_records)


def task_tables(predictions):
    per_task,coverage,regression,per_classifier=[],[],[],[]
    for identity,part in predictions.groupby(IDENTITY,sort=True):
        ident=dict(zip(IDENTITY,identity))
        for prediction in ("raw","clipped"):
            regression.append({**ident,"prediction":prediction,**metrics.regression_metrics(part,prediction)})
            for classifier,rows in part.groupby("classifier",sort=True):
                values,_=metrics.safe_metric_values(rows.y_true.to_numpy(),rows[prediction].to_numpy())
                per_classifier.append({**ident,"prediction":prediction,"classifier":classifier,"MAE":values["MAE"],"rows":len(rows)})
            for keys,rows in part.groupby(KEYS,sort=True):
                record={**ident,**dict(zip(KEYS,keys)),"prediction":prediction,
                    **metrics.selection_metrics(rows.y_true.to_numpy(),rows[prediction].to_numpy(),rows.classifier.to_numpy())}
                per_task.append(record)
    # Random rankings are an analytic reference on the same eligible candidate sets.
    for (protocol,population),group in predictions.groupby(["protocol","population"],sort=True):
        source=group.loc[group.method.eq(group.method.iloc[0])]
        for keys,rows in source.groupby(KEYS,sort=True):
            for prediction in ("raw","clipped"):
                per_task.append(dict(protocol=protocol,population=population,method="random_expected",prediction=prediction,
                    **dict(zip(KEYS,keys)),**metrics.expected_random(rows.y_true.to_numpy())))
            coverage.append(dict(protocol=protocol,population=population,**dict(zip(KEYS,keys)),
                n_candidates=len(rows),complete_16=len(rows)==16,eligible_classifiers=";".join(sorted(rows.classifier)),
                scope="heldout_rows_only" if protocol=="historical_rowwise" else "population_eligible_classifiers"))
    return pd.DataFrame(per_task),pd.DataFrame(coverage),pd.DataFrame(regression),pd.DataFrame(per_classifier)


def summary_table(per_task,replicates):
    summary=[]
    for keys,part in per_task.groupby([*IDENTITY,"prediction"],sort=True):
        identity=dict(zip([*IDENTITY,"prediction"],keys))
        for subset,rows in (("all_eligible",part),("complete_16",part.loc[part.n_candidates.eq(16)])):
            if rows.empty:continue
            for metric in RANK_METRICS:
                summary.append({**identity,"candidate_subset":subset,"metric":metric,"tasks":len(rows),
                    "datasets":rows.dataset.nunique(),**metrics.cluster_intervals(rows[metric].to_numpy(),rows.dataset.to_numpy(),replicates)})
    return pd.DataFrame(summary)


def run(root):
    cfg=verify_config(root)
    destination=root/"results"
    if destination.exists():
        old=json.loads((destination/"completion.json").read_text(encoding="utf-8"))
        if old.get("complete") is not True or old["run_fingerprint"]!=cfg["fingerprint"]:raise ValueError("Incompatible ranking outputs")
        for name,digest in old["outputs"].items():
            if file_sha256(destination/name)!=digest:raise ValueError("Ranking output changed: "+name)
        print("RANKING_ALREADY_VERIFIED:",destination)
        return
    grouped_record=verify_grouped_sources()
    data=read_meta_dataset(DATA).copy()
    data.insert(0,"row_id",np.arange(len(data)))
    mapping=pd.read_csv(FOLDS)
    predictions,grouped,split=load_predictions(data)
    print("RANKING_SOURCES_VERIFIED",len(predictions),"saved rows",flush=True)
    predictions,baseline_training=add_baselines(predictions,data,mapping,split)
    tasks,coverage,regression,per_classifier=task_tables(predictions)
    foldmap=mapping.set_index("Dataset").fold
    for table in (tasks,coverage):
        table["outer_fold"]=np.where(table.protocol.eq("grouped_5fold"),table.dataset.map(foldmap),-1)
    print("TASK_RANKINGS_COMPLETE",len(tasks),flush=True)
    summary=summary_table(tasks,cfg["bootstrap"])
    noise=metrics.noise_reference(data,cfg["noise_simulations"])
    importance,derivatives=sensitivity.evaluate(STUDY,data,mapping,grouped,cfg["permutations"],cfg["smoke_test"])
    verify_config(root)
    destination.mkdir()
    tables={"per_task.csv":tasks,"summary.csv":summary,"candidate_coverage.csv":coverage,"regression_metrics.csv":regression,
        "per_classifier_mae.csv":per_classifier,"baselines.csv":summary.loc[summary.method.isin(["oracle","random_expected","classifier_mean","training_mean","similar_classifier","RandomForestRegressor"])],
        "baseline_training_audit.csv":baseline_training,"noise_ceiling.csv":noise,
        "deap_permutation_importance.csv":importance,"deap_finite_differences.csv":derivatives}
    for name,table in tables.items():table.to_csv(destination/name,index=False)
    sensitivity_dir=destination/"sensitivity"
    sensitivity_dir.mkdir()
    importance.to_csv(sensitivity_dir/"permutation_importance.csv",index=False)
    derivatives.to_csv(sensitivity_dir/"finite_differences.csv",index=False)
    (destination/"protocol_notes.md").write_text(
        "# Stored-prediction selection analysis\n\nNo new model training or candidate selection occurs. Historical fixed-structure LODO, "
        "historical row-wise and clean grouped predictions remain separate. Predictions include the approved fallback and finite extremes. "
        "Raw/clipped comparisons are separate. Candidate counts reflect available population rows, including filtered positive-only tasks; "
        "all-eligible and complete-16 subsets are reported. Row-wise ranking uses held-out classifiers only. Predicted ties break by label "
        "without actual MCC; top-3 hits include any actual maximizer. Random rankings are analytic expected references; no regression "
        "R2 is defined for random ordering. Oracle is an outcome-informed ideal reference and is not constrained by deployment clipping. "
        "Classifier means use only the applicable training rows; row-wise similar-classifier uses same-task training peers, categorical "
        "descriptor mismatches and training-range-scaled logged processing units. Bootstrap resamples entire datasets with seed 42. "
        "Centred R2 removes each dataset mean from targets and predictions for scoring only. Noise figures assume a seed-invariant "
        "latent score with joint-seed residual resampling; seed-dependent features/hyperparameters prevent a universal hard-ceiling claim. "
        "DEAP perturbations are held-out diagnostics, never used to choose or refit models; negative importance and new fallback events "
        "are retained. Code derivatives are arithmetic extensions, not meaningful nominal/causal effects. Optional Pareto search is not run.\n",
        encoding="utf-8")
    atomic_json(destination/"completion.json",dict(complete=True,smoke_test=cfg["smoke_test"],run_fingerprint=cfg["fingerprint"],
        grouped_source_fingerprint=grouped_record["study_fingerprint"],
        outputs={p.relative_to(destination).as_posix():file_sha256(p) for p in destination.rglob('*') if p.is_file()}))
    print("RANKING_ANALYSIS_COMPLETE:",destination,"smoke_test=",cfg["smoke_test"],flush=True)


def submit(root):
    cfg=verify_config(root)
    if cfg["smoke_test"]:raise ValueError("Smoke analysis is not submitted as production")
    if (root/"results/completion.json").exists():raise FileExistsError("Results already exist; verify them instead of submitting another allocation")
    if (root/"submission.json").exists() or (root/"submission_in_progress.json").exists():raise FileExistsError("Existing or uncertain submission preserved")
    argv=["sbatch","--parsable","--partition=cpuPartition","--nodelist=case-hpc","--nodes=1","--ntasks=1",
        "--cpus-per-task=1","--hint=nomultithread","--mem=16G","--time=04:00:00","--job-name=j5_ranking_sensitivity",
        "--chdir="+str(ROOT),f"--output={root}/logs/analysis-%j.out",f"--error={root}/logs/analysis-%j.err","--wrap",
        "set -eu\nexport OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1\nexec "+shlex.join(
            [sys.executable,str(Path(__file__).resolve()),"--output-dir",str(root),"--worker"])]
    atomic_json(root/"submission_in_progress.json",dict(command=argv,run_fingerprint=cfg["fingerprint"]))
    result=subprocess.run(argv,check=True,capture_output=True,text=True,timeout=60)
    identifier=result.stdout.strip().split(";",1)[0]
    if not identifier.isdigit():raise RuntimeError("Uncertain sbatch response; marker preserved")
    atomic_json(root/"submission.json",dict(job_id=identifier,run_fingerprint=cfg["fingerprint"],command=argv))
    (root/"submission_in_progress.json").unlink()
    print("Submitted ranking/noise/sensitivity analysis:",identifier)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=DEFAULT_ROOT)
    parser.add_argument("--bootstrap",type=int,default=1000)
    parser.add_argument("--permutations",type=int,default=10)
    parser.add_argument("--noise-simulations",type=int,default=1000)
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--submit",action="store_true")
    parser.add_argument("--check-inputs",action="store_true",help="Print required source availability without fitting, writing or submitting")
    parser.add_argument("--worker",action="store_true",help=argparse.SUPPRESS)
    args=parser.parse_args()
    root=args.output_dir.resolve()
    if args.check_inputs:
        missing=[]
        for path in source_paths():
            ready=path.is_file()
            print("READY" if ready else "MISSING",path.relative_to(ROOT).as_posix())
            if not ready:missing.append(path)
        if missing:raise SystemExit(1)
        print("RANKING_INPUTS_READY")
        return
    if not args.worker and not (root/"run_config.json").exists():
        config(root,50 if args.smoke else args.bootstrap,2 if args.smoke else args.permutations,50 if args.smoke else args.noise_simulations,args.smoke)
    elif not args.worker:
        stored=verify_config(root)
        expected=dict(bootstrap=50 if args.smoke else args.bootstrap,permutations=2 if args.smoke else args.permutations,
                      noise_simulations=50 if args.smoke else args.noise_simulations,smoke_test=args.smoke)
        if any(stored[key]!=value for key,value in expected.items()):
            parser.error("Requested settings differ from the frozen run; use a fresh --output-dir")
    with threadpool_limits(limits=1):
        if args.submit:submit(root)
        else:run(root)


if __name__=="__main__":
    main()
