"""Selection metrics must respect ties, training partitions and dataset clusters."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.analysis.model_selection import metrics,sensitivity
from src.analysis.model_selection import evaluate_rankings as analysis


class RankingMetricTests(unittest.TestCase):
    def test_tied_prediction_choice_never_uses_actual_mcc(self):
        value=metrics.selection_metrics([.2,.9],[1.,1.],["A","B"])
        self.assertEqual(value["chosen_classifier"],"A")
        self.assertAlmostEqual(value["top1_regret"],.7)
        self.assertTrue(np.isnan(value["Spearman"]))
        self.assertTrue(np.isnan(value["Kendall"]))
        oracle=metrics.selection_metrics([.2,.9],[.2,.9],["A","B"])
        self.assertEqual(oracle["top1_regret"],0.)
        self.assertEqual(oracle["top3_hit"],1.)

    def test_random_reference_accounts_for_multiple_actual_maximizers(self):
        result=metrics.expected_random([1,1,0,0])
        self.assertEqual(result["top1_regret"],.5)
        self.assertEqual(result["top3_hit"],1.)
        result=metrics.expected_random(np.r_[1.,np.zeros(15)])
        self.assertEqual(result["top3_hit"],3/16)
        self.assertEqual(result["Spearman"],0.)

    def test_bootstrap_resamples_datasets_with_task_weighted_mean_and_median(self):
        result=metrics.cluster_intervals([0.,1.,9.],["A","A","B"],1000)
        self.assertAlmostEqual(result["mean"],10/3)
        self.assertEqual(result["median"],1.)
        self.assertEqual(result["median_low"],.5)
        self.assertEqual(result["median_high"],9.)
        shifted=metrics.cluster_intervals([5.,6.,14.],["A","A","B"],1000)
        self.assertAlmostEqual(shifted["mean_low"]-result["mean_low"],5.)
        self.assertAlmostEqual(shifted["median_high"]-result["median_high"],5.)
        empty=metrics.cluster_intervals([np.nan,np.nan],["A","B"],20)
        self.assertEqual(empty["finite_tasks"],0)

    def test_within_dataset_r2_removes_offsets_and_retains_extreme_metrics(self):
        frame=pd.DataFrame(dict(dataset=["A","A","B","B"],y_true=[0.,1.,10.,11.],raw=[100.,101.,-90.,-89.]))
        result=metrics.regression_metrics(frame,"raw")
        self.assertLess(result["R2"],0)
        self.assertEqual(result["within_dataset_R2"],1.)
        frame["raw"]=[1e211,2e211,3e211,4e211]
        result=metrics.regression_metrics(frame,"raw")
        self.assertIsInstance(result["R2"],str)
        self.assertTrue(np.isfinite(result["MAE"]))

    def test_noise_reference_preserves_complete_joint_seed_blocks(self):
        rows=[]
        for dataset in ("A","B"):
            for seed in range(5):
                for classifier in range(4):
                    rows.append(dict(Dataset=dataset,Seed=seed,Model=str(classifier),**{"Sample Size":1.0},MCC=.2*classifier+.01*seed))
        result=metrics.noise_reference(pd.DataFrame(rows),50)
        self.assertTrue(result.datasets.eq(2).all())
        self.assertTrue(result.seeds.eq(5).all())
        self.assertTrue(result.variance_reference_R2.gt(.9).all())
        self.assertTrue(result.interpretation.str.contains("not a hard bound").all())


class BaselineTests(unittest.TestCase):
    def test_similar_classifier_uses_training_descriptors_and_not_test_outcome(self):
        def frame(names,models,targets,units,codes):
            rows=[]
            for index,(name,model,target,unit,code) in enumerate(zip(names,models,targets,units,codes)):
                row={feature:float(code) for feature in analysis.FEATURE_NAMES}
                row.update(row_id=index,Dataset=name,Model=model,MCC=target,Seed=42,**{"Sample Size":1.0,"Processing Units Number":unit})
                rows.append(row)
            return pd.DataFrame(rows)
        train=frame(["D","D"],["A","B"],[.1,.8],[0.,100.],[0,1])
        test=frame(["D","missing"],["C","C"],[999.,999.],[120.,20.],[1,1])
        first=analysis.similar_classifier(test,train,.45)
        self.assertEqual(first.training_peer.tolist(),["B","no_training_peer"])
        self.assertEqual(first.score.tolist(),[.8,.45])
        test["MCC"]=-999.
        pd.testing.assert_frame_equal(first,analysis.similar_classifier(test,train,.45))

    def test_grouped_classifier_means_exclude_heldout_dataset(self):
        data=pd.DataFrame(dict(row_id=[0,1,2],Dataset=["A","B","C"],Seed=[42]*3,Model=["RF"]*3,MCC=[.1,.8,.4],**{"Sample Size":[1.]*3}))
        predicted=data.rename(columns={"Dataset":"dataset","Seed":"seed","Sample Size":"size","Model":"classifier","MCC":"y_true"}).copy()
        predicted["raw"]=predicted["clipped"]=.5
        predicted["protocol"],predicted["population"],predicted["method"]="grouped_5fold","all","test_model"
        mapping=pd.DataFrame(dict(Dataset=["A","B","C"],fold=[0,1,2]))
        result,audit=analysis.add_baselines(predicted,data,mapping,pd.DataFrame())
        baseline=result.loc[result.method.eq("classifier_mean")].set_index("row_id")
        self.assertAlmostEqual(baseline.loc[0,"raw"],.6)
        self.assertAlmostEqual(baseline.loc[1,"raw"],.25)
        self.assertEqual(audit.loc[audit.heldout.eq(0),"training_datasets"].iloc[0],2)

    def test_source_relocation_rejects_paths_outside_project(self):
        source="/server/projects/meta2perf-symbolic-regression-hroch/src/outputs/folds/folds.csv"
        self.assertEqual(analysis.relocated(source),analysis.ROOT/"src/outputs/folds/folds.csv")
        with self.assertRaises(ValueError):analysis.relocated("/etc/passwd")
        with self.assertRaises(ValueError):analysis.relocated("/server/meta2perf-symbolic-regression-hroch/../../outside")


class SensitivityTests(unittest.TestCase):
    def test_saved_expression_is_reproduced_and_not_refitted(self):
        rows=[]
        for index,(dataset,x) in enumerate([("test",.2),("test",.4),("train",.1),("train",.3)]):
            row={feature:1.0 for feature in analysis.FEATURE_NAMES}
            row.update(row_id=index,Dataset=dataset,MCC=x)
            row["class_ent"]=x
            rows.append(row)
        data=pd.DataFrame(rows)
        saved=pd.DataFrame([dict(population=population,method="DEAP",outer_fold=0,row_id=index,y_pred_original_raw=value)
            for population in ("positive","all") for index,value in enumerate([.2,.4])])
        mapping=pd.DataFrame(dict(Dataset=["test","train"],fold=[0,1]))
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            for population in ("positive","all"):
                path=root/"tasks"/f"select_deap_{population}_f0"
                path.mkdir(parents=True)
                (path/"selected_model.json").write_text(json.dumps({"equation":"X0"}))
            before={str(p):p.read_bytes() for p in root.rglob('*.json')}
            importance,derivatives=sensitivity.evaluate(root,data,mapping,saved,repeats=3,smoke=True)
            np.testing.assert_allclose(derivatives.loc[derivatives.feature.eq("class_ent"),"median_absolute_derivative"],1.,rtol=0,atol=1e-9)
            self.assertTrue(importance.loc[~importance.feature.eq("class_ent"),"MAE_increase"].eq(0).all())
            self.assertEqual(before,{str(p):p.read_bytes() for p in root.rglob('*.json')})

    def test_uncertain_single_job_submission_cannot_be_duplicated(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            cfg=dict(smoke_test=False,fingerprint="fixture")
            with patch.object(analysis,"verify_config",return_value=cfg),patch.object(analysis.subprocess,"run",return_value=SimpleNamespace(stdout="unknown")) as execute:
                with self.assertRaisesRegex(RuntimeError,"Uncertain"):
                    analysis.submit(root)
                with self.assertRaises(FileExistsError):analysis.submit(root)
            self.assertEqual(execute.call_count,1)


if __name__=="__main__":
    unittest.main()
