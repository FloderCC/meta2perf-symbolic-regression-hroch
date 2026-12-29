"""Train-only leakage audit: held-out isolation, real paired fits, coverage and scheduling."""
from contextlib import redirect_stdout
from copy import deepcopy
import io
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.experiments.leakage_audit import evaluate_train_only as job
from src.experiments.leakage_audit import preprocessing


class PreprocessingTests(unittest.TestCase):
    def test_numeric_means_categories_and_missing_column_rule_ignore_test(self):
        train=pd.DataFrame(dict(n=[0.,np.nan,2.],empty=[np.nan]*3,category=["a","b","a"]))
        test=pd.DataFrame(dict(n=[1e9],empty=[400.],category=["never_seen"]))
        processor=preprocessing.TrainingPreprocessor().fit(train)
        before=deepcopy(processor.record())
        clean,unknown=processor.transform(test)
        self.assertEqual(processor.record(),before)
        self.assertEqual(processor.means["n"],1.)
        self.assertEqual(processor.means["empty"],0.)
        self.assertEqual(clean.category.iloc[0],-1.)
        self.assertEqual(unknown["category"],1)
        fitted,_=processor.transform(train)
        self.assertEqual(fitted.n.iloc[1],1.)
        self.assertTrue(fitted["empty"].eq(0).all())
        self.assertIn("identity",processor.record()["scaling"])

    def test_factory_matches_original_historical_constructor_settings(self):
        from src.utils import base_classifiers
        original=getattr(base_classifiers,"__init_models")(5,None,None)
        for name in job.model_list:
            before=job.json_ready(original[name].get_params(deep=False))
            after=job.json_ready(preprocessing.make_classifier(name,5,"unique").get_params(deep=False))
            before.pop("n_jobs",None)
            after.pop("n_jobs",None)
            self.assertEqual(before,after,name)

    def test_target_encoder_uses_training_levels_and_does_not_impute_labels(self):
        a,b,info=preprocessing.encode_target(pd.Series(["z","a","z"]),pd.Series(["a"]))
        np.testing.assert_array_equal(a,[1,0,1])
        np.testing.assert_array_equal(b,[0])
        self.assertEqual(info["classes"],["a","z"])
        with self.assertRaises(ValueError):
            preprocessing.encode_target(pd.Series(["a","a"]),pd.Series(["unknown"]))


class RealLeakageStudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary=tempfile.TemporaryDirectory()
        cls.root=Path(cls.temporary.name)/"smoke"
        cls.output=io.StringIO()
        cls.before=job.common.code_hashes()
        with redirect_stdout(cls.output):
            cls.plan=job.prepare(cls.root,smoke=True)
            for task in cls.plan["tasks"]:
                job.run(cls.root,task["id"])
            job.collect(cls.root)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_all_sixteen_real_classifiers_complete_both_arms_and_collection(self):
        result=self.root/"results"
        completion=job.common.read_json(result/"completion.json")
        self.assertTrue(completion["complete"])
        self.assertTrue(completion["smoke_test"])
        scores=pd.read_csv(result/"preprocessing_mcc.csv")
        self.assertEqual(set(scores.classifier),set(job.model_list))
        self.assertEqual(len(scores),16)
        self.assertTrue(np.isfinite(scores[["mcc_full_replay","mcc_train_only"]]).all().all())
        self.assertEqual(len(pd.read_csv(result/"metafeatures.csv")),12)
        self.assertEqual(self.before,job.common.code_hashes())
        with redirect_stdout(io.StringIO()):
            job.collect(self.root)

    def test_tree_counts_cover_every_supported_tree_method_in_both_arms(self):
        nodes=pd.read_csv(self.root/"results/proc_units_measured.csv")
        self.assertEqual(set(nodes.classifier),job.TREE_MODELS)
        self.assertEqual(set(nodes.arm),{"full_replay","train_only"})
        self.assertTrue(nodes.measured_nodes.gt(0).all())
        self.assertTrue(nodes.fitted_tree_count.gt(0).all())
        self.assertTrue(nodes.loc[nodes.classifier.eq("HistGradientBoosting"),"backend"].str.contains("native").all())

    def test_saved_partitions_and_frozen_predictor_cohorts_are_preserved(self):
        task=next(task for task in self.plan["tasks"] if task["kind"]=="describe")
        with np.load(self.root/"tasks"/task["id"]/"arrays.npz",allow_pickle=False) as arrays:
            self.assertFalse(set(arrays["train_raw_rows"]) & set(arrays["test_raw_rows"]))
        frozen=pd.read_csv(self.root/"results/frozen_predictors.csv")
        self.assertEqual(set(frozen.method),{"HROCH","DEAP","RandomForestRegressor"})
        self.assertEqual(len(frozen),16*9)
        for split,part in frozen.groupby("historical_meta_split"):
            if split=="test": self.assertTrue(part.row_id.isin(self.plan["meta_test_ids"]).all())
            elif split=="train": self.assertTrue(part.row_id.isin(self.plan["meta_train_ids"]).all())
            else: self.assertTrue(part.y_true_archived.le(0).all())
        record=job.common.read_json(self.root/"tasks/freeze_predictors/frozen.json")
        self.assertEqual(record["training_rows"],len(self.plan["meta_train_ids"]))

    def test_undefined_metadata_is_not_fabricated_as_prediction_fallback(self):
        selected=job.selected_rows(self.plan)
        scores=pd.read_csv(self.root/"results/preprocessing_mcc.csv")
        metadata=pd.read_csv(self.root/"results/metafeatures.csv")
        nodes=pd.read_csv(self.root/"results/proc_units_measured.csv")
        metadata.loc[metadata.feature.eq("gravity"),"train_only"]=np.nan
        frame=job.frozen_predictions(self.root,self.plan,selected,scores,metadata,nodes)
        bad=frame.loc[frame.descriptor_source.ne("archived_full")]
        self.assertFalse(bad.input_valid.any())
        self.assertFalse(bad.fallback_used.any())
        self.assertTrue(bad.y_pred.isna().all())
        metrics=job.frozen_metrics(frame)
        missing=metrics.loc[metrics.descriptor_source.ne("archived_full") & ~metrics.optimistic_finite_only]
        self.assertTrue(missing.metric_status.eq("incomplete_invalid_metafeatures").all())

    def test_completed_task_hashes_and_idempotent_worker_are_enforced(self):
        task=next(task for task in self.plan["tasks"] if task["kind"]=="classify")
        path=self.root/"tasks"/task["id"]/"task.json"
        digest=job.common.file_sha256(path)
        job.run(self.root,task["id"])
        self.assertEqual(job.common.file_sha256(path),digest)
        target=self.root/"tasks"/task["id"]/"preprocessing_mcc.csv"
        original=target.read_bytes()
        try:
            target.write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError,"output changed"):
                job.collect(self.root)
        finally:
            target.write_bytes(original)

    def test_batches_are_serial_and_dependencies_allow_safe_coexistence(self):
        tasks=[dict(id=str(index),kind="classify",node=node) for node in job.common.NODES for index in range(2000)]
        plan=dict(tasks=[dict(id="freeze",kind="freeze",node="case-hpc"),
            *[dict(id=node+str(index),kind="describe",node=node) for node in job.common.NODES for index in range(125)],*tasks])
        commands=dict(job.commands(self.root,plan,dict(freeze="1",**{"describe_case-hpc":"2","describe_tars-hpc":"3"}),["100"]))
        self.assertEqual(len(commands),6)
        for node,cap,reserved in (("case-hpc",29,33),("tars-hpc",31,32)):
            groups=job.array_groups(plan,"classify",node)
            self.assertEqual(len(groups),125)
            self.assertTrue(all(len(group)==16 for group in groups))
            self.assertIn(f"--array=0-124%{cap}",commands["classify_"+node])
            self.assertIn("--dependency=afterok:1:2:3",commands["classify_"+node])
            self.assertIn("--dependency=afterany:100",commands["describe_"+node])
            self.assertLessEqual(cap+reserved+(node=="case-hpc"),63)
        self.assertIn("--mem=16G",commands["collect"])
        with self.assertRaisesRegex(ValueError,"Smoke"):
            job.submit(self.root,dry_run=True)

    def test_active_descriptor_jobs_and_uncertain_submission_are_handled(self):
        response=SimpleNamespace(stdout="23277_[1-5]|j3_codes_case-hpc|RUNNING|None\n23278|j3_codes_tars-hpc|COMPLETING|None\n22742|j1_hroch_search|RUNNING|None\n23279|j3_codes_collect|PENDING|DependencyNeverSatisfied\n")
        with patch.object(job.subprocess,"run",return_value=response):
            self.assertEqual(job.active_descriptor_jobs(),["23277","23278"])
        with tempfile.TemporaryDirectory() as temporary,redirect_stdout(io.StringIO()):
            root=Path(temporary)
            plan=deepcopy(self.plan)
            plan["smoke_test"]=False
            calls=[]
            def execute(argv,**kwargs):
                if "--test-only" in argv: return SimpleNamespace(stdout="ok")
                calls.append(argv)
                return SimpleNamespace(stdout="100" if len(calls)==1 else "unknown")
            with patch.object(job,"load",return_value=plan),patch.object(job,"active_descriptor_jobs",return_value=[]),\
                 patch.object(job.subprocess,"run",side_effect=execute):
                with self.assertRaisesRegex(RuntimeError,"Uncertain sbatch"):
                    job.submit(root)
                with self.assertRaisesRegex(RuntimeError,"Uncertain submission marker"):
                    job.submit(root,resume_submit=True)
            self.assertEqual(len(calls),2)

    def test_module_and_direct_worker_cli_entry_points(self):
        for entry in (["-m","src.experiments.leakage_audit.evaluate_train_only"],[str(Path(job.__file__).resolve())]):
            result=subprocess.run([sys.executable,*entry,"--help"],capture_output=True,text=True,check=True,timeout=30)
            self.assertIn("prepare",result.stdout)
            self.assertIn("submit",result.stdout)


if __name__=="__main__":
    unittest.main()
