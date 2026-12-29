"""Recovery must preserve frozen artifacts and distinguish missing from literal labels."""
from contextlib import contextmanager, redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from threadpoolctl import threadpool_limits

from src.experiments.leakage_audit import recover_preparation_failures as recovery

job = recovery.job


@contextmanager
def patched_preprocessor():
    cls = recovery.preprocessing.TrainingPreprocessor
    original = cls.fit, cls.transform, cls.record
    plan = dict(code_sha256={recovery.SOURCE_NAME: job.common.file_sha256(recovery.ROOT/recovery.SOURCE_NAME)})
    try:
        recovery.install_patch(recovery.patch_info(plan))
        yield
    finally:
        cls.fit, cls.transform, cls.record = original
        if hasattr(cls,"_categorical_missing_patch_id"):
            del cls._categorical_missing_patch_id


def failed_fixture(root):
    freeze=dict(id="freeze_predictors",kind="freeze",node="case-hpc")
    failed=dict(id="describe_d09_s5_p020",kind="describe",unit="d09_s5_p020",node="tars-hpc")
    plan=dict(fingerprint="fixture",smoke_test=False,tasks=[freeze,failed],
        units=[dict(id=failed["unit"],dataset="World Air Quality Index by City and Coordinates")],
        code_sha256={recovery.SOURCE_NAME:job.common.file_sha256(recovery.ROOT/recovery.SOURCE_NAME)})
    directory=root/"tasks"/freeze["id"]
    directory.mkdir(parents=True)
    (directory/"frozen_rf.pkl").write_bytes(b"existing-estimator-fixture-not-unpickled")
    (directory/"frozen.json").write_text("{}")
    job.common.atomic_json(directory/"task.json",dict(task=freeze,study_fingerprint="fixture",status="complete",
        outputs={name:job.common.file_sha256(directory/name) for name in ("frozen_rf.pkl","frozen.json")}))
    (directory/"DONE").write_text("done")
    directory=root/"tasks"/failed["id"]
    directory.mkdir(parents=True)
    (directory/"run.log").write_text("self.categories[column] = sorted(X[column].astype(str).unique().tolist())\n"+recovery.EXPECTED_ERROR+"\n")
    (directory/"FAILED").write_text("failed")
    job.common.atomic_json(directory/"task.json",dict(task=failed,study_fingerprint="fixture",status="running"))
    return plan,failed


class MissingCategoryCompatibilityTests(unittest.TestCase):
    def test_missing_and_literal_nan_remain_distinct_like_historical_encoder(self):
        X=pd.DataFrame(dict(category=["beta",np.nan,"alpha","nan"]))
        with patched_preprocessor():
            preprocessor=recovery.preprocessing.TrainingPreprocessor().fit(X)
            actual,unknown=preprocessor.transform(X)
            np.testing.assert_array_equal(actual.category,LabelEncoder().fit_transform(X.category.astype(str)))
            self.assertEqual(unknown["category"],0)
            record=preprocessor.record()
            json.dumps(record,allow_nan=False)
            self.assertEqual(record["categorical_missing_compatibility"]["patch_id"],recovery.PATCH_ID)

    def test_missing_only_in_test_and_internal_marker_collision_are_unseen(self):
        with patched_preprocessor():
            train=pd.DataFrame(dict(category=["a",np.nan,"b"]))
            processor=recovery.preprocessing.TrainingPreprocessor().fit(train)
            marker=processor.record()["categorical_missing_compatibility"]["missing_markers"]["category"]
            actual,unknown=processor.transform(pd.DataFrame(dict(category=[marker,np.nan,"new"])))
            np.testing.assert_array_equal(actual.category,[-1,2,-1])
            self.assertEqual(unknown["category"],2)
            processor=recovery.preprocessing.TrainingPreprocessor().fit(pd.DataFrame(dict(category=["a","b"])))
            actual,unknown=processor.transform(pd.DataFrame(dict(category=[np.nan])))
            self.assertEqual(actual.category.iloc[0],-1)
            self.assertEqual(unknown["category"],1)

    def test_previously_working_inputs_are_bitwise_unchanged(self):
        X=pd.DataFrame(dict(n=[1.,np.nan,3.],category=["a","b","a"]))
        old=recovery.preprocessing.TrainingPreprocessor().fit(X)
        expected,expected_unknown=old.transform(X)
        expected_record=deepcopy(old.record())
        with patched_preprocessor():
            new=recovery.preprocessing.TrainingPreprocessor().fit(X)
            actual,unknown=new.transform(X)
            np.testing.assert_array_equal(actual,expected)
            self.assertEqual(unknown,expected_unknown)
            self.assertEqual(new.record(),expected_record)

    def test_original_twenty_five_world_units_reproduce_then_pass_compatibility(self):
        declaration=job.common.read_json(job.check_inputs.DEFAULT_SELECTION)
        unit=declaration["datasets"][9]
        raw=pd.read_csv(job.ROOT/"src/datasets"/unit["csv_relative_path"]).drop(columns=unit["excluded_columns"])
        errors=0
        legacy_fit=recovery.preprocessing.TrainingPreprocessor.fit
        with patched_preprocessor():
            for seed in job.seed_list:
                for fraction in job.dataset_percentage_list:
                    sample=job.get_dataset_sample(raw,seed,fraction,unit["target"],.2)
                    labels=LabelEncoder().fit_transform(sample[unit["target"]].astype(str))
                    train,test=job.train_test_split(np.arange(len(sample)),test_size=.2,random_state=seed,stratify=labels)
                    X=sample.drop(columns=unit["target"])
                    with self.assertRaisesRegex(TypeError,"not supported"):
                        legacy_fit(recovery.preprocessing.TrainingPreprocessor(),X.iloc[train])
                    processor=recovery.preprocessing.TrainingPreprocessor().fit(X.iloc[train])
                    values,unknown=processor.transform(X.iloc[test])
                    self.assertTrue(np.isfinite(values).all().all())
                    self.assertIn("categorical_missing_compatibility",processor.record())
                    self.assertTrue(all(count>=0 for count in unknown.values()))
                    errors+=1
        self.assertEqual(errors,25)


class RecoveryGuardTests(unittest.TestCase):
    def test_inspection_is_read_only_and_rejects_unrecognized_failures(self):
        with tempfile.TemporaryDirectory() as temporary,redirect_stdout(io.StringIO()):
            root=Path(temporary)
            plan,failed=failed_fixture(root)
            original={str(path.relative_to(root)):job.common.file_sha256(path) for path in root.rglob('*') if path.is_file()}
            with patch.object(job,"load",return_value=plan):
                _,eligible,completed=recovery.inspect(root)
                self.assertEqual(len(eligible),1)
                self.assertEqual(completed,["freeze_predictors"])
                after={str(path.relative_to(root)):job.common.file_sha256(path) for path in root.rglob('*') if path.is_file()}
                self.assertEqual(original,after)
                (root/"tasks"/failed["id"]/"run.log").write_text("KeyError: unrelated failure\n")
                with self.assertRaisesRegex(ValueError,"Unrecognized"):
                    recovery.inspect(root)

    def test_only_owned_ledger_jobs_confirmed_blocked_are_retired(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            (root/"jobs.tsv").write_text("component\tjob_id\tstudy_fingerprint\nclassify_case-hpc\t23478\tfixture\ncollect\t23480\tfixture\n")
            rows=[dict(job_id="23478",name="j4_classify_case-hpc",state="PENDING",reason="DependencyNeverSatisfied"),
                  dict(job_id="22742",name="j1_hroch_search",state="RUNNING",reason="None")]
            self.assertEqual(recovery.blocked_predecessors(root,{"fingerprint":"fixture"},rows),{"classify_case-hpc":"23478"})
            rows[0]["state"]="RUNNING"
            with self.assertRaisesRegex(ValueError,"not confirmed blocked"):
                recovery.blocked_predecessors(root,{"fingerprint":"fixture"},rows)

    def test_replacements_depend_only_on_new_repairs_and_keep_existing_freeze(self):
        plan=dict(tasks=[dict(id="freeze_predictors",kind="freeze",node="case-hpc"),
            *[dict(id=node+str(index),kind="describe",node=node) for node in job.common.NODES for index in range(125)],
            *[dict(id=node+str(index),kind="classify",node=node) for node in job.common.NODES for index in range(2000)]])
        manifest=dict(failed_tasks=[dict(task=dict(node=node,id="repair")) for node in job.common.NODES])
        commands=dict(recovery.commands(Path("/study"),plan,manifest,Path("/study/recovery"),
            {"repair_case-hpc":"10","repair_tars-hpc":"11","classify_case-hpc":"12","classify_tars-hpc":"13"}))
        self.assertEqual(len(commands),5)
        self.assertNotIn("freeze",commands)
        self.assertIn("--dependency=afterok:10:11",commands["classify_case-hpc"])
        self.assertIn("--dependency=afterok:12:13",commands["collect"])
        self.assertIn("--mem=16G",commands["collect"])

    def test_uncertain_submission_preserves_marker_without_cancelling_predecessors(self):
        with tempfile.TemporaryDirectory() as temporary,redirect_stdout(io.StringIO()):
            root=Path(temporary)
            directory=root/recovery.RECOVERY_DIRECTORY
            directory.mkdir(parents=True)
            (directory/"manifest.json").write_text("{}")
            plan=dict(fingerprint="fixture")
            manifest={}
            calls=[]
            def execute(argv,**kwargs):
                if "--test-only" in argv:return SimpleNamespace(stdout="accepted")
                calls.append(argv)
                return SimpleNamespace(stdout="100" if len(calls)==1 else "unknown")
            commands=[("repair",["sbatch","first"]),("classify",["sbatch","second"])]
            with patch.object(recovery,"load_manifest",return_value=(plan,manifest,directory)),\
                 patch.object(recovery,"blocked_predecessors",return_value={}),\
                 patch.object(recovery,"queue_rows",return_value=[]),\
                 patch.object(recovery,"commands",return_value=commands),\
                 patch.object(recovery.subprocess,"run",side_effect=execute):
                with self.assertRaisesRegex(RuntimeError,"Uncertain sbatch"):
                    recovery.submit(root)
                self.assertTrue((directory/"submission_in_progress.json").exists())
                with self.assertRaisesRegex(RuntimeError,"Uncertain recovery submission"):
                    recovery.submit(root,resume_submit=True)
            self.assertEqual(len(calls),2)
            self.assertFalse(any(argv[0]=="scancel" for argv in calls))

    def test_real_failed_metadata_task_recovers_under_original_frozen_fingerprint(self):
        before=job.hashes()
        with tempfile.TemporaryDirectory() as temporary,redirect_stdout(io.StringIO()),threadpool_limits(limits=1):
            root=Path(temporary)/"study"
            plan=job.prepare(root)
            task=next(task for task in plan["tasks"] if task["id"]=="describe_d09_s5_p020")
            with patch.object(job.common,"physical_cpu_selection",return_value=([0],{"validation_only":True})):
                with self.assertRaisesRegex(TypeError,"not supported"):
                    job.run(root,task["id"])
                with patched_preprocessor():
                    job.run(root,task["id"],resume=True)
            job.verify_task(root,plan,task)
            record=job.common.read_json(root/"tasks"/task["id"]/"preprocessing.json")
            self.assertIn("categorical_missing_compatibility",record["preprocessing"])
            self.assertTrue((root/"tasks"/task["id"]/"DONE").exists())
            self.assertFalse((root/"tasks"/task["id"]/"FAILED").exists())
            self.assertEqual(job.hashes(),before)


if __name__=="__main__":
    unittest.main()
