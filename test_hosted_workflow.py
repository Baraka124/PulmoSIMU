"""Tests exercise real NIfTI normalization on small manufactured test fixtures only."""
import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4
import numpy as np
import nibabel as nib
import hosted_workflow as w

class Workflow(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.case=self.root/str(uuid4())/str(uuid4())
        self.case.mkdir(parents=True)
        image=nib.Nifti1Image(np.full((4,5,6),-700,dtype=np.int16),np.diag([1.,1.,2.,1.]))
        image.header.set_xyzt_units("mm")
        image.set_sform(image.affine,code=1)
        image.set_qform(None,code=0)
        p=self.case/"fixture.nii"
        nib.save(image,str(p))
        p.rename(self.case/"source.bin")
        raw=(self.case/"source.bin").read_bytes()
        self.receipt={"schema":"pulmo.case-receipt/1","case_id":self.case.name,
            "source":{"kind":"nifti_candidate","bytes":len(raw),"sha256":hashlib.sha256(raw).hexdigest()},
            "ct_quantity_declaration":"HU"}
        self.write_receipt()
    def write_receipt(self):
        (self.case/"receipt.json").write_text(json.dumps(self.receipt))
    def test_normalization_and_recovery(self):
        with patch.object(w,"WORK_RESERVE",1024):
            w.run_case(self.case)
            first=w.status(self.case)
            self.assertEqual(first["state"],"NORMALIZED_REVIEW_PENDING")
            self.assertEqual(first["normalized"]["shape"],[4,5,6])
            self.assertEqual(first["normalized"]["spacing_mm"],[1.,1.,2.])
            self.assertEqual(first["normalized"]["intensity_range"],[-700.,-700.])
            q=first["normalized"]["quality"]
            self.assertEqual(q["source_sha256"],first["normalized"]["sha256"])
            self.assertEqual(q["voxel_count"],120)
            self.assertFalse(q["deidentification_certified"])
            self.assertFalse(first["clinical_navigation_allowed"])
            w.run_case(self.case)
            self.assertEqual(w.status(self.case),first)
            w.transition(self.case,"NORMALIZING")
            w.run_case(self.case)
            self.assertEqual(w.status(self.case)["normalized"],first["normalized"])
    def test_mismatched_qc_blocks_recovery(self):
        with patch.object(w,"WORK_RESERVE",1024):
            w.run_case(self.case)
            path=self.case/"normalized"/"intake.json"
            report=json.loads(path.read_text())
            report["normalized"]["quality"]["source_sha256"]="0"*64
            path.write_text(json.dumps(report))
            w.transition(self.case,"NORMALIZING")
            w.run_case(self.case)
            self.assertEqual(w.status(self.case)["state"],"NORMALIZATION_FAILED")
    def test_tampered_source(self):
        with (self.case/"source.bin").open("ab") as f: f.write(b"tampered")
        w.run_case(self.case)
        self.assertEqual(w.status(self.case)["state"],"NORMALIZATION_FAILED")
        self.assertFalse((self.case/"normalized").exists())
    def test_missing_hu(self):
        self.receipt.pop("ct_quantity_declaration")
        self.write_receipt()
        w.run_case(self.case)
        self.assertEqual(w.status(self.case)["state"],"AWAITING_HU_DECLARATION")
    def test_storage_block(self):
        with patch.object(w,"WORK_RESERVE",10**15):
            w.run_case(self.case)
        self.assertEqual(w.status(self.case)["state"],"WAITING_STORAGE")

class Dispatch(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root=Path(tmp.name)
        self.case=root/"new-case"
        self.case.mkdir()
        (self.case/"receipt.json").touch()
        self.old=root/"old-case"
        self.old.mkdir()
        self.job=self.old/"experiment"
        self.job.mkdir()
        (self.job/"request.json").touch()
        os.utime(self.case/"receipt.json",ns=(2000000000,2000000000))
        os.utime(self.job/"request.json",ns=(1000000000,1000000000))

    def test_old_experiment_not_starved_by_new_intake(self):
        with patch.object(w,"run_case") as normal, patch.object(w.experiments,"run_job") as execute, patch.object(w.experiments,"job_status",return_value={"state":"RESULT_REVIEW_PENDING"}):
            w.dispatch([self.case],[(self.old,self.job)])
            execute.assert_called_once_with(self.old,self.job)
            normal.assert_not_called()

    def test_storage_blocked_experiment_does_not_block_normalization(self):
        with patch.object(w,"run_case") as normal, patch.object(w,"status",return_value={"state":"RECEIVED_UNVALIDATED"}), patch.object(w.experiments,"run_job") as execute, patch.object(w.experiments,"job_status",return_value={"state":"WAITING_STORAGE"}):
            w.dispatch([self.case],[(self.old,self.job)])
            execute.assert_called_once_with(self.old,self.job)
            normal.assert_called_once_with(self.case)

    def test_older_case_runs_before_new_experiment(self):
        os.utime(self.case/"receipt.json",ns=(1,1))
        with patch.object(w,"status",return_value={"state":"ANATOMY_QUEUED"}), patch.object(w.anatomy,"run_case") as anatomy_run, patch.object(w.experiments,"run_job") as execute:
            w.dispatch([self.case],[(self.old,self.job)])
            anatomy_run.assert_called_once_with(self.case)
            execute.assert_not_called()

if __name__=="__main__":
    unittest.main()
