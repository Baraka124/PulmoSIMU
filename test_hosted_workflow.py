"""Tests exercise real NIfTI normalization on small manufactured test fixtures only."""
import hashlib
import json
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
            self.assertFalse(first["clinical_navigation_allowed"])
            w.run_case(self.case)
            self.assertEqual(w.status(self.case),first)
            w.transition(self.case,"NORMALIZING")
            w.run_case(self.case)
            self.assertEqual(w.status(self.case)["normalized"],first["normalized"])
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

if __name__=="__main__":
    unittest.main()
