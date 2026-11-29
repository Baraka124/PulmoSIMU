import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import nibabel as nib
import case_domain_preparation as P
from computational_pipeline import execute
from pulmo_automation import OPERATIONS
from test_inf09_browser_case_intake import BrowserCaseIntake

class DomainPreparation(unittest.TestCase):
    def test_occupancy_partial_blocks_and_ct_means(self):
        m=np.ones((5,4,3),np.uint8);ct=np.full(m.shape,-777.)
        c,h,d=P.occupancy(m,ct,(2,3,2))
        self.assertEqual(c.shape,(3,2,2));self.assertEqual(d,12)
        self.assertEqual(c.sum(),60);self.assertEqual(c[-1,-1,-1],1)
        np.testing.assert_allclose(h,-777)
    def test_native_roi_and_real_gated_mesh(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);fixture=BrowserCaseIntake();src,hu,a=fixture.fixture(root)
            archive=fixture.archive(root,src)
            out=root/"prepared";r=P.prepare(archive,out,selection="lung",region_label=1,mesh="volume",refinement_factors=(1,2))
            self.assertEqual(r["state"],"PLAN_PREPARED_APPROVAL_REQUIRED")
            self.assertEqual(r["native_candidate_voxels"],27)
            self.assertEqual(r["resolution"]["relative_volume_error"],0)
            plan=json.loads((out/"execution-plan.json").read_text())
            work=root/"work";rev="a"*64
            pending=execute(plan,out/"source",work,OPERATIONS,engine_revision=rev)
            self.assertEqual(pending["stages"]["domain"]["state"],"WAITING_APPROVAL")
            approvals={"domain":pending["stages"]["domain"]["execution_key"]}
            result=execute(plan,out/"source",work,OPERATIONS,engine_revision=rev,approvals=approvals)
            self.assertTrue(result["all_completed"])
            meta=json.loads((work/"stages/domain/package/domain.json").read_text())
            self.assertFalse(meta["solver_ready"])
            self.assertEqual(len(meta["refinement_family"]),2)
            self.assertAlmostEqual(meta["volume_quality"]["volume_mm3"],27*6)
            for level in meta["refinement_family"]:self.assertAlmostEqual(level["quality"]["volume_mm3"],162)
            roi=P.prepare(archive,root/"roi",selection="lung",roi=[[2,4],[3,6],[1,4]])
            self.assertEqual(roi["native_candidate_voxels"],18)
            self.assertTrue(roi["touches_crop_boundary"])
            self.assertAlmostEqual(roi["retained_fraction"],2/3)
    def test_airway_plan_and_bounded_refusal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);fixture=BrowserCaseIntake();src,_,_=fixture.fixture(root);archive=fixture.archive(root,src)
            r=P.prepare(archive,root/"air",selection="airway_lumen",mesh="surface",differential=True)
            self.assertEqual(set(r["operations"]),{"branch_geometry","differential_geometry","numerical_domain"})
            self.assertEqual(r["resolution"]["method"],"native exact crop")
            with patch.object(P,"MAX_GRID",10):
                r=P.prepare(archive,root/"blocked",selection="lung")
            self.assertEqual(r["state"],"PREPARATION_REQUIRED")
            self.assertFalse((root/"blocked/execution-plan.json").exists())
            with self.assertRaises(ValueError):P.prepare(archive,root/"invalid",selection="airway_lumen",allow_coarsening=True)
if __name__=="__main__":unittest.main()
