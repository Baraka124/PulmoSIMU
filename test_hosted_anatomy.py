"""Manufactured fixtures test geometry only; no model inference is mocked as clinical data."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4
import numpy as np
import nibabel as nib
import hosted_anatomy as g
import hosted_anatomy_runner as r
import hosted_workflow as w
from fastapi import HTTPException

class Geometry(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.ct=self.root/"ct.nii";self.mask=self.root/"mask.nii.gz"
        a=np.diag([1.,1.,1.5,1.]);a[:3,3]=[3.,7.,-9.]
        data=np.zeros((16,16,16),dtype=np.uint8)
        data[5:10,5:10,3:13]=1
        for path,arr in [(self.ct,np.full(data.shape,-700,dtype=np.int16)),(self.mask,data)]:
            im=nib.Nifti1Image(arr,a);im.header.set_xyzt_units("mm");im.set_sform(a,code=1);im.set_qform(None,code=0)
            nib.save(im,str(path))
    def test_exact_crop(self):
        out=self.root/"package"
        report=g.geometry(self.ct,self.mask,out)
        self.assertEqual(report["crop_bounds_ijk"],[(4,11),(4,11),(2,14)])
        self.assertEqual(report["crop_voxel_to_ras_mm"][2][3],-6.)
        self.assertFalse(report["resampling"])
        self.assertFalse(report["solver_ready"])
        self.assertTrue((out/"airway-surface/airway.glb").is_file())
        self.assertTrue((out/"airway.nii.gz").is_file())
        self.assertEqual(report["domain"]["state"],"REVIEW_PENDING")
        self.assertTrue((out/"domain/volume-mesh.npz").is_file())
    def test_boundary_face_index_and_fem_handoff(self):
        from hosted_experiments import queue,job_dir,run_job,job_status,verify_result
        import hosted_experiments as ex
        case=self.root/"owner"/"case";case.mkdir(parents=True)
        out=case/"anatomy";report=g.geometry(self.ct,self.mask,out)
        index=w.read(out/"domain"/"boundary-face-index.json")
        self.assertEqual(index["mesh_sha256"],w.sha(out/"domain"/"volume-mesh.npz"))
        z=np.asarray(index["centroid_ras_mm"])[:,2]
        lo=np.flatnonzero(np.isclose(z,z.min())).tolist();hi=np.flatnonzero(np.isclose(z,z.max())).tolist()
        self.assertTrue(lo and hi)
        req={"normalized_sha256":w.sha(self.ct)}
        w.atomic(out/"anatomy-receipt.json",{"schema":"pulmo.hosted-anatomy/1","request":req,"assets":r.inventory(out)})
        summary=r.verify_package(out,req)
        data={"mode":"fluid_fem","parent_experiment_id":None,"parent_sha256":w.sha(out/"domain"/"domain.json"),
            "review_attested":True,"parameters":{"mesh_asset":"volume-mesh.npz","mesh_sha256":index["mesh_sha256"],
            "patches":[{"name":"fixture inlet","role":"inlet","face_ids":lo,"pressure_Pa":.001},
                       {"name":"fixture outlet","role":"outlet","face_ids":hi,"pressure_Pa":0.}],
            "viscosity_Pa_s":1.8e-5,"density_kg_m3":1.2,"operator_boundary_attested":True}}
        with patch.object(ex,"enabled",return_value=True),patch.object(ex,"verified_anatomy",return_value=summary):
            q=queue(case,data);job=job_dir(case,q["experiment_id"]);run_job(case,job)
            self.assertEqual(job_status(job)["state"],"RESULT_REVIEW_PENDING")
            self.assertIn("stokes-fields.npz",verify_result(job)["assets"])

    def test_regional_geometry_source_lineage(self):
        import hosted_regions as regions
        output=self.root/"region"
        result=regions.one(self.ct,self.mask,output,"pulmonary_artery")
        self.assertEqual(result["ct_sha256"],w.sha(self.ct))
        self.assertEqual(result["mask_sha256"],w.sha(self.mask))
        self.assertEqual(result["structure"],"pulmonary_artery")
        self.assertTrue((output/"mask.nii.gz").is_file())
        self.assertFalse(result["clinical_navigation_allowed"])
        self.assertEqual(w.read(output/"domain"/"domain.json")["structure"],"pulmonary_artery")

    def test_grid_budget(self):
        with patch.object(g,"MAX_GRID",1):
            report=g.geometry(self.ct,self.mask,self.root/"package")
        self.assertEqual(report["domain"],{"state":"BLOCKED","reason":"GRID_BUDGET"})
    def test_provider_off(self):
        with patch.dict("os.environ",{},clear=True):
            self.assertIsNone(r.provider())
            with self.assertRaises(HTTPException) as e:
                r.approval(self.root,"a"*64)
            self.assertEqual(e.exception.status_code,503)
    def test_package_tamper(self):
        out=self.root/"package"
        g.geometry(self.ct,self.mask,out)
        req={"normalized_sha256":w.sha(self.ct)}
        w.atomic(out/"anatomy-receipt.json",{"schema":"pulmo.hosted-anatomy/1","request":req,"assets":r.inventory(out)})
        r.verify_package(out,req)
        (out/"airway.nii.gz").write_bytes(b"bad")
        with self.assertRaises(ValueError):
            r.verify_package(out,req)

if __name__=="__main__":
    unittest.main()
