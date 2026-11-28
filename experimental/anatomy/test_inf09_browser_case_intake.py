import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
import numpy as np
import nibabel as nib
from browser_case_intake import ASSETS,prepare
from computational_assets import file_hash
from computational_pipeline import compile_plan
from pulmo_automation import OPERATIONS

class BrowserCaseIntake(unittest.TestCase):
    def fixture(self,root):
        src=root/"fixture";src.mkdir()
        affine=np.diag([-1.,2.,3.,1.]);affine[:3,3]=[20,30,40]
        hu=np.arange(8**3,dtype=np.int16).reshape((8,8,8),order="F")-1000
        im=nib.Nifti1Image(hu,affine);im.set_sform(affine,code=1);im.set_qform(None,code=0);im.header.set_xyzt_units("mm");nib.save(im,str(src/"source.nii"))
        mask=np.zeros(hu.shape,np.uint8);mask[2:5,3:6,1:4]=1
        for n in ASSETS-{"source.nii","integrated-case.json"}:
            (src/n).write_bytes(mask.tobytes(order="F") if n in {"mask.raw","airspace-labels.raw","airway-candidate.raw"} else b"{}")
        assets={p.name:{"sha256":file_hash(p),"bytes":p.stat().st_size} for p in src.iterdir()}
        ct=assets["source.nii"]["sha256"]
        reg={"schema":"pulmo.integrated-case/1","case_id":"ct-"+ct,"source_sha256":ct,"solver_ready":False,"clinical_navigation_allowed":False,
            "frames":{"native":{"shape":list(hu.shape),"voxel_to_ras_mm":affine.tolist()}},
            "provenance":[{"asset":n,"sha256":m["sha256"],"parents":[]} for n,m in assets.items()]}
        (src/"integrated-case.json").write_text(json.dumps(reg))
        p=src/"integrated-case.json";assets[p.name]={"sha256":file_hash(p),"bytes":p.stat().st_size}
        (src/"case-report.json").write_text(json.dumps({"schema":"pulmo.local-computational-case/1","case_id":"ct-"+ct,"source_sha256":ct,"processing_profile":"GEO-C08","clinical_navigation_allowed":False,"assets":assets}))
        return src,hu,affine
    def archive(self,root,src,extra=None):
        out=root/"case.tar"
        with tarfile.open(out,"w") as tar:
            for p in src.iterdir():tar.add(p,arcname=p.name)
            if extra:
                m=tarfile.TarInfo(extra);m.size=1;tar.addfile(m,io.BytesIO(b"x"))
        return out
    def test_verified_crop_and_gated_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);src,hu,a=self.fixture(root);archive=self.archive(root,src)
            out=root/"prepared";r=prepare(archive,out,selection="airway_lumen")
            self.assertEqual(r["state"],"PLAN_PREPARED_APPROVAL_REQUIRED")
            self.assertFalse(r["solver_ready"])
            plan=json.loads((out/"execution-plan.json").read_text());order=compile_plan(plan,OPERATIONS)
            self.assertTrue(OPERATIONS[order[0]["operation"]]["approval"])
            ct=nib.load(str(out/"source/candidate-ct.nii"));mask=nib.load(str(out/"source/candidate-mask.nii"))
            np.testing.assert_array_equal(np.asarray(ct.dataobj),hu[1:6,2:7,0:5])
            np.testing.assert_allclose(ct.affine[:3,3],a[:3,:3]@[1,2,0]+a[:3,3])
            self.assertEqual(int(np.asarray(mask.dataobj).sum()),27)
    def test_tamper_and_unknown_members_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);src,_,_=self.fixture(root)
            with self.assertRaisesRegex(ValueError,"Unexpected archive entry"):
                prepare(self.archive(root,src,"../bad"),root/"rejected")
            (src/"mask.raw").write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError,"Asset integrity mismatch"):
                prepare(self.archive(root,src),root/"rejected")
            self.assertFalse((root/"rejected").exists())
if __name__=="__main__":unittest.main()
