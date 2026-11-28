import unittest
import tempfile
from pathlib import Path
import numpy as np
import nibabel as nib
from computational_assets import file_hash
from computational_pipeline import execute,compile_plan
from pulmo_automation import run

REV="a"*64
def stage(id,operation,inputs,parameters=None):
    return {"id":id,"operation":operation,"inputs":inputs,"parameters":parameters or {}}

def fixture(root):
    p=root/"sources";p.mkdir();s=p/"source.txt";s.write_text("source")
    calls=[]
    def copy(i,out,params):
        calls.append(params);out.mkdir()
        (out/"data.txt").write_text(i["file"].read_text()+params.get("suffix",""))
    ops={"copy":{"inputs":["file"],"approval":False,"run":copy},
         "reviewed":{"inputs":["file"],"approval":True,"run":copy}}
    plan={"schema":"pulmo.execution-plan/1","case_id":"case-a","sources":{"original":{"path":"source.txt","sha256":file_hash(s)}},
          "stages":[stage("last","copy",{"file":{"stage":"middle","asset":"data.txt"}}),
                    stage("middle","reviewed",{"file":{"stage":"first","asset":"data.txt"}},{"suffix":"-reviewed","hash":{"$sha256":{"input":"file"}}}),
                    stage("first","copy",{"file":{"source":"original"}})]}
    return p,plan,ops,calls

class PipelineTests(unittest.TestCase):
    def test_gate_resume_and_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);p,plan,ops,calls=fixture(root);w=root/"workspace"
            r=execute(plan,p,w,ops,engine_revision=REV)
            self.assertEqual(r["stages"]["first"]["state"],"COMPLETED")
            self.assertEqual(r["stages"]["middle"]["state"],"WAITING_APPROVAL")
            self.assertEqual(r["stages"]["last"]["state"],"WAITING_DEPENDENCY")
            self.assertEqual(len(calls),1)
            approval={"middle":r["stages"]["middle"]["execution_key"]}
            r=execute(plan,p,w,ops,engine_revision=REV,approvals=approval)
            self.assertTrue(r["all_completed"])
            self.assertTrue(r["stages"]["first"]["reused"])
            self.assertEqual(calls[1]["hash"],file_hash(p/"source.txt"))
            self.assertEqual(len(calls),3)
            r=execute(plan,p,w,ops,engine_revision=REV,approvals=approval)
            self.assertTrue(all(v["reused"] for v in r["stages"].values()))
            self.assertEqual(len(calls),3)
            with self.assertRaisesRegex(ValueError,"revision"):execute(plan,p,w,ops,engine_revision="b"*64,approvals=approval)
            (w/"stages"/"first"/"package"/"data.txt").write_text("tampered")
            with self.assertRaisesRegex(ValueError,"integrity"):execute(plan,p,w,ops,engine_revision=REV,approvals=approval)
    def test_cycle_and_source_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);p,plan,ops,calls=fixture(root)
            plan["stages"][2]["inputs"]={"file":{"stage":"last","asset":"data.txt"}}
            with self.assertRaisesRegex(ValueError,"Cyclic"):compile_plan(plan,ops)
            plan["stages"][2]["inputs"]={"file":{"source":"original"}}
            (p/"source.txt").write_text("changed")
            with self.assertRaisesRegex(ValueError,"Source integrity"):execute(plan,p,root/"work",ops,engine_revision=REV)
    def test_failed_stage_does_not_publish_and_can_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);p,plan,ops,calls=fixture(root);w=root/"workspace"
            original=ops["copy"]["run"]
            def fail(i,out,params):
                out.mkdir();(out/"partial").write_text("incomplete");raise RuntimeError("test failure")
            ops["copy"]["run"]=fail
            r=execute(plan,p,w,ops,engine_revision=REV)
            self.assertEqual(r["stages"]["first"]["state"],"FAILED")
            self.assertFalse((w/"stages"/"first").exists())
            ops["copy"]["run"]=original
            r=execute(plan,p,w,ops,engine_revision=REV)
            self.assertEqual(r["stages"]["middle"]["state"],"WAITING_APPROVAL")
    def test_real_intake_and_domain(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);p=root/"sources";p.mkdir();w=root/"work"
            shape=(6,6,6);mask=np.zeros(shape,dtype=np.uint8);mask[1:4,1:4,1:4]=1
            for name,data in (("ct",np.full(shape,-750,dtype=np.int16)),("mask",mask)):
                im=nib.Nifti1Image(data,np.eye(4));im.header.set_xyzt_units("mm");im.set_sform(np.eye(4),code=1)
                nib.save(im,str(p/(name+".nii")))
            plan={"schema":"pulmo.execution-plan/1","case_id":"real-case",
                "sources":{k:{"path":k+".nii","sha256":file_hash(p/(k+".nii"))} for k in ("ct","mask")},
                "stages":[stage("intake","intake",{"image":{"source":"ct"}},{"study_id":"12345678-1234-4234-8234-123456789abc","modality":"CT","quantity":"HU"}),
                    stage("mesh","numerical_domain",{"ct":{"stage":"intake","asset":"source.nii"},"mask":{"source":"mask"}},{"structure":"RUL"})]}
            r=run(plan,p,w)
            self.assertEqual(r["stages"]["intake"]["state"],"COMPLETED")
            self.assertEqual(r["stages"]["mesh"]["state"],"WAITING_APPROVAL")
            r=run(plan,p,w,approvals={"mesh":r["stages"]["mesh"]["execution_key"]})
            self.assertTrue(r["all_completed"],r)
            self.assertTrue((w/"stages"/"mesh"/"package"/"volume-mesh.npz").exists())
