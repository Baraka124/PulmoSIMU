import json
from pathlib import Path
import tempfile
import unittest
import nibabel as nib
import numpy as np
from computational_assets import file_hash
from test_inf09_browser_case_intake import BrowserCaseIntake
from case_domain_preparation import prepare
from branch_geometry_workflow import run as geometry
from case_airway_experiment import run

class CaseAirwayExperiment(unittest.TestCase):
    def test_native_tube_to_measured_branch_and_pressure_flow(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);fixture=BrowserCaseIntake();src,_,_=fixture.fixture(root)
            shape=(32,32,40);aff=np.eye(4)
            x,y,z=np.indices(shape);mask=((x-16)**2+(y-16)**2<=16)&(z>=5)&(z<35)
            hu=np.where(mask,-950,40).astype(np.int16)
            im=nib.Nifti1Image(hu,aff);im.set_sform(aff,code=1);im.set_qform(None,code=0);im.header.set_xyzt_units("mm");nib.save(im,str(src/"source.nii"))
            for n in ("mask.raw","airspace-labels.raw","airway-candidate.raw"):(src/n).write_bytes(mask.astype(np.uint8).tobytes(order="F"))
            report=json.loads((src/"case-report.json").read_text());registry=json.loads((src/"integrated-case.json").read_text())
            for name in report["assets"]:
                if name=="integrated-case.json":continue
                p=src/name;report["assets"][name]={"sha256":file_hash(p),"bytes":p.stat().st_size}
            ct=report["assets"]["source.nii"]["sha256"]
            report.update(source_sha256=ct,case_id="ct-"+ct)
            registry.update(source_sha256=ct,case_id="ct-"+ct);registry["frames"]["native"]={"shape":list(shape),"voxel_to_ras_mm":aff.tolist()}
            for p in registry["provenance"]:p["sha256"]=report["assets"][p["asset"]]["sha256"]
            rp=src/"integrated-case.json";rp.write_text(json.dumps(registry));report["assets"][rp.name]={"sha256":file_hash(rp),"bytes":rp.stat().st_size}
            (src/"case-report.json").write_text(json.dumps(report))
            prepared=root/"prepared";receipt=prepare(fixture.archive(root,src),prepared,selection="airway_lumen",mesh="none",section_parameters={"radius_mm":8.,"interval_mm":2.})
            self.assertEqual(receipt["state"],"PLAN_PREPARED_APPROVAL_REQUIRED")
            branch=root/"branches";geometry(prepared/"source/domain-ct.nii",prepared/"source/domain-mask.nii",branch,structure="airway_lumen",section_parameters={"radius_mm":8.,"interval_mm":2.})
            graph=json.loads((branch/"branch-graph.json").read_text());self.assertEqual(len(graph["branches"]),1)
            b=graph["branches"][0]
            config={"branch_manifest_sha256":file_hash(branch/"branch-analysis.json"),"experiment":{"selected_branch_ids":[b["id"]],"pressures_Pa":{str(b["start"]):1.,str(b["end"]):0.},"injections_m3_s":{},"max_gap_mm":6.,"viscosity_Pa_s":1.8e-5,"density_kg_m3":1.2,"operator_selection_attested":True}}
            out=root/"result";r=run(prepared,branch,out,config)
            self.assertEqual(r["source_sha256"],ct);self.assertLess(abs(r["quality"]["power_balance_residual_W"]),1e-12)
            data=json.loads((out/"steady-flow.json").read_text());self.assertGreater(data["edges"][0]["flow_m3_s"],0)
            self.assertEqual(data["edges"][0]["pressure_drop_Pa"],1.)
            with self.assertRaisesRegex(ValueError,"Reviewed branch identity"):
                run(prepared,branch,root/"bad",{**config,"branch_manifest_sha256":"a"*64})
if __name__=="__main__":unittest.main()
