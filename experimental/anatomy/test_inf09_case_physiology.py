import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import nibabel as nib
from computational_assets import file_hash
from test_inf09_browser_case_intake import BrowserCaseIntake
from case_domain_preparation import prepare
from case_vascular_preparation import prepare as vascular
from case_physiology_experiment import run
from numerical_domain_workflow import run as domain
from branch_geometry_workflow import run as geometry

def write(path,obj):path.write_text(json.dumps(obj,allow_nan=False))
def read(path):return json.loads(path.read_text())

class CasePhysiologyTests(unittest.TestCase):
    def test_vascular_grid_to_pulsatile_experiment(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);fixture=BrowserCaseIntake();src,_,_=fixture.fixture(root)
            shape=(32,32,40);aff=np.eye(4);aff[:3,3]=[10,20,30]
            x,y,z=np.indices(shape);mask=((x-16)**2+(y-16)**2<=16)&(z>=5)&(z<35)
            hu=np.where(mask,100,-800).astype(np.int16)
            im=nib.Nifti1Image(hu,aff);im.set_sform(aff,code=1);im.set_qform(None,code=0);im.header.set_xyzt_units("mm");nib.save(im,str(src/"source.nii"))
            for n in ("mask.raw","airspace-labels.raw","airway-candidate.raw"):(src/n).write_bytes(np.zeros(shape,np.uint8).tobytes(order="F"))
            (src/"vascular-labels.raw").write_bytes(mask.astype(np.uint8).tobytes(order="F"))
            (src/"vascular-score.raw").write_bytes((mask.astype(np.uint8)*200).tobytes(order="F"))
            report=read(src/"case-report.json");reg=read(src/"integrated-case.json")
            def asset(n):p=src/n;return {"sha256":file_hash(p),"bytes":p.stat().st_size}
            for n in report["assets"]:
                if n!="integrated-case.json":report["assets"][n]=asset(n)
            ct=report["assets"]["source.nii"]["sha256"]
            report.update(source_sha256=ct,case_id="ct-"+ct)
            vm={"schema":"pulmo.vascular-candidate/1","arterial_venous_identity":"UNRESOLVED","ct_sha256":ct,
                "labels_sha256":asset("vascular-labels.raw")["sha256"],"labelmap_sha256":asset("airspace-labels.raw")["sha256"],
                "airway_mask_sha256":asset("airway-candidate.raw")["sha256"],"grid_shape":list(shape),"stride_vox":[1,1,1],"retained_cells":int(mask.sum()),"threshold":90}
            write(src/"vascular-evidence.json",vm);report["assets"]["vascular-evidence.json"]=asset("vascular-evidence.json")
            reg.update(source_sha256=ct,case_id="ct-"+ct);reg["frames"]["native"]={"shape":list(shape),"voxel_to_ras_mm":aff.tolist()}
            for p in reg["provenance"]:p["sha256"]=report["assets"][p["asset"]]["sha256"]
            write(src/"integrated-case.json",reg);report["assets"]["integrated-case.json"]=asset("integrated-case.json");write(src/"case-report.json",report)
            prepared=root/"prepared";rec=vascular(fixture.archive(root,src),prepared,side="left",interval_mm=2.)
            self.assertEqual(rec["retained_grid_cells"],int(mask.sum()))
            self.assertEqual(rec["arterial_venous_identity"],"UNRESOLVED")
            branch=root/"branches";geometry(prepared/"source/domain-ct.nii",prepared/"source/domain-mask.nii",branch,structure="vascular_candidate",section_parameters={"interval_mm":2.})
            b=read(branch/"branch-graph.json")["branches"][0]
            experiment={"selected_branch_ids":[b["id"]],"viscosity_Pa_s":.0035,"density_kg_m3":1060.,"max_gap_mm":6.,
              "times_s":[0,.1,.2,.3],"inlet_node":b["start"],"pressure_waveform_Pa":None,"flow_waveform_m3_s":[1e-6,2e-6,1e-6,0.],
              "outlets":{str(b["end"]):{"proximal_resistance_Pa_s_m3":2e6,"distal_resistance_Pa_s_m3":3e6,"compliance_m3_Pa":1e-7,"initial_pressure_Pa":3.,"reservoir_pressure_Pa":0.}},"quadratic_losses_Pa_s2_m6":{},"operator_parameters_attested":True}
            cfg={"mode":"haemodynamics","geometry_manifest_sha256":file_hash(branch/"branch-analysis.json"),"experiment":experiment}
            out=root/"result";r=run(prepared,branch,out,cfg);v=read(out/"case-physiology-view.json")
            self.assertEqual(r["source_sha256"],ct);self.assertEqual(v["fields"]["kind"],"waveform")
            np.testing.assert_allclose(v["fields"]["inlet_flow_m3_s"],experiment["flow_waveform_m3_s"],atol=1e-12)
            self.assertLess(v["quality"]["max_step_global_volume_residual_m3"],1e-12)
            self.assertEqual(r["assets"]["case-physiology-view.json"]["sha256"],file_hash(out/"case-physiology-view.json"))
            with self.assertRaisesRegex(ValueError,"Reviewed geometry identity"):run(prepared,branch,root/"bad",{**cfg,"geometry_manifest_sha256":"a"*64})

    def test_linear_and_hyperelastic_source_bound_surface(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);fixture=BrowserCaseIntake();src,_,_=fixture.fixture(root)
            prepared=root/"prepared";prepare(fixture.archive(root,src),prepared,selection="lung",region_label=1,mesh="volume")
            geo=root/"domain";meta=domain(prepared/"source/domain-ct.nii",prepared/"source/domain-mask.nii",geo,structure="lung",volume_mesh=True)
            with np.load(geo/"volume-mesh.npz",allow_pickle=False) as z:x=z["nodes_ras_mm"]
            # Exact manufactured affine expansion prescribed at all nodes.
            c=[{"node_id":i,"component":k,"displacement_mm":float(.01*(p[k]-x[:,k].min()))} for i,p in enumerate(x) for k in range(3)]
            ex={"mesh_asset":"volume-mesh.npz","mesh_sha256":meta["assets"]["volume-mesh.npz"]["sha256"],
                "young_modulus_Pa":10000.,"poisson_ratio":.25,"constraints":c,"tractions":[],"body_force_N_m3":[0,0,0],"operator_material_and_boundary_attested":True}
            for mode in ("linear","hyperelastic"):
                cfg={"mode":mode,"geometry_manifest_sha256":file_hash(geo/"domain.json"),"experiment":dict(ex)}
                if mode=="hyperelastic":cfg["experiment"]["load_steps"]=2
                out=root/mode;run(prepared,geo,out,cfg);v=read(out/"case-physiology-view.json");f=v["fields"]
                self.assertEqual(f["kind"],"solid_surface")
                np.testing.assert_allclose(f["face_J"],1.01**3,atol=1e-8)
                np.testing.assert_allclose(f["displacement_RAS_mm"],.01*(np.array(f["nodes_RAS_mm"])-x.min(axis=0)),atol=1e-10)
                self.assertEqual(len(f["triangles"]),len(f["face_von_mises_Pa"]))
                self.assertFalse(v["clinical_navigation_allowed"])
if __name__=="__main__":unittest.main()
