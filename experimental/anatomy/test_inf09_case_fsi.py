import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import nibabel as nib
from computational_assets import file_hash
from test_inf09_browser_case_intake import BrowserCaseIntake
from test_inf09_fsi import fixture as fsi_fixture
from case_fsi_preparation import prepare
from case_fsi_experiment import run
from case_numerical_study import sensitivity,convergence
from case_domain_preparation import prepare as domain_prepare
from numerical_domain_workflow import run as domain

def write(p,x):p.write_text(json.dumps(x,allow_nan=False))
def read(p):return json.loads(p.read_text())

class CaseFSI(unittest.TestCase):
    def fixture(self,root):
        fixture=BrowserCaseIntake();src,_,_=fixture.fixture(root)
        m,b,fluid,solid,pairs,cfg=fsi_fixture()
        a=np.eye(4)
        for p,data in ((src/"source.nii",np.where(m,-950,40).astype(np.int16)),(root/"tissue.nii",b)):
            im=nib.Nifti1Image(data,a);im.set_sform(a,code=1);im.set_qform(None,code=0);im.header.set_xyzt_units("mm");nib.save(im,str(p))
        for n,data in (("mask.raw",m),("airspace-labels.raw",m),("airway-candidate.raw",m)):
            (src/n).write_bytes(data.tobytes(order="F"))
        report=read(src/"case-report.json");reg=read(src/"integrated-case.json")
        def asset(n):
            p=src/n;return {"sha256":file_hash(p),"bytes":p.stat().st_size}
        for n in report["assets"]:
            if n!="integrated-case.json":report["assets"][n]=asset(n)
        ct=report["assets"]["source.nii"]["sha256"];report.update(source_sha256=ct,case_id="ct-"+ct)
        reg.update(source_sha256=ct,case_id="ct-"+ct)
        reg["frames"]["native"]={"shape":list(m.shape),"voxel_to_ras_mm":a.tolist()}
        for p in reg["provenance"]:p["sha256"]=report["assets"][p["asset"]]["sha256"]
        write(src/"integrated-case.json",reg);report["assets"]["integrated-case.json"]=asset("integrated-case.json");write(src/"case-report.json",report)
        return fixture.archive(root,src),root/"tissue.nii",m,cfg
    def test_coupled_case_and_actual_parameter_reruns(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);archive,tissue,m,cfg=self.fixture(root)
            prepared=root/"prepared"
            rec=prepare(archive,tissue,prepared,roi=[[0,n] for n in m.shape],tissue_sha256=file_hash(tissue),operator_tissue_attested=True)
            self.assertAlmostEqual(rec["interface_area_mm2"],12.)
            interface=read(prepared/"interface.json")
            config={"preparation_sha256":file_hash(prepared/"fsi-preparation.json"),"interface_sha256":rec["interface_sha256"],"experiment":{
                **cfg,"interface_face_pairs":interface["face_pairs"],"fluid_mesh_sha256":rec["domains"]["fluid"]["mesh_sha256"],"solid_mesh_sha256":rec["domains"]["solid"]["mesh_sha256"],"operator_interface_and_material_attested":True}}
            r=run(prepared,root/"coupled",config);self.assertGreater(r["summary"]["peak_displacement_mm"],0)
            self.assertLessEqual(r["summary"]["interface_residual_mm"],cfg["tolerance_mm"])
            v=read(root/"coupled/case-fsi-view.json");self.assertEqual(v["source_sha256"],rec["source_sha256"])
            with self.assertRaisesRegex(ValueError,"identity"):run(prepared,root/"bad",{**config,"interface_sha256":"a"*64})
            s=sensitivity(prepared,root/"sensitivity",{"baseline":config,"perturbations":{"young_modulus_Pa":[8000.,12000.]},"operator_range_attested":True})
            self.assertEqual(s["runs_completed"],3);self.assertFalse(s["uncertainty_certified"])
            self.assertLess(s["parameters"][0]["secant_sensitivity"]["peak_displacement_mm"],0)
    def test_native_mesh_family_flux_comparison(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);archive,_,_,_=self.fixture(root);prep=root/"prepared"
            domain_prepare(archive,prep,selection="airway_lumen",mesh="volume",refinement_factors=(1,2))
            geo=root/"geo";domain(prep/"source/domain-ct.nii",prep/"source/domain-mask.nii",geo,structure="airway_lumen",refinement_factors=[1,2])
            with np.load(geo/"volume-mesh.npz",allow_pickle=False) as z:x=z["nodes_ras_mm"]
            cfg={"geometry_manifest_sha256":file_hash(geo/"domain.json"),"relative_tolerance":.2,"absolute_tolerance_m3_s":1e-12,
                 "experiment":{"planes":[{"name":"in","role":"inlet","point_RAS_mm":[float(x[:,0].min()),0,0],"outward_normal_RAS":[-1,0,0],"pressure_Pa":.1},
                                         {"name":"out","role":"outlet","point_RAS_mm":[float(x[:,0].max()),0,0],"outward_normal_RAS":[1,0,0],"pressure_Pa":.05}],
                              "viscosity_Pa_s":.001,"density_kg_m3":1.,"operator_boundary_attested":True}}
            r=convergence(prep,geo,root/"comparison",cfg);self.assertFalse(r["convergence_certified"])
            self.assertEqual(set(r["finest_pair_flux_checks"]),{"in","out"})
            self.assertEqual(len(read(root/"comparison/convergence.json")["levels"]),2)
if __name__=="__main__":unittest.main()
