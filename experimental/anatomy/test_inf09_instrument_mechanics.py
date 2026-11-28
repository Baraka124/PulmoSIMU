import unittest
import tempfile
import json
from pathlib import Path
import numpy as np
import nibabel as nib
from computational_assets import file_hash
from instrument_mechanics import solve,sample
from instrument_mechanics_workflow import run

class InstrumentTests(unittest.TestCase):
    def fixture(self):
        field=np.broadcast_to(np.arange(12)[None,:,None]-8.,(12,12,12)).copy()
        x=np.column_stack([np.arange(2.,8.),np.full(6,5.),np.full(6,5.)])
        cfg={"rest_segment_mm":1.,"axial_rigidity_N":10.,"bending_rigidity_N_mm2":.1,
             "radius_mm":.5,"contact_stiffness_N_mm":1.,"friction_coefficient":.2,
             "sliding_velocity_RAS_mm_s":[1,0,0],"tip_force_RAS_N":[0,0,0],"max_iterations":500}
        return field,x,cfg
    def test_linear_field_gradient(self):
        i,j,k=np.indices((5,5,5))
        field=2*i+6*j-4*k
        v,g=sample(field,np.array([[1.2,3.4,2.2]]),np.array([1.,2.,1.]))
        np.testing.assert_allclose(v,2*1.2+3*3.4-4*2.2)
        np.testing.assert_allclose(g,[[2,3,-4]],atol=1e-12)
    def test_unloaded_rest_and_axial_load(self):
        f,x,c=self.fixture()
        a,q=solve(f,np.eye(4),x,**c)
        np.testing.assert_allclose(a["centerline_RAS_mm"],x,atol=1e-12)
        self.assertEqual(q["contact_samples_active"],0)
        self.assertEqual(q["bending_energy_N_mm"],0)
        c["tip_force_RAS_N"]=[.02,0,0]
        a,q=solve(f,np.eye(4),x,**c)
        self.assertGreater(a["centerline_RAS_mm"][-1,0],x[-1,0])
        self.assertLess(q["max_free_equilibrium_residual_N"],1e-5)
        np.testing.assert_allclose(a["clamp_reaction_RAS_N"].sum(axis=0),[-.02,0,0],atol=3e-5)
    def test_contact_and_friction(self):
        f,x,c=self.fixture()
        f=f+2.6
        a,q=solve(f,np.eye(4),x,**c)
        self.assertGreater(q["contact_samples_active"],0)
        self.assertLess(a["centerline_RAS_mm"][-1,1],x[-1,1])
        contact=a["contact_force_on_instrument_RAS_N"];friction=a["sliding_friction_estimate_RAS_N"]
        self.assertLess(contact[:,1].sum(),0)
        np.testing.assert_allclose(friction[:,0],-.2*np.linalg.norm(contact,axis=1),atol=1e-12)
        np.testing.assert_allclose(np.sum(contact*friction,axis=1),0,atol=1e-12)
        self.assertFalse(q["sliding_friction_in_equilibrium"])
    def test_workflow_and_integrity(self):
        f,x,c=self.fixture()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);pkg=root/"geometry";pkg.mkdir()
            p=pkg/"signed-distance-mm.nii";im=nib.Nifti1Image(f.astype(np.float32),np.eye(4));im.header.set_xyzt_units("mm");im.set_sform(np.eye(4),code=1);nib.save(im,str(p))
            h=file_hash(p);index=pkg/"geometry.json"
            index.write_text(json.dumps({"schema":"pulmo.differential-geometry-package/1","structure":"airway_lumen",
                "shape":list(f.shape),"voxel_to_ras_mm":np.eye(4).tolist(),"ct_sha256":"a"*64,"mask_sha256":"b"*64,
                "assets":{p.name:{"bytes":p.stat().st_size,"sha256":h}}}))
            c.update(geometry_manifest_sha256=file_hash(index),field_sha256=h,initial_RAS_mm=x.tolist(),operator_instrument_and_pose_attested=True)
            r=run(pkg,root/"out",c)
            self.assertEqual(len(r["assets"]),2)
            self.assertFalse(r["clinical_navigation_allowed"])
            c["field_sha256"]="0"*64
            with self.assertRaisesRegex(ValueError,"integrity"):run(pkg,root/"bad",c)
