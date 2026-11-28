import unittest
import tempfile
from pathlib import Path
import numpy as np
import nibabel as nib
from mini_transient_assembly import assemble
from transient_fem import solve
from stokes_fem import solve as steady
from tetrahedral_domain import build
from numerical_domain_workflow import run as domain
from transient_fem_workflow import run

class TransientFEMTests(unittest.TestCase):
    def fixture(self):
        m=np.zeros((7,5,5),dtype=np.uint8);m[1:6,1:4,1:4]=1
        x,t,f,_,_=build(m,np.eye(4))
        patches=[{"name":name,"role":role,"pressure_Pa":0.,"face_ids":np.flatnonzero(np.all(x[f,0]==pos,axis=1)).tolist()}
            for name,role,pos in (("left","inlet",x[:,0].min()),("right","outlet",x[:,0].max()))]
        return m,x,t,f,patches

    def test_consistent_mass(self):
        x=np.array([[0.,0,0],[1,0,0],[0,1,0],[0,0,1]])
        t=np.array([[0,1,2,3]]);f=np.array([[1,2,3],[0,3,2],[0,1,3],[0,2,1]])
        A,B,M,G,H,vol,av=assemble(x,t,f,.001)
        u=np.zeros(15);u[:12:3]=1
        self.assertAlmostEqual(u@(M@u),1/6)
        self.assertAlmostEqual(M[0,12],256/20160)
        self.assertAlmostEqual(M[12,12],256**2*16/39916800)
        self.assertTrue(np.all(np.linalg.eigvalsh(M.toarray())>0))

    def test_rest(self):
        _,x,t,f,p=self.fixture()
        for patch in p:patch["pressure_Pa"]=2.
        a,r=solve(x,t,f,p,[0,.01,.02],{"left":[2,2,2],"right":[2,2,2]},viscosity_Pa_s=.001,density_kg_m3=10.)
        np.testing.assert_allclose(a["node_velocity_RAS_m_s"],0,atol=1e-8)
        np.testing.assert_allclose(a["node_pressure_Pa"],2,atol=1e-8)
        self.assertLess(r["max_step_energy_residual_J"],1e-12)

    def test_startup_and_steady_limit(self):
        _,x,t,f,p=self.fixture()
        a,r=solve(x,t,f,p,[0,.0001,.01,.1,1.,2.],{"left":[0,.001,.001,.001,.001,.001],"right":[0]*6},viscosity_Pa_s=.001,density_kg_m3=10.)
        flows=[v["patch_flux_m3_s"]["right"] for v in r["samples"]]
        self.assertEqual(flows[0],0)
        self.assertGreater(flows[-1],flows[1])
        p[0]["pressure_Pa"]=.001
        _,q=steady(x,t,f,p,viscosity_Pa_s=.001,density_kg_m3=10.)
        self.assertLess(abs(flows[-1]/q["patches"][1]["outward_flux_m3_s"]-1),.02)
        self.assertLess(r["max_global_flux_residual_m3_s"],1e-14)
        self.assertLess(r["max_step_energy_residual_J"],1e-12)
        self.assertGreater(r["samples"][1]["backward_euler_numerical_dissipation_J"],0)

    def test_nonlinear_transient(self):
        _,x,t,f,p=self.fixture()
        a,r=solve(x,t,f,p,[0,.01,.02],{"left":[0,.02,.02],"right":[0,0,0]},viscosity_Pa_s=.001,density_kg_m3=10.,nonlinear=True)
        self.assertEqual(r["model"],"transient_navier_stokes")
        self.assertGreater(r["samples"][-1]["patch_flux_m3_s"]["right"],0)
        self.assertLess(r["max_step_energy_residual_J"],1e-12)
        self.assertTrue(np.isfinite(a["wall_shear_magnitude_Pa"]).all())

    def test_workflow_and_initial_guard(self):
        m,x,t,f,p=self.fixture()
        with self.assertRaisesRegex(ValueError,"Initial rest"):
            solve(x,t,f,p,[0,1],{"left":[1,1],"right":[0,0]},viscosity_Pa_s=.001,density_kg_m3=10.)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for name,data in (("ct",np.zeros(m.shape,dtype=np.int16)),("mask",m)):
                im=nib.Nifti1Image(data,np.eye(4));im.header.set_xyzt_units("mm");im.set_sform(np.eye(4),code=1)
                nib.save(im,str(root/(name+".nii")))
            meta=domain(root/"ct.nii",root/"mask.nii",root/"domain",structure="airway_lumen")
            c={"mesh_asset":"volume-mesh.npz","mesh_sha256":meta["assets"]["volume-mesh.npz"]["sha256"],"patches":p,
                "times_s":[0,.01],"pressure_waveforms_Pa":{"left":[0,.001],"right":[0,0]},"flow_model":"stokes",
                "viscosity_Pa_s":.001,"density_kg_m3":10.,"operator_boundary_attested":True}
            r=run(root/"domain",root/"out",c)
            self.assertEqual(r["time_samples"],2)
            self.assertFalse(r["clinical_navigation_allowed"])
            with np.load(root/"out"/"transient-fem-fields.npz",allow_pickle=False) as z:
                self.assertEqual(z["node_velocity_RAS_m_s"].shape,(2,len(x),3))
            c["mesh_sha256"]="0"*64
            with self.assertRaisesRegex(ValueError,"identity"):run(root/"domain",root/"bad",c)
