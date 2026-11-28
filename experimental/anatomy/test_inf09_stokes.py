import unittest
import tempfile
import json
from pathlib import Path
import numpy as np
import nibabel as nib
from tetrahedral_domain import build
from fluid_boundary_conditions import prepare
from stokes_fem import solve
from numerical_domain_workflow import run as domain
from stokes_workflow import run

def patches(x,f,p0,p1):
    return [{"name":name,"role":role,"face_ids":np.flatnonzero(np.all(x[f,0]==pos,axis=1)).tolist(),"pressure_Pa":p}
      for name,role,pos,p in (("left","inlet",x[:,0].min(),p0),("right","outlet",x[:,0].max(),p1))]

class StokesTests(unittest.TestCase):
    def fixture(self):
        m=np.zeros((8,5,5),dtype=np.uint8);m[1:7,1:4,1:4]=1
        x,t,f,_,_=build(m,np.eye(4))
        return m,x,t,f
    def compute(self,x,t,f,p0,p1):
        return solve(x,t,f,patches(x,f,p0,p1),viscosity_Pa_s=.001,density_kg_m3=1.)
    def test_constant_pressure_equilibrium(self):
        _,x,t,f=self.fixture()
        a,q=self.compute(x,t,f,2.,2.)
        np.testing.assert_allclose(a["node_pressure_Pa"],2,atol=1e-8)
        np.testing.assert_allclose(a["node_velocity_RAS_m_s"],0,atol=1e-9)
        self.assertLess(abs(q["global_outward_flux_residual_m3_s"]),1e-12)
    def test_driven_flow_linearity_and_balance(self):
        _,x,t,f=self.fixture()
        a,q=self.compute(x,t,f,.001,0.)
        b,r=self.compute(x,t,f,.002,0.)
        self.assertLess(q["patches"][0]["outward_flux_m3_s"],0)
        self.assertGreater(q["patches"][1]["outward_flux_m3_s"],0)
        np.testing.assert_allclose(b["node_velocity_RAS_m_s"],2*a["node_velocity_RAS_m_s"],atol=1e-10)
        self.assertLess(abs(q["global_outward_flux_residual_m3_s"]),1e-14)
        self.assertAlmostEqual(q["wall_flux_m3_s"],0)
        self.assertGreater(q["viscous_dissipation_W"],0)
        self.assertLess(abs(q["power_residual_W"]),1e-12)
    def test_boundary_guards(self):
        _,x,t,f=self.fixture()
        p=patches(x,f,1.,0.)
        p[1]["face_ids"]=p[0]["face_ids"]
        with self.assertRaises(ValueError):prepare(x,t,f,p)
        with self.assertRaises(ValueError):prepare(x,t,f[:-1],patches(x,f[:-1],1.,0.))
    def test_source_linked_workflow(self):
        m,_,_,_=self.fixture()
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for name,data in (("ct",np.zeros(m.shape,dtype=np.int16)),("mask",m)):
                im=nib.Nifti1Image(data,np.eye(4));im.header.set_xyzt_units("mm");im.set_sform(np.eye(4),code=1)
                nib.save(im,str(root/(name+".nii")))
            meta=domain(root/"ct.nii",root/"mask.nii",root/"domain",structure="airway_lumen")
            with np.load(root/"domain"/"volume-mesh.npz",allow_pickle=False) as z:
                p=patches(z["nodes_ras_mm"],z["boundary_triangles"],.001,0.)
            config={"mesh_asset":"volume-mesh.npz","mesh_sha256":meta["assets"]["volume-mesh.npz"]["sha256"],"patches":p,
                   "viscosity_Pa_s":.001,"density_kg_m3":1.,"operator_boundary_attested":True}
            result=run(root/"domain",root/"flow",config)
            self.assertEqual(len(result["assets"]),2)
            self.assertFalse(result["clinical_navigation_allowed"])
            config["mesh_sha256"]="0"*64
            with self.assertRaisesRegex(ValueError,"identity"):run(root/"domain",root/"bad",config)
