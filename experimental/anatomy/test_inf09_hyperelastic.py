import unittest
import tempfile
from pathlib import Path
import numpy as np
import nibabel as nib
from tetrahedral_domain import build
from hyperelastic_solid_fem import solve,constitutive
from numerical_domain_workflow import run as domain
from hyperelastic_solid_workflow import run

class HyperelasticTests(unittest.TestCase):
    def fixture(self):
        m=np.zeros((6,5,5),dtype=np.uint8);m[1:5,1:4,1:4]=1
        x,t,f,_,_=build(m,np.eye(4))
        c=[{"node_id":int(i),"component":k,"displacement_mm":0.} for i in np.flatnonzero(x[:,0]==x[:,0].min()) for k in range(3)]
        stress=5000*(1.1-1/1.1)
        load=[{"face_ids":np.flatnonzero(np.all(x[f,0]==x[:,0].max(),axis=1)).tolist(),"traction_RAS_Pa":[stress,0.,0.]}]
        return m,x,t,f,c,load
    def test_constitutive_energy_derivative(self):
        F=np.array([[[1.1,.1,0],[0,.9,.04],[0,0,1.2]]])
        mu=np.array([5000.]);lam=np.array([8000.])
        _,_,W,P,_=constitutive(F,mu,lam)
        for i in range(3):
            for j in range(3):
                d=np.zeros_like(F);d[0,i,j]=1e-6
                wp=constitutive(F+d,mu,lam)[2];wm=constitutive(F-d,mu,lam)[2]
                self.assertAlmostEqual(float(((wp-wm)/2e-6)[0]),P[0,i,j],places=5)
    def test_finite_axial_stretch(self):
        _,x,t,f,c,load=self.fixture()
        a,q=solve(x,t,f,young_modulus_Pa=10000.,poisson_ratio=0.,constraints=c,tractions=load,load_steps=4)
        np.testing.assert_allclose(a["node_displacement_RAS_mm"][:,0],.1*(x[:,0]-x[:,0].min()),atol=1e-7)
        np.testing.assert_allclose(a["element_deformation_determinant"],1.1,atol=1e-7)
        np.testing.assert_allclose(a["element_first_piola_stress_Pa"][:,0,0],load[0]["traction_RAS_Pa"][0],atol=1e-4)
        self.assertAlmostEqual(q["deformed_volume_m3"]/q["reference_volume_m3"],1.1,places=7)
        self.assertGreater(q["strain_energy_J"],0)
    def test_objectivity_and_inversion(self):
        angle=.4;R=np.array([[np.cos(angle),-np.sin(angle),0],[np.sin(angle),np.cos(angle),0],[0,0,1.]])
        J,_,W,P,_=constitutive(R[None],np.array([5000.]),np.array([8000.]))
        np.testing.assert_allclose(J,1,atol=1e-12)
        np.testing.assert_allclose(W,0,atol=1e-10)
        np.testing.assert_allclose(P,0,atol=1e-10)
        with self.assertRaisesRegex(ValueError,"determinant"):
            constitutive(np.diag([-1.,1,1])[None],np.array([5000.]),np.array([8000.]))
    def test_source_bound_workflow(self):
        m,x,t,f,c,load=self.fixture()
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for name,data in (("ct",np.zeros(m.shape,dtype=np.int16)),("mask",m)):
                im=nib.Nifti1Image(data,np.eye(4));im.header.set_xyzt_units("mm");im.set_sform(np.eye(4),code=1)
                nib.save(im,str(root/(name+".nii")))
            meta=domain(root/"ct.nii",root/"mask.nii",root/"domain",structure="RUL")
            config={"mesh_asset":"volume-mesh.npz","mesh_sha256":meta["assets"]["volume-mesh.npz"]["sha256"],
              "young_modulus_Pa":10000.,"poisson_ratio":0.,"constraints":c,"tractions":load,"body_force_N_m3":[0,0,0],
              "operator_material_and_boundary_attested":True,"load_steps":4}
            r=run(root/"domain",root/"out",config)
            self.assertEqual(r["schema"],"pulmo.hyperelastic-solid-experiment/1")
            self.assertFalse(r["clinical_navigation_allowed"])
            with np.load(root/"out"/"hyperelastic-fields.npz",allow_pickle=False) as z:
                self.assertEqual(z["element_deformation_gradient"].shape,(len(t),3,3))
            config["mesh_sha256"]="0"*64
            with self.assertRaisesRegex(ValueError,"identity"):run(root/"domain",root/"bad",config)
