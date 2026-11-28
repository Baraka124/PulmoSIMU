import unittest
import tempfile
from pathlib import Path
import numpy as np
import nibabel as nib
from tetrahedral_domain import build
from linear_solid_fem import solve
from numerical_domain_workflow import run as domain
from linear_solid_workflow import run

class SolidTests(unittest.TestCase):
    def fixture(self):
        m=np.zeros((6,5,5),dtype=np.uint8);m[1:5,1:4,1:4]=1
        x,t,f,_,_=build(m,np.eye(4))
        c=[{"node_id":int(i),"component":k,"displacement_mm":0.} for i in np.flatnonzero(x[:,0]==x[:,0].min()) for k in range(3)]
        load=[{"face_ids":np.flatnonzero(np.all(x[f,0]==x[:,0].max(),axis=1)).tolist(),"traction_RAS_Pa":[100.,0.,0.]}]
        return m,x,t,f,c,load
    def test_axial_tension(self):
        _,x,t,f,c,load=self.fixture()
        a,q=solve(x,t,f,young_modulus_Pa=10000.,poisson_ratio=0.,constraints=c,tractions=load)
        np.testing.assert_allclose(a["node_displacement_RAS_mm"][:,0],.01*(x[:,0]-x[:,0].min()),atol=1e-10)
        np.testing.assert_allclose(a["element_linear_stress_Pa"][:,0,0],100.,atol=1e-7)
        np.testing.assert_allclose(a["element_von_mises_Pa"],100.,atol=1e-7)
        self.assertAlmostEqual(a["node_constraint_reaction_RAS_N"][:,0].sum(),-.0009)
        self.assertAlmostEqual(q["strain_energy_J"],1.8e-8)
        self.assertFalse(q["small_strain_review_required"])
    def test_affine_strain(self):
        x=np.array([[0.,0,0],[1,0,0],[0,1,0],[0,0,1]])
        t=np.array([[0,1,2,3]]);f=np.array([[1,2,3],[0,3,2],[0,1,3],[0,2,1]])
        c=[{"node_id":i,"component":k,"displacement_mm":float(.01*x[i,k])} for i in range(4) for k in range(3)]
        a,q=solve(x,t,f,young_modulus_Pa=9000.,poisson_ratio=.25,constraints=c,tractions=[])
        np.testing.assert_allclose(a["element_infinitesimal_strain"][0],.01*np.eye(3),atol=1e-12)
        np.testing.assert_allclose(a["element_linear_stress_Pa"][0],180*np.eye(3),atol=1e-9)
        self.assertAlmostEqual(a["element_von_mises_Pa"][0],0.,places=9)
        self.assertAlmostEqual(q["minimum_deformation_determinant"],1.01**3)
    def test_material_variation_and_guards(self):
        _,x,t,f,c,load=self.fixture()
        a,_=solve(x,t,f,young_modulus_Pa=np.full(len(t),20000.),poisson_ratio=0.,constraints=c,tractions=load)
        self.assertAlmostEqual(a["node_displacement_RAS_mm"][:,0].max(),.02)
        with self.assertRaisesRegex(ValueError,"rigid body"):
            solve(x,t,f,young_modulus_Pa=10000.,poisson_ratio=0.,constraints=c[:3],tractions=load)
        with self.assertRaisesRegex(ValueError,"Material"):
            solve(x,t,f,young_modulus_Pa=10000.,poisson_ratio=.499,constraints=c,tractions=load)
    def test_source_linked_workflow(self):
        m,x,t,f,c,load=self.fixture()
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for name,data in (("ct",np.zeros(m.shape,dtype=np.int16)),("mask",m)):
                im=nib.Nifti1Image(data,np.eye(4));im.header.set_xyzt_units("mm");im.set_sform(np.eye(4),code=1)
                nib.save(im,str(root/(name+".nii")))
            meta=domain(root/"ct.nii",root/"mask.nii",root/"domain",structure="RUL")
            config={"mesh_asset":"volume-mesh.npz","mesh_sha256":meta["assets"]["volume-mesh.npz"]["sha256"],
              "young_modulus_Pa":10000.,"poisson_ratio":0.,"constraints":c,"tractions":load,"body_force_N_m3":[0,0,0],
              "operator_material_and_boundary_attested":True}
            r=run(root/"domain",root/"solid",config)
            self.assertEqual(len(r["assets"]),2)
            self.assertFalse(r["clinical_navigation_allowed"])
            with np.load(root/"solid"/"elastic-fields.npz",allow_pickle=False) as z:
                self.assertEqual(z["element_infinitesimal_strain"].shape,(len(t),3,3))
            config["mesh_sha256"]="0"*64
            with self.assertRaisesRegex(ValueError,"identity"):run(root/"domain",root/"bad",config)
