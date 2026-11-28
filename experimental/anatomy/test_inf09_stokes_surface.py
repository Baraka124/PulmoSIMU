import tempfile
import unittest
from pathlib import Path
import numpy as np
import nibabel as nib
from fluid_surface_fields import evaluate
from stokes_convergence import run,planar_patches
from numerical_domain_workflow import run as domain

class SurfaceTests(unittest.TestCase):
    def setUp(self):
        self.x=np.array([[0.,0,0],[1,0,0],[0,1,0],[0,0,1]])
        self.t=np.array([[0,1,2,3]])
        self.f=np.array([[1,2,3],[0,3,2],[0,1,3],[0,2,1]])
    def test_constant_pressure(self):
        a,r=evaluate(self.x,self.t,self.f,np.zeros((4,3)),np.full(4,7.),np.zeros((1,3)),np.zeros(4,dtype=int),viscosity_Pa_s=.001)
        np.testing.assert_allclose(a["boundary_traction_on_fluid_RAS_Pa"],-7*a["boundary_outward_normal_RAS"],atol=1e-12)
        np.testing.assert_allclose(a["wall_shear_magnitude_Pa"],0,atol=1e-12)
        np.testing.assert_allclose(r["integrated_fluid_on_wall_force_RAS_N"],0,atol=1e-12)
    def test_linear_shear(self):
        u=np.zeros((4,3));u[:,0]=self.x[:,2]*.01
        a,_=evaluate(self.x,self.t,self.f,u,np.zeros(4),np.zeros((1,3)),np.zeros(4,dtype=int),viscosity_Pa_s=.002)
        # Face z=0 has normal -z. du_x/dz=10/s.
        np.testing.assert_allclose(a["wall_shear_on_wall_RAS_Pa"][3],[.02,0,0],atol=1e-12)
        self.assertAlmostEqual(a["wall_shear_magnitude_Pa"][3],.02)
    def test_bubble_face_mean(self):
        a,_=evaluate(self.x,self.t,self.f,np.zeros((4,3)),np.zeros(4),np.array([[.001,0,0]]),np.zeros(4,dtype=int),viscosity_Pa_s=.001)
        # At z=0, mean bubble derivative in z =256/60*1000 per m.
        self.assertAlmostEqual(a["boundary_face_mean_velocity_gradient_per_s"][3,0,2],256/60)
        self.assertAlmostEqual(a["wall_shear_on_wall_RAS_Pa"][3,0],.001*256/60)
    def test_boundary_identity(self):
        f=self.f.copy();f[0]=f[0,::-1]
        with self.assertRaisesRegex(ValueError,"orientation"):
            evaluate(self.x,self.t,f,np.zeros((4,3)),np.zeros(4),np.zeros((1,3)),np.zeros(4,dtype=int),viscosity_Pa_s=.001)

class RefinementTests(unittest.TestCase):
    def test_matched_physical_planes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);m=np.zeros((6,5,5),dtype=np.uint8);m[1:5,1:4,1:4]=1
            for name,data in (("ct",np.zeros(m.shape,dtype=np.int16)),("mask",m)):
                im=nib.Nifti1Image(data,np.eye(4));im.header.set_xyzt_units("mm");im.set_sform(np.eye(4),code=1)
                nib.save(im,str(root/(name+".nii")))
            domain(root/"ct.nii",root/"mask.nii",root/"domain",structure="airway_lumen",refinement_factors=[1,2])
            config={"planes":[{"name":"left","role":"inlet","point_RAS_mm":[.5,0,0],"outward_normal_RAS":[-1,0,0],"pressure_Pa":.001},
                       {"name":"right","role":"outlet","point_RAS_mm":[4.5,0,0],"outward_normal_RAS":[1,0,0],"pressure_Pa":0}],
                   "viscosity_Pa_s":.001,"density_kg_m3":1.,"operator_boundary_attested":True}
            r=run(root/"domain",root/"study",config)
            self.assertEqual([v["tetrahedra"] for v in r["levels"]],[216,1728])
            self.assertEqual([v["patch_geometry"][0]["area_mm2"] for v in r["levels"]],[9,9])
            self.assertFalse(r["convergence_certified"])
            self.assertEqual(len(r["successive_changes"]),1)
            for level in r["levels"]:
                self.assertGreater(level["patch_fluxes_m3_s"]["right"],0)
                self.assertLess(abs(level["global_flux_residual_m3_s"]),1e-14)
                self.assertGreater(level["wall_shear_mean_Pa"],0)
