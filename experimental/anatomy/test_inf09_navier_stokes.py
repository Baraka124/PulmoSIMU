import unittest
import numpy as np
from mini_convection import quadrature,assemble
from tetrahedral_domain import build
from stokes_fem import solve

class ConvectionTests(unittest.TestCase):
    def test_quadrature_and_constant_advection(self):
        q,phi,d=quadrature()
        self.assertAlmostEqual(q.sum(),1)
        self.assertAlmostEqual(np.dot(q,phi[:,4]),256*6/5040)
        t=np.array([[0,1,2,3]])
        G=np.array([[[-1.,-1.,-1.],[1,0,0],[0,1,0],[0,0,1]]])
        w=np.zeros((5,3));w[:4,0]=1
        C=assemble(t,G,np.array([1/6]),4,w)
        self.assertAlmostEqual(C[0,3],1/24)
        self.assertAlmostEqual(C[12,3],256/5040)
        # Constant P1 field has zero convective derivative.
        np.testing.assert_allclose(C@w.ravel(),0,atol=1e-12)

    def fixture(self):
        m=np.zeros((7,5,5),dtype=np.uint8);m[1:6,1:4,1:4]=1
        x,t,f,_,_=build(m,np.eye(4))
        def patches(a,b):
            return [{"name":name,"role":role,"pressure_Pa":p,"face_ids":np.flatnonzero(np.all(x[f,0]==pos,axis=1)).tolist()} for name,role,pos,p in (("left","inlet",x[:,0].min(),a),("right","outlet",x[:,0].max(),b))]
        return x,t,f,patches

    def test_nonlinear_equilibrium(self):
        x,t,f,patches=self.fixture()
        a,r=solve(x,t,f,patches(2.,2.),viscosity_Pa_s=.001,density_kg_m3=1.,nonlinear=True)
        np.testing.assert_allclose(a["node_pressure_Pa"],2,atol=1e-7)
        np.testing.assert_allclose(a["node_velocity_RAS_m_s"],0,atol=1e-8)
        self.assertEqual(r["flow_model"],"steady_advective_navier_stokes")

    def test_nonlinear_flow_and_residual(self):
        x,t,f,patches=self.fixture()
        a,r=solve(x,t,f,patches(.02,0.),viscosity_Pa_s=.001,density_kg_m3=10.,nonlinear=True)
        self.assertGreater(r["patches"][1]["outward_flux_m3_s"],0)
        self.assertGreater(r["nonlinear_iterations"],0)
        self.assertLess(r["nonlinear_residual_history"][-1],r["nonlinear_residual_history"][0])
        self.assertLess(abs(r["global_outward_flux_residual_m3_s"]),1e-14)
        self.assertLess(abs(r["power_residual_W"]),1e-12)
        self.assertTrue(np.isfinite(a["wall_shear_magnitude_Pa"]).all())
