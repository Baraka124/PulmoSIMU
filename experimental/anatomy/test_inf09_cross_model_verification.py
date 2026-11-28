"""Analytical verification fixtures only; not patient anatomy or validation data."""
import unittest
import numpy as np
from linear_solid_fem import solve as linear
from hyperelastic_solid_fem import solve as nonlinear
from transient_network_physics import simulate
from stokes_fem import solve as stokes
from tetrahedral_domain import build

class CrossModelVerification(unittest.TestCase):
    def test_hyperelastic_small_strain_limit(self):
        x=np.array([[0.,0,0],[1,0,0],[0,1,0],[0,0,1]])
        t=np.array([[0,1,2,3]]);f=np.array([[1,2,3],[0,3,2],[0,1,3],[0,2,1]])
        errors=[]
        for strain in (1e-2,1e-3,1e-4):
            c=[{"node_id":i,"component":k,"displacement_mm":float(strain*x[i,0]) if k==0 else 0.} for i in range(4) for k in range(3)]
            args={"young_modulus_Pa":10000.,"poisson_ratio":.25,"constraints":c,"tractions":[]}
            a,_=linear(x,t,f,**args);b,_=nonlinear(x,t,f,**args,load_steps=2)
            s=a["element_linear_stress_Pa"];h=b["element_cauchy_stress_Pa"]
            errors.append(np.linalg.norm(s-h)/np.linalg.norm(s))
        self.assertLess(errors[-1],.0005)
        self.assertLess(errors[1],errors[0]/5)
        self.assertLess(errors[2],errors[1]/5)

    def test_backward_euler_first_order_time_convergence(self):
        R=2e6;C=5e-7;errors=[]
        for n in (10,20,40,80):
            t=np.linspace(0,1,n+1)
            a=simulate([{"id":0,"start":0,"end":1,"resistance_Pa_s_m3":R}],t,{0:np.full(len(t),100.)},{1:C},{1:0.})
            p=a["pressure_Pa"][-1,1]
            errors.append(abs(p-100*(1-np.exp(-1/(R*C)))))
        for coarse,fine in zip(errors,errors[1:]):
            self.assertGreater(coarse/fine,1.8)
            self.assertLess(coarse/fine,2.2)

    def test_stokes_pressure_reversal(self):
        m=np.zeros((6,5,5),dtype=np.uint8);m[1:5,1:4,1:4]=1
        x,t,f,_,_=build(m,np.eye(4))
        patches=[{"name":name,"role":role,"pressure_Pa":p,"face_ids":np.flatnonzero(np.all(x[f,0]==pos,axis=1)).tolist()}
           for name,role,pos,p in (("left","inlet",x[:,0].min(),.01),("right","outlet",x[:,0].max(),0.))]
        a,_=stokes(x,t,f,patches,viscosity_Pa_s=.001,density_kg_m3=1.)
        for p in patches:p["pressure_Pa"]=-p["pressure_Pa"]
        b,_=stokes(x,t,f,patches,viscosity_Pa_s=.001,density_kg_m3=1.)
        np.testing.assert_allclose(a["node_velocity_RAS_m_s"],-b["node_velocity_RAS_m_s"],atol=1e-10,rtol=1e-7)
        np.testing.assert_allclose(a["node_pressure_Pa"],-b["node_pressure_Pa"],atol=1e-10,rtol=1e-7)
