import unittest
import tempfile
from pathlib import Path
import numpy as np
import nibabel as nib
from tetrahedral_domain import build
from fsi_interface import match,transfer,extend
from quasistatic_fsi import solve
from numerical_domain_workflow import run as domain
from fsi_workflow import run

def fixture():
    m=np.zeros((6,8,5),dtype=np.uint8);m[1:5,1:4,1:4]=1
    b=np.zeros_like(m);b[1:5,4:6,1:4]=1
    fluid=build(m,np.eye(4))[:3];solid=build(b,np.eye(4))[:3]
    x,t,f=fluid;y,s,g=solid
    def key(tri):return tuple(sorted(tuple(v) for v in tri))
    sf={key(y[q]):j for j,q in enumerate(g)}
    pairs=[[i,sf[key(x[q])]] for i,q in enumerate(f) if key(x[q]) in sf]
    patches=[{"name":name,"role":role,"pressure_Pa":p,"face_ids":np.flatnonzero(np.all(x[f,0]==pos,axis=1)).tolist()}
       for name,role,pos,p in (("left","inlet",x[:,0].min(),.1),("right","outlet",x[:,0].max(),.05))]
    fixed=np.flatnonzero((y[:,0]==y[:,0].min())|(y[:,0]==y[:,0].max())|
        (y[:,2]==y[:,2].min())|(y[:,2]==y[:,2].max())|(y[:,1]==y[:,1].max()))
    constraints=[{"node_id":int(i),"component":k,"displacement_mm":0.} for i in fixed for k in range(3)]
    cfg={"patches":patches,"viscosity_Pa_s":.001,"density_kg_m3":1.,
        "young_modulus_Pa":10000.,"poisson_ratio":.25,"constraints":constraints,
        "relaxation":.5,"tolerance_mm":1e-8,"max_iterations":40}
    return m,b,fluid,solid,pairs,cfg

class FSITests(unittest.TestCase):
    def test_force_transfer(self):
        _,_,fluid,solid,pairs,_=fixture()
        x,t,f=fluid;y,s,g=solid
        interface=match(fluid,solid,pairs)
        area=np.linalg.norm(np.cross(x[f[:,1]]-x[f[:,0]],x[f[:,2]]-x[f[:,0]]),axis=1)*.5e-6
        traction=np.tile([0.,-100.,0.],(len(f),1))
        loads,res=transfer(interface,f,traction,area,len(y))
        np.testing.assert_allclose(loads.sum(axis=0),[0,.0012,0],atol=1e-12)
        np.testing.assert_allclose(res,0,atol=1e-12)
        u,j=extend(x,t,f,interface,np.zeros_like(y))
        np.testing.assert_allclose(u,0);self.assertAlmostEqual(j,1)
        bad=[pairs[0],pairs[0]]
        with self.assertRaises(ValueError):match(fluid,solid,bad)
    def test_coupled_equilibrium(self):
        _,_,fluid,solid,pairs,cfg=fixture()
        a,r=solve(fluid,solid,pairs,**cfg)
        self.assertTrue(r["coupling_converged"])
        self.assertGreater(len(r["iterations"]),1)
        self.assertLessEqual(r["iterations"][-1]["interface_displacement_residual_mm"],cfg["tolerance_mm"])
        self.assertGreater(np.max(a["solid_node_displacement_RAS_mm"][:,1]),0)
        fn=a["interface_fluid_node_ids"];sn=a["interface_solid_node_ids"]
        np.testing.assert_allclose(a["fluid_nodes_deformed_RAS_mm"][fn],a["solid_nodes_deformed_RAS_mm"][sn],atol=1e-8)
        self.assertGreater(r["fluid_quality"]["patches"][1]["outward_flux_m3_s"],0)
        self.assertLess(abs(r["fluid_quality"]["global_outward_flux_residual_m3_s"]),1e-14)
    def test_source_linked_workflow(self):
        m,b,fluid,solid,pairs,cfg=fixture()
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for name,data in (("ct",np.zeros(m.shape,dtype=np.int16)),("fluid",m),("solid",b)):
                im=nib.Nifti1Image(data,np.eye(4));im.header.set_xyzt_units("mm");im.set_sform(np.eye(4),code=1)
                nib.save(im,str(root/(name+".nii")))
            a=domain(root/"ct.nii",root/"fluid.nii",root/"fluid",structure="airway_lumen")
            b=domain(root/"ct.nii",root/"solid.nii",root/"solid",structure="lung")
            c={**cfg,"fluid_mesh_sha256":a["assets"]["volume-mesh.npz"]["sha256"],
                "solid_mesh_sha256":b["assets"]["volume-mesh.npz"]["sha256"],
                "interface_face_pairs":pairs,"operator_interface_and_material_attested":True}
            r=run(root/"fluid",root/"solid",root/"out",c)
            self.assertEqual(r["reference_voxel_overlap"],0)
            self.assertTrue(r["quality"]["coupling_converged"])
            self.assertFalse(r["clinical_navigation_allowed"])
            c["solid_mesh_sha256"]="0"*64
            with self.assertRaisesRegex(ValueError,"identity"):run(root/"fluid",root/"solid",root/"bad",c)
