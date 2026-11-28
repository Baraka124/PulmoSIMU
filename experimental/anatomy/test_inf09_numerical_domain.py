import json
import tempfile
import unittest
from pathlib import Path

import nibabel as nib
import numpy as np

from surface_topology import topology, reconstruct
from tetrahedral_domain import build
from numerical_domain_workflow import run


class SurfaceTests(unittest.TestCase):
    def test_closed_tetrahedron(self):
        p=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1]],dtype=float)
        f=np.array([[1,2,3],[0,3,2],[0,1,3],[0,2,1]])
        r=topology(p,f)
        self.assertTrue(r["closed_oriented_edge_vertex_manifold"])
        self.assertEqual(r["euler_characteristic"],2)
        self.assertEqual(r["total_genus_if_closed"],0)
        self.assertAlmostEqual(r["signed_volume_mm3"],1/6)

    def test_orientation_and_open_boundary(self):
        p=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1]],dtype=float)
        f=np.array([[1,2,3],[0,3,2],[0,1,3],[0,2,1]])
        self.assertEqual(topology(p,f[:-1])["boundary_edges"],3)
        f[0]=f[0,::-1]
        r=topology(p,f)
        self.assertFalse(r["closed_oriented_edge_vertex_manifold"])
        self.assertEqual(r["inconsistent_orientation_edges"],3)

    def test_spherical_mask(self):
        xyz=np.indices((21,21,21))-10
        m=(np.sum(xyz**2,axis=0)<=36).astype(np.uint8)
        _,_,q=reconstruct(m,np.eye(4))
        self.assertTrue(q["closed_oriented_edge_vertex_manifold"])
        self.assertEqual(q["euler_characteristic"],2)
        self.assertEqual(q["mask_components_6"],1)
        self.assertLess(abs(q["mesh_minus_mask_volume_fraction"]),.1)


class VolumeTests(unittest.TestCase):
    def test_shared_face_and_anisotropic_volume(self):
        m=np.zeros((4,4,4),dtype=np.uint8);m[1:3,1,1]=1
        a=np.diag([-2.,3.,4.,1.])
        nodes,tets,boundary,ratio,r=build(m,a)
        self.assertEqual(len(nodes),12)
        self.assertEqual(len(tets),12)
        self.assertEqual(len(boundary),20)
        self.assertEqual(r["internal_faces"],14)
        self.assertAlmostEqual(r["volume_mm3"],48)
        self.assertTrue(r["candidate_domain_topology_ok"])
        self.assertTrue(np.all((ratio>0)&(ratio<=1.00001)))

    def test_vertex_touch_detected(self):
        m=np.zeros((4,4,4),dtype=np.uint8)
        m[1,1,1]=1;m[2,2,2]=1
        _,_,_,_,r=build(m,np.eye(4))
        self.assertEqual(r["face_connected_components"],2)
        self.assertFalse(r["candidate_domain_topology_ok"])
        self.assertEqual(r["boundary_topology"]["disconnected_vertex_fans"],1)

    def test_workflow(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            m=np.zeros((5,5,5),dtype=np.uint8);m[1:4,1:4,1:4]=1
            for name,values in (("ct",np.zeros(m.shape,dtype=np.float32)),("mask",m)):
                im=nib.Nifti1Image(values,np.eye(4))
                im.header.set_xyzt_units("mm");im.set_sform(np.eye(4),code=1)
                nib.save(im,str(p/(name+".nii.gz")))
            q=run(p/"ct.nii.gz",p/"mask.nii.gz",p/"domain",structure="airway_lumen")
            self.assertFalse(q["solver_ready"])
            self.assertEqual(q["volume_quality"]["tetrahedra"],162)
            self.assertEqual(q["volume_quality"]["volume_mm3"],27)
            with np.load(p/"domain"/"volume-mesh.npz",allow_pickle=False) as z:
                self.assertEqual(z["tetrahedra"].shape,(162,4))
            self.assertEqual(len(json.loads((p/"domain"/"domain.json").read_text())["assets"]),4)


if __name__=="__main__":
    unittest.main()
