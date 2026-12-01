import tempfile
import unittest
from pathlib import Path
import numpy as np
from airway_spatial_evidence import assess, vertices
from anatomy_fidelity import make_glb, reconstruct

class SpatialEvidenceTests(unittest.TestCase):
    def fixture(self):
        m=np.zeros((9,9,9),dtype=np.uint8)
        m[2:7,2:7,2:7]=1
        a=np.array([[0,-.8,0,10],[.6,0,0,20],[0,0,1.2,30],[0,0,0,1.]])
        p=np.array([[3,3,3],[4,3,3],[5,3,3]])
        bounds=[(1,8)]*3
        crop=a.copy();crop[:3,3]+=a[:3,:3]@np.ones(3)
        g={"shape":[7]*3,"nodes_voxel_ijk":(p-1).tolist(),"nodes_ras_mm":(p@a[:3,:3].T+a[:3,3]).tolist(),"voxel_to_ras_mm":crop.tolist(),"edges":[[0,1],[1,2]]}
        pos,normals,faces,t,_=reconstruct(np.pad(m,1),np.array([-1]*3),a)
        return m,a,g,bounds,t,pos,normals,faces
    def test_original_mask_and_actual_glb_vertices(self):
        m,a,g,b,t,pos,normals,faces=self.fixture()
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"surface.glb";p.write_bytes(make_glb(pos,normals,faces))
            q=assess(m,a,g,b,t,vertices(p))
            self.assertTrue(q["all_nodes_inside_mask"])
            self.assertTrue(q["all_sampled_edges_supported"])
            self.assertTrue(q["all_surface_vertices_match"])
            self.assertFalse(q["continuous_clearance_verified"])
            self.assertFalse(q["clinical_navigation_allowed"])
            p.write_bytes(b"bad")
            with self.assertRaises(ValueError):vertices(p)
    def test_shifted_surface_and_wrong_crop(self):
        m,a,g,b,t,pos,_,_=self.fixture()
        moved=pos+np.array([.002,0,0])
        self.assertGreater(assess(m,a,g,b,t,moved)["surface_vertices_outside_tolerance"],0)
        g["nodes_ras_mm"][0][0]+=1
        with self.assertRaises(ValueError):assess(m,a,g,b,t,pos)
    def test_diagonal_background_probe_detects_unsupported_edge(self):
        m=np.zeros((5,5,5),dtype=np.uint8);m[1,1,1]=1;m[2,2,2]=1
        a=np.eye(4);p=[[1,1,1],[2,2,2]]
        g={"shape":[5]*3,"nodes_voxel_ijk":p,"nodes_ras_mm":p,"voxel_to_ras_mm":a.tolist(),"edges":[[0,1]]}
        r=assess(m,a,g,[(0,5)]*3,a,np.array([[.5,1,1]]))
        self.assertTrue(r["all_nodes_inside_mask"])
        self.assertEqual(r["unsupported_edge_indices"],[0])
        self.assertAlmostEqual(r["edge_minimum_sample"],.25)
        self.assertFalse(r["all_sampled_edges_supported"])
