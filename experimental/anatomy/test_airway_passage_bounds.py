import unittest
import numpy as np
from airway_passage_bounds import assess
from scipy import ndimage

class PassageBoundsTests(unittest.TestCase):
    def fixture(self):
        m=np.zeros((9,9,9),dtype=np.uint8);m[1:8,1:8,1:8]=1
        a=np.diag([1.,2.,1.,1.]);p=np.array([[3,4,4],[4,4,4],[5,4,4]])
        r=ndimage.distance_transform_edt(np.pad(m,1),sampling=[1,2,1])[tuple((p+1).T)]
        g={"nodes_voxel_ijk":p.tolist(),"nodes_ras_mm":(p@a[:3,:3].T).tolist(),"edges":[[0,1],[1,2]],"node_EDT_radius_mm":r.tolist()}
        s={"all_nodes_inside_mask":True,"all_surface_vertices_match":True,"unsupported_edge_indices":[]}
        return m,a,g,[(0,9)]*3,s
    def test_bound_and_unsupported_edge(self):
        m,a,g,b,s=self.fixture()
        r=assess(m,a,g,b,s)
        self.assertAlmostEqual(r["half_voxel_diagonal_mm"],np.sqrt(6)/2)
        self.assertGreater(r["edge_lower_bound_mm"][0],0)
        self.assertFalse(r["clinical_navigation_allowed"])
        self.assertFalse(r["actual_lumen_clearance_verified"])
        s["unsupported_edge_indices"]=[0]
        self.assertEqual(assess(m,a,g,b,s)["edge_lower_bound_mm"][0],0)
    def test_reject_stale_radius_and_failed_surface(self):
        m,a,g,b,s=self.fixture()
        g["node_EDT_radius_mm"][0]+=1
        with self.assertRaises(ValueError):assess(m,a,g,b,s)
        m,a,g,b,s=self.fixture()
        s["all_surface_vertices_match"]=False
        with self.assertRaises(ValueError):assess(m,a,g,b,s)
