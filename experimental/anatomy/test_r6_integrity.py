import unittest
import numpy as np
from r6_integrity import intersection_screen, completeness
class Integrity(unittest.TestCase):
    def test_crossing(self):
        p=np.array([[0,0,0],[2,0,0],[0,2,0],[.5,.5,-1],[.5,.5,1],[1,.5,0]])
        f=np.array([[0,1,2],[3,4,5]])
        self.assertEqual(intersection_screen(p,f)["candidate_pairs"],1)
        p[3:]+=4
        self.assertEqual(intersection_screen(p,f)["candidate_pairs"],0)
    def test_coplanar_disjoint(self):
        p=np.array([[0,0,0],[2,0,0],[0,2,0],[1.5,1.5,0],[2,1.5,0],[1.5,2,0]])
        self.assertEqual(intersection_screen(p,np.array([[0,1,2],[3,4,5]]))["candidate_pairs"],0)
    def test_limit(self):
        p=np.eye(3);f=np.array([[0,1,2],[0,1,2]])
        self.assertFalse(intersection_screen(p,f,face_cap=1)["complete"])
    def test_completeness(self):
        q=completeness({"LLL":{"source_voxels":50,"reason":"NATIVE_FACE_BUDGET"}},[],[("LLL",None,None)])
        self.assertEqual(q["display_exported_count"],1)
        self.assertFalse(q["layers"]["LLL"]["native_exported"])
        self.assertFalse(q["anatomical_completeness_validated"])
