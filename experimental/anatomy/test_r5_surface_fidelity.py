import unittest
import numpy as np
from r5_surface_fidelity import refine

class Fidelity(unittest.TestCase):
    def setUp(self):
        self.p=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
        self.f=np.array([[0,2,1],[0,1,3],[0,3,2],[1,2,3]])
    def test_native_immutable_and_bounded(self):
        original=self.p.copy()
        q,a=refine(self.p,self.f,[.543,.543,2.])
        np.testing.assert_array_equal(self.p,original)
        self.assertLessEqual(np.linalg.norm(q-original,axis=1).max(),1.)
        self.assertFalse(a["scientific_geometry_replaced"])
        self.assertTrue(a["connectivity_unchanged"])
    def test_open_mesh_falls_back(self):
        q,a=refine(self.p,self.f[:-1],[1,1,1])
        np.testing.assert_array_equal(q,self.p)
        self.assertEqual(a["state"],"NATIVE_FALLBACK")
    def test_invalid_spacing(self):
        with self.assertRaises(ValueError):refine(self.p,self.f,[1,0,1])
    def test_deterministic(self):
        a,b=refine(self.p,self.f,[1,1,1])
        c,d=refine(self.p,self.f,[1,1,1])
        np.testing.assert_array_equal(a,c)
        self.assertEqual(b,d)
if __name__=="__main__":unittest.main()
