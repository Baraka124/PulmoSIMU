import unittest
import numpy as np
from r5_volume_surface import field, candidate

class Volume(unittest.TestCase):
    def setUp(self):
        self.m=np.zeros((20,18,12),np.uint8);self.m[5:15,4:14,3:9]=1
        self.a=np.diag([.543,.543,2.,1.]);self.a[:3,3]=[10,-20,30]
    def test_metric_alignment(self):
        v,b,q=field(self.m,self.a)
        np.testing.assert_allclose(b[:3,3],self.a[:3,:3]@[4,3,2]+self.a[:3,3])
        np.testing.assert_allclose((np.array(v.shape)-1)*np.linalg.norm(b[:3,:3],axis=0),[11*.543,11*.543,7*2])
        self.assertLess(q["display_spacing_mm"][2],2)
        self.assertTrue((v>0).any()); self.assertTrue((v<0).any())
    def test_input_immutable(self):
        m=self.m.copy();a=self.a.copy();field(self.m,self.a)
        np.testing.assert_array_equal(m,self.m);np.testing.assert_array_equal(a,self.a)
    def test_budget(self):
        with self.assertRaises(ValueError):field(self.m,self.a,budget=50)
    def test_empty_and_shear(self):
        with self.assertRaises(ValueError):field(self.m*0,self.a)
        a=self.a.copy();a[0,2]=.4
        with self.assertRaises(ValueError):field(self.m,a)
    def test_extraction_when_dependency_available(self):
        try:from skimage.measure import marching_cubes
        except ImportError:self.skipTest("scikit-image unavailable")
        from surface_topology import topology
        p,f,_,_=marching_cubes(np.pad(self.m,1),.5,allow_degenerate=False)
        p=(p-1)@self.a[:3,:3].T+self.a[:3,3]
        t=p[f]-p.mean(axis=0)
        if np.einsum("ij,ij->i",t[:,0],np.cross(t[:,1],t[:,2])).sum()<0:f=f[:,[0,2,1]]
        q=topology(p,f)
        x,y,a=candidate(self.m,self.a,p,f,q)
        self.assertIn(a["state"],("DISPLAY_CANDIDATE","NATIVE_FALLBACK"))
        self.assertFalse(a["scientific_geometry_replaced"])
if __name__=="__main__":unittest.main()
