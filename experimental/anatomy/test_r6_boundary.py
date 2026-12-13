import unittest
import numpy as np
from r6_boundary import interface_pins, sampled_triangle_distance, comparison
from r6_geometry_qa import recover_lobes

class Boundary(unittest.TestCase):
    def test_interface(self):
        m=np.zeros((8,8,8));m[2,2,2]=1
        a=np.diag([.5,.5,2.,1.])
        p=np.array([[1.5,1,4],[3,3,12]])
        np.testing.assert_array_equal(interface_pins(p,a,[m]),[True,False])
    def test_triangle(self):
        p=np.array([[0.,0,0],[2,0,0],[0,2,0]])
        f=np.array([[0,1,2]])
        np.testing.assert_allclose(sampled_triangle_distance(np.array([[.4,.4,0],[.4,.4,2],[3,0,0]]),p,f),[0,2,1])
        self.assertAlmostEqual(comparison(p,f,p,f)["max_sampled_upper_mm"],0)
    def test_pinned_reallocation(self):
        p=np.eye(3);f=np.tile([[0,1,2]],(5,1));layers=[("LUL",p,f)]
        q={"LUL":{"display_refinement":{"interface_pinned_vertices":1}},"LLL":{"reason":"NATIVE_FACE_BUDGET"}}
        result,audit=recover_lobes(layers,[("LUL",True),("LLL",True)],q,np.eye(4),6,6,None)
        self.assertIs(result,layers)
        self.assertEqual(audit["reason"],"PINNED_BOUNDARY_REQUIRES_NATIVE_CONNECTIVITY")
