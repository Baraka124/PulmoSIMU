import unittest
import numpy as np
from r5_integrity import component_audit,mask_diagnostics

class Integrity(unittest.TestCase):
    def setUp(self):
        self.p=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
        self.f=np.array([[0,2,1],[0,1,3],[0,3,2],[1,2,3]])
    def test_components(self):
        p=np.r_[self.p,self.p+3];f=np.r_[self.f,self.f+4]
        self.assertTrue(component_audit(p,p,f)["component_guard_pass"])
        q=p.copy();q[4:]=(q[4:]-3)*.8+3
        self.assertFalse(component_audit(p,q,f)["component_guard_pass"])
    def test_flipped(self):
        f=self.f.copy();f[0]=f[0,::-1]
        self.assertFalse(component_audit(self.p,self.p,f)["component_guard_pass"])
    def test_thin_and_pinned(self):
        from r5_surface_fidelity import refine
        q,a=refine(self.p,self.f,[.543,.543,2.],thin_structure=True,pinned=[True,False,False,False])
        np.testing.assert_array_equal(q[0],self.p[0])
        self.assertLessEqual(np.linalg.norm(q-self.p,axis=1).max(),.35*.543+1e-12)
        self.assertTrue(a["thin_structure_guard"])
    def test_vascular_guard(self):
        from r5_surface_fidelity import refine
        q,a=refine(self.p,self.f,[.543,.543,2.],thin_structure=True,vascular=True)
        self.assertLessEqual(np.linalg.norm(q-self.p,axis=1).max(),.25*.543+1e-12)
        self.assertTrue(a["vascular_guard"])
    def test_source_absent(self):
        self.assertEqual(mask_diagnostics(np.zeros((2,2,2)))["source_state"],"SOURCE_LABEL_ABSENT")
    def test_source_present(self):
        self.assertEqual(mask_diagnostics(np.ones((2,2,2)))["source_voxels"],8)
if __name__=="__main__":unittest.main()

