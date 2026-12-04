import unittest
import numpy as np
from pulmonary_mask_evidence import assess

class PulmonaryMaskEvidence(unittest.TestCase):
    def setUp(self):
        self.ct=np.full((48,48,36),-1000,dtype=np.int16)
        self.ct[2:-2,2:-2,:]=30
        self.ct[6:18,10:24,7:25]=-820
        self.ct[29:41,10:24,7:25]=-780
        self.ct[21:24,30:33,15:18]=-950 # small enclosed nonpulmonary gas
        self.a=np.diag([2.,2.,2.,1.])
    def test_candidate_and_exterior(self):
        out,r=assess(self.ct,self.a)
        self.assertEqual(out.sum(),6048)
        self.assertEqual(r["lung_field_candidate"]["selected_component_count"],2)
        self.assertAlmostEqual(r["lung_field_candidate"]["volume_ml"],48.384)
        self.assertEqual(r["lung_field_candidate"]["discarded_low_attenuation_voxels"],27)
        self.assertFalse(out[0].any())
        self.assertFalse(r["clinical_validation"])
        self.assertEqual(r["airway"]["state"],"NOT_PROVIDED")
    def test_airway_not_replaced_or_modified(self):
        airway=np.zeros_like(self.ct,dtype=np.uint8)
        airway[8:10,12:14,8:12]=1
        airway[22,25,30]=1
        before=airway.copy()
        _,r=assess(self.ct,self.a,airway)
        self.assertTrue(np.array_equal(airway,before))
        self.assertEqual(r["airway"]["foreground_voxels"],17)
        self.assertEqual(r["airway"]["overlap_with_lung_candidate_voxels"],16)
        self.assertIn("AIRWAY_MASK_DISCONNECTED",r["review_flags"])
    def test_native_axis_permutation(self):
        out,r=assess(self.ct,self.a)
        order=[2,0,1]
        a=self.a.copy();a[:3,:3]=a[:3,order]
        actual,q=assess(self.ct.transpose(order),a)
        self.assertEqual(q["axial_axis"],0)
        self.assertTrue(np.array_equal(actual,out.transpose(order)))
    def test_empty_and_nonfinite(self):
        m,r=assess(np.zeros_like(self.ct),self.a)
        self.assertEqual(r["lung_field_candidate"]["state"],"NO_CANDIDATE")
        self.assertFalse(m.any())
        v=self.ct.astype(float);v[1,1,1]=np.nan
        with self.assertRaises(ValueError):assess(v,self.a)
    def test_invalid_grid_or_mask(self):
        a=self.a.copy();a[0,1]=1
        with self.assertRaises(ValueError):assess(self.ct,a)
        with self.assertRaises(ValueError):assess(self.ct,self.a,np.full_like(self.ct,2))
        with self.assertRaises(ValueError):assess(self.ct,self.a,np.zeros((3,3,3)))
    def test_truncation_flag(self):
        self.ct[6:18,10:24,:]=-820
        _,r=assess(self.ct,self.a)
        self.assertIn("LUNG_CANDIDATE_TOUCHES_VOLUME_BOUNDARY",r["review_flags"])
        self.assertEqual(r["lung_field_candidate"]["boundary_faces"],["2:min","2:max"])

if __name__=="__main__":unittest.main()
