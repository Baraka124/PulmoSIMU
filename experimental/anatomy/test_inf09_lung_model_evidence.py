import base64
import unittest
import numpy as np
from lung_model_evidence import extract_labels,assess,overlay,LOBES,MODEL

class LungModelEvidence(unittest.TestCase):
    def setUp(self):
        self.a=np.diag([2.,2.,2.,1.])
        self.ct=np.full((28,28,20),-700,dtype=np.int16)
        self.lab=np.zeros(self.ct.shape,dtype=np.uint8)
        for i,x in enumerate([3,7,15,19,23],1):
            self.lab[x:x+2,4:8,5:9]=i
        self.ct[3,4:8,5:9]=50
    def test_exact_provider_label_filter(self):
        p=np.where(self.lab,self.lab+9,17).astype(np.uint8)
        out=extract_labels(p,p.shape)
        np.testing.assert_array_equal(out,self.lab)
        self.assertEqual(MODEL["dataset_id"],297)
    def test_dense_tissue_retained_and_bilateral(self):
        masks,q,axis=assess(self.ct,self.a,self.lab)
        self.assertEqual(axis,2)
        self.assertEqual(q["state"],"MODEL_LABELS_REVIEW_PENDING")
        self.assertEqual(q["sides"]["left"]["foreground_voxels"],64)
        self.assertEqual(q["sides"]["right"]["foreground_voxels"],96)
        self.assertAlmostEqual(q["sides"]["whole"]["volume_ml"],1.28)
        self.assertGreater(q["sides"]["left"]["hu"]["fraction_above_minus_400"],0)
        self.assertFalse(np.any(masks[0]&masks[1]))
        self.assertFalse(q["clinical_validation"])
        self.assertEqual(set(q["lobes"]),set(LOBES.values()))
        self.assertNotIn("LATERALITY_CENTROID_ORDER_REVIEW",q["review_flags"])
    def test_agreement_is_exact(self):
        c=(self.lab>0).astype(np.uint8);c[3,4:8,5:9]=0;c[0,0,0]=1
        _,q,_=assess(self.ct,self.a,self.lab,c)
        d=q["comparison"];self.assertEqual(d["intersection_voxels"],144)
        self.assertEqual(d["model_only_voxels"],16);self.assertEqual(d["candidate_only_voxels"],1)
        self.assertAlmostEqual(d["dice_agreement"],288/305)
    def test_missing_and_swapped(self):
        m=self.lab.copy();m[m==5]=0
        _,q,_=assess(self.ct,self.a,m)
        self.assertEqual(q["state"],"INCOMPLETE_LABELS_REVIEW")
        self.assertIn("EMPTY_RLL",q["review_flags"])
        a=self.a.copy();a[0,0]=-2
        _,q,_=assess(self.ct,a,self.lab)
        self.assertIn("LATERALITY_CENTROID_ORDER_REVIEW",q["review_flags"])
        _,q,_=assess(self.ct,self.a,np.zeros_like(self.lab))
        self.assertEqual(q["state"],"NO_MODEL_LABELS")
    def test_bad_labels(self):
        p=self.lab.astype(float);p[0,0,0]=.5
        with self.assertRaises(ValueError):extract_labels(p,p.shape)
        p[0,0,0]=9
        with self.assertRaises(ValueError):assess(self.ct,self.a,p)
        with self.assertRaises(ValueError):assess(self.ct,self.a,self.lab,np.full_like(self.lab,2))
    def test_overlay_bounds_and_identity(self):
        ov=overlay(self.ct,self.lab,2,"a"*64,"b"*64)
        self.assertEqual(ov["shape"],[28,28]);self.assertTrue(ov["display_only"])
        self.assertEqual(ov["ct_sha256"],"a"*64)
        self.assertEqual(len(ov["frames"]),4)
        for f in ov["frames"]:
            self.assertEqual(len(base64.b64decode(f["gray"])),784)
            actual=np.frombuffer(base64.b64decode(f["labels"]),dtype=np.uint8).reshape((28,28))
            np.testing.assert_array_equal(actual,self.lab[:,:,f["index"]])

if __name__=="__main__":unittest.main()
