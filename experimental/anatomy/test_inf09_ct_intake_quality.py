import unittest
import numpy as np
from ct_intake_quality import assess_volume, metadata_indicators

SHA = "a"*64
EMPTY = {"nonempty_text_fields":[], "extension_count":0,
         "pixel_identifiers_assessed":False,"deidentification_certified":False}

class IntakeQuality(unittest.TestCase):
    def measure(self, volume, affine=None, metadata=EMPTY):
        return assess_volume(volume.shape, np.eye(4) if affine is None else affine,
                             lambda i: volume[:,:,i], metadata=metadata,
                             source_sha256=SHA, quantity_evidence="operator_declaration")
    def test_native_coverage_and_histogram(self):
        v=np.array([-1200,-1024,-950,-500,0,300,1000,1500],dtype=float).reshape(2,2,2)
        r=self.measure(v,np.diag([-0.5,-1.,2.,1.]))
        self.assertEqual(r["voxel_count"],8)
        self.assertEqual(r["spacing_mm"],[.5,1,2])
        self.assertEqual(r["native_extent_mm"],[1,2,4])
        self.assertEqual(r["ras_bounds_mm"],{"min":[-.75,-1.5,-1.],"max":[.25,.5,3.]})
        self.assertEqual([b["voxels"] for b in r["hu_histogram"]],[1,1,1,1,1,1,2])
        self.assertEqual(r["intensity_range"],[-1200,1500])
        self.assertAlmostEqual(r["voxel_volume_mm3"],1)
        self.assertFalse(r["clinical_navigation_allowed"])
        self.assertFalse(r["anatomical_coverage_validated"])
        self.assertFalse(r["deidentification_certified"])
    def test_rotated_fov(self):
        v=np.arange(12).reshape(2,2,3)
        a=np.array([[0,-2,0,100],[1,0,0,20],[0,0,3,-10],[0,0,0,1.]])
        r=self.measure(v,a)
        self.assertEqual(r["ras_bounds_mm"],{"min":[97,19.5,-11.5],"max":[101,21.5,-2.5]})
        self.assertEqual(r["native_extent_mm"],[2,4,9])
    def test_flags_and_private_metadata(self):
        class Header(dict):
            extensions=[object()]
        m=metadata_indicators(Header(descrip=b"private text",aux_file=b"",intent_name=b""))
        self.assertEqual(m["nonempty_text_fields"],["descrip"])
        self.assertNotIn("private text",str(m))
        r=self.measure(np.ones((2,2,3))*-700,np.diag([.5,.5,2,1]),m)
        self.assertEqual(r["constant_slices"],3)
        self.assertEqual(r["identical_adjacent_slice_pairs"],2)
        self.assertIn("NIFTI_METADATA_PRESENT_REVIEW",r["review_flags"])
        self.assertIn("ANISOTROPIC_GRID_REVIEW",r["review_flags"])
        self.assertIn("CONSTANT_VOLUME_REVIEW",r["review_flags"])
    def test_nonfinite_and_invalid_frame_rejected(self):
        v=np.ones((2,2,2)); v[0,0,0]=np.nan
        with self.assertRaises(ValueError): self.measure(v)
        v[:]=1
        a=np.eye(4);a[0,1]=.4
        with self.assertRaises(ValueError): self.measure(v,a)
        a=np.eye(4);a[3,0]=.1
        with self.assertRaises(ValueError): self.measure(v,a)
    def test_slice_shape_and_reused_buffer(self):
        with self.assertRaises(ValueError):
            assess_volume((2,2,2),np.eye(4),lambda k:np.zeros((2,3)),metadata=EMPTY,
                          source_sha256=SHA,quantity_evidence="operator_declaration")
        buffer=np.zeros((2,2))
        def reader(k):
            buffer[:]=k
            return buffer
        r=assess_volume((2,2,2),np.eye(4),reader,metadata=EMPTY,
                        source_sha256=SHA,quantity_evidence="operator_declaration")
        self.assertEqual(r["identical_adjacent_slice_pairs"],0)
