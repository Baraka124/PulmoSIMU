import unittest
import numpy as np
from atlas_pipeline import regional_correspondence

class RegionalTests(unittest.TestCase):
    def test_partition_and_missing(self):
        labels=np.zeros((3,3,3),dtype=np.uint8)
        labels[0]=1;labels[1]=2
        assignment=np.zeros_like(labels,dtype=np.uint16)
        assignment[0,0]=1
        mask=np.ones_like(labels)
        terr={"state":"ESTIMATED_REVIEW_PENDING","seeds":[{"id":1,"lobe":"LUL"}],"lobes":{"LUL":{"assigned_voxels":3}}}
        r=regional_correspondence(labels,assignment,terr,{"artery":mask},{},np.diag([2,2,2,1]))
        self.assertEqual(r["state"],"PARTIAL_REVIEW_PENDING")
        self.assertEqual(r["lobes"]["LUL"]["structures"]["artery"]["assigned_mask_voxels"],3)
        self.assertEqual(r["lobes"]["LUL"]["structures"]["artery"]["unassigned_mask_voxels"],6)
        self.assertAlmostEqual(r["lobes"]["LUL"]["structures"]["artery"]["mask_volume_ml"],.072)
        self.assertEqual(r["terminal_occupancy"][0]["structures"]["artery"],3)
        self.assertIsNone(r["terminal_occupancy"][0]["structures"]["vein"])
        self.assertEqual(r["outside_lobe_mask_voxels"]["artery"],9)
        self.assertFalse(r["perfusion_inferred"])
    def test_blocked(self):
        self.assertEqual(regional_correspondence(None,None,{}, {},{},np.eye(4))["state"],"BLOCKED")

if __name__=="__main__":unittest.main()
