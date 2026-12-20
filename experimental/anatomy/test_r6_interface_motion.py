import copy,unittest
import numpy as np
from r6_interface_motion import *
from r6_coupled_respiration import geometry3,fit3,map_points
from test_r6_coupled_respiration import config

class InterfaceMotionTests(unittest.TestCase):
    def setUp(self):
        self.labels=np.broadcast_to((np.arange(20)//4+1)[:,None,None],(20,12,16)).astype(np.uint8).copy()
        self.a=np.diag([1.,2.,3.,1.]);self.g=geometry3(self.labels,self.a)
        self.m=fit3(self.g,[0]*5,config()["boundary"])
        self.m["target_volume_fraction"]=[.8,0,.8,0,.8]
        self.frames=[{"time_s":0.,"deformation":self.m}]
        self.report={"lobes_mask_sha256":"a"*64,"source_geometry":{"voxel_counts":dict(zip(LOBES,map(int,self.g["counts"])))}, "last_cycle":{"frames":self.frames}}

    def test_native_contacts_and_bounded_tangential_markers(self):
        original=self.labels.copy();e=derive(self.labels,self.a,self.g,self.frames,self.report["lobes_mask_sha256"])
        c=e["contacts"]["LUL:LLL"];q=e["frames"][0]["interfaces"]["LUL:LLL"]
        self.assertEqual(c["source_faces_by_axis"],[192,0,0]);self.assertEqual(c["source_area_mm2"],1152)
        self.assertAlmostEqual(q["mapped_area_ratio"],1)
        self.assertGreater(q["rms_marker_slip_mm"],0)
        self.assertLessEqual(q["max_sample_marker_slip_mm"],.9*np.hypot(2,3)+1e-8)
        self.assertGreater(q["clipped_samples"],0)
        cross=e["frames"][0]["interfaces"]["LLL:RUL"]
        self.assertEqual(cross["max_sample_marker_slip_mm"],0)
        self.assertEqual(e["contacts"]["LLL:RUL"]["state"],"CROSS_LUNG_CONTACT_REVIEW")
        self.assertIsNone(e["frames"][0]["interfaces"]["LUL:RLL"])
        np.testing.assert_array_equal(original,self.labels)
        self.assertTrue(validate_evidence(e,self.report))
        self.assertFalse(e["sliding_mechanics_solved"])

    def test_contact_rejects_normal_relative_marker_demand(self):
        lab=np.transpose(self.labels,(2,1,0));g=geometry3(lab,self.a);m=fit3(g,[0]*5,config()["boundary"])
        q=interface_check(contact_samples(lab,self.a)["LUL:LLL"],g,m,np.array([[0,0,0],[0,0,20]]),np.array([.2,.2]))
        self.assertEqual(q["directional_samples"],0);self.assertEqual(q["max_sample_marker_slip_mm"],0)

    def test_independent_map_inverse_and_sampling_verification(self):
        m=fit3(self.g,[.05,.08,.13,.06,.02],config()["boundary"])
        p=map_probes(self.g);np.testing.assert_allclose(inverse_points(map_points(p,self.g,m),self.g,m),p,atol=1e-10)
        v=map_check(self.g,m,p,voxel_samples(self.labels,self.a))
        self.assertLess(v["max_determinant_error"],1e-7)
        self.assertLess(v["max_inverse_error_mm"],1e-8)
        bad=copy.deepcopy(m);bad["axial_strain"][4]+=.2
        with self.assertRaises(ValueError):map_check(self.g,bad,p,voxel_samples(self.labels,self.a))

    def test_evidence_tampering_and_source_identity(self):
        e=derive(self.labels,self.a,self.g,self.frames,self.report["lobes_mask_sha256"])
        for mutant in [
            lambda z:z.update(lobes_mask_sha256="b"*64),
            lambda z:z["frames"][0].update(time_s=1),
            lambda z:z["contacts"]["LUL:LLL"].update(sampled_faces=999),
            lambda z:z["frames"][0]["interfaces"]["LLL:RUL"].update(max_sample_marker_slip_mm=1),
            lambda z:z["frames"][0]["verification"].update(max_determinant_error=.01),
            lambda z:z["frames"][0]["verification"]["lobes"]["LUL"].update(published_delta_fraction=.5)]:
            v=copy.deepcopy(e);mutant(v)
            with self.assertRaises(ValueError):validate_evidence(v,self.report)
    def test_sampling_budget_large_contact(self):
        lab=np.broadcast_to((np.arange(10)//2+1)[:,None,None],(10,48,48)).astype(np.uint8)
        g=contact_samples(lab,np.eye(4))["LUL:LLL"][0]
        self.assertEqual(g[1],2304);self.assertEqual(len(g[3]),512)
        self.assertEqual(len(voxel_samples(lab,np.eye(4))["LUL"][1]),1024)

if __name__=="__main__":unittest.main()
