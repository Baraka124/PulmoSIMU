import copy, unittest
import numpy as np
from test_r6_coupled_respiration import config, mask, geometry3, mechanics
from r6_temporal_audit import derive, validate_evidence, alternate_steps, compare, primary_frames

class TemporalAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g=geometry3(mask(),np.eye(4))
        cls.p=config()
        frames,summary=mechanics(cls.p,cls.g)
        cls.report={"parameters":cls.p,"lobes_mask_sha256":"a"*64,"last_cycle":{"frames":frames,"summary":summary}}
        cls.audit=derive(cls.report,cls.g)

    def test_budget(self):
        for n,c,expected in [(40,1,80),(50,1,100),(70,8,40),(100,8,50),(101,1,50),(200,5,100)]:
            p=config();p["mechanics"].update(steps_per_cycle=n,cycles=c)
            self.assertEqual(alternate_steps(p),expected)
            self.assertLessEqual(expected*c,1000)

    def test_independent_comparison(self):
        self.assertEqual(self.audit["state"],"WITHIN_DESCRIPTIVE_TOLERANCE")
        self.assertEqual(len(self.audit["alternate_frames"]),101)
        self.assertTrue(validate_evidence(self.audit,self.report))
        self.assertEqual(self.report["parameters"]["mechanics"]["steps_per_cycle"],50)
        self.assertLess(self.audit["primary_balance"]["max_discrete_volume_error_ml"],1e-6)

    def test_tampering(self):
        for field in ("volume_ml","flow_L_s","pleural_pressure_Pa","mapped_fraction","effective_resistance_Pa_s_m3"):
            a=copy.deepcopy(self.audit);a["alternate_frames"][10][field][0]+=1
            with self.subTest(field=field),self.assertRaises(ValueError):validate_evidence(a,self.report)
        for k,v in (("clinical_validation",True),("primary_solution_replaced",True),("lobes_mask_sha256","b"*64),("state","TIME_GRID_REVIEW_REQUIRED"),("alternate_steps_per_cycle",50)):
            a=copy.deepcopy(self.audit);a[k]=v
            with self.subTest(field=k),self.assertRaises(ValueError):validate_evidence(a,self.report)
        a=copy.deepcopy(self.audit);a["comparison"]["lobes"]["LUL"]["max_volume_difference_ml"]+=1
        with self.assertRaises(ValueError):validate_evidence(a,self.report)
        r=copy.deepcopy(self.report);r["last_cycle"]["frames"][2]["deformation"]["target_volume_fraction"][0]+=.01
        with self.assertRaises(ValueError):validate_evidence(self.audit,r)

    def test_explicit_review_and_unavailable(self):
        rows=primary_frames(self.report);alt=copy.deepcopy(self.audit["alternate_frames"]);alt[20]["volume_ml"][0]+=100
        self.assertEqual(compare(rows,alt,self.p)["state"],"TIME_GRID_REVIEW_REQUIRED")
        def rejected(*args):raise ValueError("solver rejected")
        a=derive(self.report,self.g,rejected)
        self.assertEqual(a["state"],"ALTERNATE_RUN_UNAVAILABLE")
        self.assertNotIn("comparison",a);self.assertTrue(validate_evidence(a,self.report))

if __name__=="__main__":unittest.main()
