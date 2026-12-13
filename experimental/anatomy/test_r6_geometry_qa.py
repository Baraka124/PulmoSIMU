import unittest
import numpy as np
from r6_geometry_qa import recover_lobes,sampled_surface_audit

class GeometryQA(unittest.TestCase):
    def setUp(self):
        self.p=np.array([[0.,0,0],[1,0,0],[0,1,0]])
        self.f=np.array([[0,1,2]])
    def test_budget_reallocation(self):
        layers=[("airway",self.p,np.tile(self.f,(4,1))),("LUL",self.p,np.tile(self.f,(5,1)))]
        masks=[("LUL",True),("LLL",True)]
        report={"LUL":{"state":"SURFACE_REVIEW_PENDING"},"LLL":{"state":"BLOCKED","reason":"NATIVE_FACE_BUDGET"}}
        def preview(mask,a,cap):return self.p,np.tile(self.f,(cap,1)),{"state":"DISPLAY_ONLY_RECOVERY"}
        result,audit=recover_lobes(layers,masks,report,np.eye(4),10,10,preview)
        self.assertEqual(audit["state"],"RECOVERED")
        self.assertEqual(sum(len(f) for _,_,f in result),10)
        self.assertIs(result[0][2],layers[0][2])
        self.assertFalse(report["LLL"]["display_refinement"]["scientific_geometry_available"])
    def test_atomic_failure(self):
        layers=[("LUL",self.p,np.tile(self.f,(5,1)))]
        report={"LUL":{"state":"SURFACE_REVIEW_PENDING"},"RLL":{"state":"BLOCKED","reason":"NATIVE_FACE_BUDGET"}}
        def preview(*args):raise ValueError("failed")
        result,audit=recover_lobes(layers,[("LUL",True),("RLL",True)],report,np.eye(4),6,6,preview)
        self.assertIs(result,layers)
        self.assertEqual(audit["state"],"GUARDED_REALLOCATION_FAILED")
        self.assertNotIn("display_refinement",report["LUL"])
    def test_absent_not_invented(self):
        report={"RLL":{"state":"BLOCKED","reason":"SOURCE_LABEL_ABSENT"}}
        result,audit=recover_lobes([],[],report,np.eye(4),6,6,None)
        self.assertEqual(result,[])
        self.assertEqual(audit["state"],"NOT_NEEDED")
    def test_metric_translation(self):
        result=sampled_surface_audit(self.p,self.f,self.p+[0,0,3],self.f)
        self.assertGreaterEqual(result["sampled_max_upper_mm"],3)
        self.assertFalse(result["exact_hausdorff"])
        self.assertFalse(result["self_intersections_assessed"])
if __name__=="__main__":unittest.main()
