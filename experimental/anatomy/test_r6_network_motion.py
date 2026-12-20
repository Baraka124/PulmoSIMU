import copy,json,tempfile,unittest
from pathlib import Path
import numpy as np
from r6_network_motion import prepare,edge_metrics,aggregate,derive,validate_evidence,MAX_EDGES_PER_LOBE
from regional_twin import sha

class NetworkMotionTests(unittest.TestCase):
    def setUp(self):
        self.labels=np.ones((5,5,14),dtype=np.uint8);self.a=np.eye(4)
        self.g={"knots":np.linspace(0,12,13),"pivot":np.array([2.,2.])}
        self.m={"axial_displacement_mm":[0.]*13,"axial_strain":[0.]*12,"transverse_R_amplitude":0.,"transverse_A_amplitude":0.}
        self.frames=[{"time_s":0.,"deformation":self.m},{"time_s":1.,"deformation":{**self.m,"axial_displacement_mm":(.1*(self.g["knots"]-12)).tolist(),"axial_strain":[.1]*12}}]
        p=[[2,2,1],[2,2,2],[3,2,2],[3,2,3],[3,2,4]]
        self.net={"state":"REVIEW_PENDING","nodes_ijk":p,"nodes_ras_mm":p,"node_lobes":[1]*5,"seam_nodes":[False,False,False,False,True],"edges":[[0,1],[1,2],[2,3],[3,4]]}

    def test_identity_axial_area_and_seam_exclusion(self):
        meta,v=prepare(self.net,self.labels,self.a)
        self.assertEqual(meta["source_edges"],4);self.assertEqual(meta["eligible_edges"],3);self.assertEqual(meta["excluded_edges"],1)
        self.assertEqual(meta["lobes"]["LUL"]["sampled_edges"],3)
        self.assertEqual(meta["lobes"]["LLL"]["sampled_edges"],0)
        base=aggregate([edge_metrics(*v["LUL"],self.g,self.m)])
        self.assertAlmostEqual(base["length_ratio"],1);self.assertAlmostEqual(base["effective_area_ratio"],1);self.assertEqual(base["rms_midpoint_displacement_mm"],0)
        r,a,_,_=edge_metrics(*v["LUL"],self.g,self.frames[1]["deformation"])
        np.testing.assert_allclose(r,[1.1,1,1.1],atol=1e-10)
        np.testing.assert_allclose(a,[1,1.1,1],atol=1e-10)

    def test_graph_integrity(self):
        for key,bad in [("edges",[[0,4]]),("edges",[[0,1],[1,0]]),("node_lobes",[2]*5),("nodes_ras_mm",[[0,0,0]]*5),("seam_nodes",[0]*5)]:
            v=copy.deepcopy(self.net);v[key]=bad
            with self.assertRaises(ValueError):prepare(v,self.labels,self.a)

    def test_sample_budget_preserves_source_length_weights(self):
        # Long manufactured native grid graph; no clinical anatomy.
        n=4096;points=np.column_stack((np.zeros(n,dtype=int),np.zeros(n,dtype=int),np.arange(n)))
        v={"state":"REVIEW_PENDING","nodes_ijk":points.tolist(),"nodes_ras_mm":points.tolist(),"node_lobes":[1]*n,"seam_nodes":[False]*n,"edges":[[i,i+1] for i in range(n-1)]}
        meta,g=prepare(v,np.ones((2,2,n),dtype=np.uint8),self.a)
        self.assertEqual(meta["eligible_edges"],n-1);self.assertEqual(meta["sampled_edges"],MAX_EDGES_PER_LOBE)
        self.assertAlmostEqual(g["LUL"][3].sum(),n-1)
        self.assertEqual(meta["state"],"PARTIAL_REVIEW_PENDING")

    def test_hash_bound_motion_partial_and_no_feedback(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"network-graph.json";sources={k:{"state":"AVAILABLE","sha256":"a"*64} for k in ("lobes","airway","artery","vein")}
            atlas={"ct_sha256":"b"*64,"sources":sources,"assets":{}}
            unavailable=derive(td,atlas,self.labels,self.a,self.g,self.frames)
            self.assertTrue(validate_evidence(unavailable,self.frames));self.assertEqual(unavailable["state"],"UNAVAILABLE")
            bad=copy.deepcopy(self.net);bad["node_lobes"]=[5]*5
            doc={"schema":"pulmo.atlas-networks/1","ct_sha256":atlas["ct_sha256"],"sources":sources,"source_shape":list(self.labels.shape),"voxel_to_ras_mm":self.a.tolist(),"tile_seams_connected":False,"cross_network_connectivity_inferred":False,"review":"PENDING","clinical_navigation_allowed":False,"networks":{"airway":self.net,"artery":self.net,"vein":bad}}
            p.write_text(json.dumps(doc));atlas["assets"]["atlas/network-graph.json"]={"sha256":sha(p),"bytes":p.stat().st_size}
            old=sha(p);report=derive(td,atlas,self.labels,self.a,self.g,self.frames)
            self.assertEqual(sha(p),old);self.assertEqual(report["state"],"PARTIAL_REVIEW_PENDING");self.assertFalse(report["feedback_applied"])
            self.assertEqual(report["networks"]["vein"]["state"],"REJECTED")
            self.assertTrue(validate_evidence(report,self.frames,old))
            self.assertEqual(report["networks"]["airway"]["frames"][0]["lobes"]["LLL"],None)
            modified=copy.deepcopy(report);modified["networks"]["airway"]["frames"][1]["time_s"]=.9
            with self.assertRaises(ValueError):validate_evidence(modified,self.frames,old)
            p.write_text("changed")
            with self.assertRaises(ValueError):derive(td,atlas,self.labels,self.a,self.g,self.frames)

if __name__=="__main__":unittest.main()
