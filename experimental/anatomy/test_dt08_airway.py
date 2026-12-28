"""Manufactured native-grid tree, no patient data."""
import copy
import hashlib
import json
import math
import unittest
from dt08_airway import analyze

def fixture():
    # One central 1 mm branch followed by 5 identical 1 mm parallel branches.
    identity=[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]
    nodes=[[4,4,3],[4,4,4],[3,4,4],[4,3,4],[5,4,4],[4,5,4],[4,4,5]]
    receipt={"ct_sha256":"a"*64,"lobes_sha256":"b"*64,"airway_sha256":"c"*64,"same_source_attested":True}
    anatomy={"schema":"pulmo.dt08-source-anatomy/1","state":"NATIVE_LOBES_REVIEW_PENDING",
             "clinical_validated":False,"anatomical_review":"PENDING","ct_sha256":receipt["ct_sha256"],
             "lobes_sha256":receipt["lobes_sha256"],"grid":{"shape":[10,10,10],"affine_ras_mm":identity},
             "lobar":{"flags":[]}}
    net={"state":"REVIEW_PENDING","nodes_ijk":nodes,"nodes_ras_mm":copy.deepcopy(nodes),
         "edges":[[0,1],*[ [1,j] for j in range(2,7)]],"radii_mm":[.5]*7,
         "degrees":[1,6,1,1,1,1,1],"seam_nodes":[False]*7,"node_lobes":[0,0,1,2,3,4,5],
         "tile_seams_connected":False,"tiles":[{}],"foreground_voxels":7,"skeletonized_input_voxels":7,
         "blocked_input_voxels":0}
    graph={"schema":"pulmo.atlas-networks/1","ct_sha256":receipt["ct_sha256"],"source_shape":[10,10,10],
           "voxel_to_ras_mm":identity,"review":"PENDING","clinical_navigation_allowed":False,
           "tile_seams_connected":False,"sources":{k:{"state":"AVAILABLE","sha256":receipt[k+"_sha256"]} for k in ("lobes","airway")},
           "networks":{"airway":net}}
    params={"root_node_id":0,"root_attested":True,"boundary_basis":"ASSUMED_RESEARCH",
            "dynamic_viscosity_Pa_s":1.8e-5,"inlet_pressure_Pa":10,"terminal_pressure_Pa":0}
    return anatomy,graph,receipt,params

def run(a,g,r,p):
    raw=json.dumps(g).encode();r={**r,"graph_sha256":hashlib.sha256(raw).hexdigest()}
    return analyze(a,raw,r,p)

class Tests(unittest.TestCase):
    def test_analytic_series_parallel(self):
        a,g,r,p=fixture();s=run(a,g,r,p)
        single=8*p["dynamic_viscosity_Pa_s"]*.001/(math.pi*.0005**4)
        expected=single*(1+1/5)
        self.assertAlmostEqual(s["equivalent_resistance_Pa_s_m3"]/expected,1,places=12)
        self.assertAlmostEqual(s["root_inflow_L_min"],10/expected*60000,places=12)
        for row in s["lobes"].values():
            self.assertEqual(row["terminal_count"],1)
            self.assertAlmostEqual(row["terminal_flow_L_min"],s["root_inflow_L_min"]/5,places=12)
        self.assertLess(s["max_internal_mass_residual_m3_s"],1e-14)
        self.assertFalse(s["clinical_validated"])
    def test_radius_fourth_power_and_pressure_linearity(self):
        a,g,r,p=fixture();first=run(a,g,r,p)
        g["networks"]["airway"]["radii_mm"]=[1]*7;second=run(a,g,r,p)
        self.assertAlmostEqual(second["root_inflow_L_min"]/first["root_inflow_L_min"],16,places=10)
        p["inlet_pressure_Pa"]=20;third=run(a,g,r,p)
        self.assertAlmostEqual(third["root_inflow_L_min"]/second["root_inflow_L_min"],2,places=10)
    def test_receipt_mismatch(self):
        a,g,r,p=fixture()
        with self.assertRaises(ValueError):analyze(a,json.dumps(g).encode(),{**r,"graph_sha256":"d"*64},p)
        g["sources"]["airway"]["sha256"]="d"*64
        with self.assertRaises(ValueError):run(a,g,r,p)
    def test_missing_and_partitioned_withheld(self):
        a,g,r,p=fixture();a["state"]="SOURCE_VERIFIED_MASK_MISSING"
        with self.assertRaises(ValueError):run(a,g,r,p)
        a,g,r,p=fixture();g["networks"]["airway"]["state"]="PARTIAL_OR_PARTITIONED"
        with self.assertRaises(ValueError):run(a,g,r,p)
    def test_no_invented_terminals_or_seam_edges(self):
        for field,value in [("seam_nodes",[False,False,True,False,False,False,False]),
                            ("node_lobes",[0,0,0,2,3,4,5]),
                            ("edges",[[0,1],[1,2],[1,2],[1,4],[1,5],[1,6]])]:
            a,g,r,p=fixture();g["networks"]["airway"][field]=value
            with self.assertRaises(ValueError):run(a,g,r,p)
        a,g,r,p=fixture();p["root_attested"]=False
        with self.assertRaises(ValueError):run(a,g,r,p)
if __name__=="__main__":unittest.main()
