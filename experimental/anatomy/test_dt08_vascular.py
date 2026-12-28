"""Manufactured source-native arterial/venous trees; no source or patient data."""
import copy
import hashlib
import json
import math
import unittest
from test_dt08_airway import fixture as airway_fixture
from dt08_vascular import analyze

def fixture():
    anatomy,atlas,receipt,_=airway_fixture()
    receipt.update(artery_sha256="d"*64,vein_sha256="e"*64)
    atlas["cross_network_connectivity_inferred"]=False
    artery=copy.deepcopy(atlas["networks"]["airway"])
    vein=copy.deepcopy(artery)
    # Spatially separated network in the same native image grid.
    for field in ("nodes_ijk","nodes_ras_mm"):
        vein[field]=[[p[0],p[1],p[2]+2] for p in vein[field]]
    atlas["networks"]={"artery":artery,"vein":vein}
    for k in ("artery","vein"):atlas["sources"][k]={"state":"AVAILABLE","sha256":receipt[k+"_sha256"]}
    params={"roots":{"artery":0,"vein":0},"roots_attested":True,"terminal_pairs_attested":True,"boundary_basis":"ASSUMED_RESEARCH",
            "blood_viscosity_Pa_s":.0035,"arterial_pressure_Pa":1000,"venous_pressure_Pa":0,
            "terminal_pairs":[{"artery_node_id":i,"vein_node_id":i,"microvascular_resistance_Pa_s_m3":1e8} for i in range(2,7)]}
    return anatomy,atlas,receipt,params

def run(a,g,r,p):
    raw=json.dumps(g).encode();return analyze(a,raw,{**r,"graph_sha256":hashlib.sha256(raw).hexdigest()},p)

class Tests(unittest.TestCase):
    def test_analytic_series_parallel_two_trees(self):
        a,g,r,p=fixture();s=run(a,g,r,p)
        edge=8*p["blood_viscosity_Pa_s"]*.001/(math.pi*.0005**4)
        expected=2*edge+(2*edge+1e8)/5
        self.assertAlmostEqual(s["equivalent_resistance_Pa_s_m3"]/expected,1,places=12)
        self.assertAlmostEqual(s["arterial_inflow_L_min"],1000/expected*60000,places=12)
        self.assertAlmostEqual(s["venous_outflow_L_min"],s["arterial_inflow_L_min"],places=12)
        self.assertAlmostEqual(s["paired_terminal_flow_L_min"],s["arterial_inflow_L_min"],places=12)
        for row in s["lobes"].values():
            self.assertEqual(row["paired_distal_terminals"],1)
            self.assertAlmostEqual(row["conditional_flow_L_min"],s["arterial_inflow_L_min"]/5,places=12)
        self.assertLess(s["max_internal_mass_residual_m3_s"],1e-14)
        self.assertFalse(s["clinical_validated"])
    def test_resistance_sensitivity(self):
        a,g,r,p=fixture();baseline=run(a,g,r,p)
        p["terminal_pairs"][0]["microvascular_resistance_Pa_s_m3"]*=4;changed=run(a,g,r,p)
        self.assertLess(changed["lobes"]["LUL"]["conditional_flow_L_min"],baseline["lobes"]["LUL"]["conditional_flow_L_min"])
        self.assertLess(changed["arterial_inflow_L_min"],baseline["arterial_inflow_L_min"])
    def test_missing_and_stale_sources(self):
        for edit in [lambda a,g,r,p:a.update(state="SOURCE_VERIFIED_MASK_MISSING"),
                     lambda a,g,r,p:r.update(artery_sha256="f"*64),
                     lambda a,g,r,p:g["sources"]["vein"].update(state="BLOCKED"),
                     lambda a,g,r,p:g.update(cross_network_connectivity_inferred=True),
                     lambda a,g,r,p:g["networks"]["vein"].update(state="PARTIAL_OR_PARTITIONED")]:
            a,g,r,p=fixture();edit(a,g,r,p)
            with self.assertRaises(ValueError):run(a,g,r,p)
    def test_no_inferred_or_cross_lobe_pairs(self):
        for edit in [lambda p:p.update(terminal_pairs_attested=False),
                     lambda p:p["terminal_pairs"].pop(),
                     lambda p:p["terminal_pairs"][0].update(vein_node_id=3),
                     lambda p:p["terminal_pairs"][0].update(microvascular_resistance_Pa_s_m3=0)]:
            a,g,r,p=fixture();edit(p)
            with self.assertRaises(ValueError):run(a,g,r,p)
    def test_stale_graph_and_native_seams(self):
        a,g,r,p=fixture()
        with self.assertRaises(ValueError):analyze(a,json.dumps(g).encode(),{**r,"graph_sha256":"f"*64},p)
        g["networks"]["artery"]["seam_nodes"][2]=True
        with self.assertRaises(ValueError):run(a,g,r,p)
if __name__=="__main__":unittest.main()
