import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from computational_assets import file_hash
from steady_network_physics import solve
from anatomical_flow_network import build,simulate
from anatomical_flow_workflow import run

def edge(k,i,j,r):return {"id":k,"start":i,"end":j,"resistance_Pa_s_m3":r}

class FlowTests(unittest.TestCase):
    def test_series(self):
        r=solve([edge(0,0,1,2e6),edge(1,1,2,3e6)],{0:100,2:0},{})
        self.assertAlmostEqual(r["nodes"][1]["pressure_Pa"],60)
        for e in r["edges"]:self.assertAlmostEqual(e["flow_m3_s"],2e-5)
        self.assertLess(r["quality"]["max_internal_mass_balance_m3_s"],1e-12)
        self.assertAlmostEqual(r["quality"]["viscous_dissipation_W"],.002)

    def test_parallel_cycle(self):
        r=solve([edge(0,0,1,1e6),edge(1,0,1,2e6)],{0:100,1:0},{})
        self.assertAlmostEqual(r["edges"][0]["flow_m3_s"],1e-4)
        self.assertAlmostEqual(r["edges"][1]["flow_m3_s"],5e-5)
        self.assertAlmostEqual(r["nodes"][0]["net_injection_m3_s"],1.5e-4)

    def test_mixed_boundaries(self):
        r=solve([edge(0,0,1,2e6),edge(1,1,2,3e6)],{2:0},{0:1e-5})
        self.assertAlmostEqual(r["nodes"][0]["pressure_Pa"],50)
        self.assertAlmostEqual(r["nodes"][1]["pressure_Pa"],30)

    def test_boundary_guards(self):
        with self.assertRaises(ValueError):solve([edge(0,0,1,1e6)],{0:1},{})
        with self.assertRaises(ValueError):solve([edge(0,0,1,1e6),edge(1,2,3,1e6)],{0:1,1:0},{2:0,3:0})

class AnatomyTests(unittest.TestCase):
    def data(self):
        g={"schema":"pulmo.anatomical-branch-graph/1","nodes_ras_mm":[[0,0,0],[0,0,10]],
           "branches":[{"id":0,"start":0,"end":1,"length_mm":10,"closed":False}]}
        m={"schema":"pulmo.branch-morphometry/1","sections":[{"branch_id":0,"arc_mm":t,"area_mm2":np.pi*4,"status":"ESTIMATED"} for t in (2,5,8)]}
        return g,m
    def test_circular_resistance(self):
        g,m=self.data()
        n=build(g,m,[0],viscosity_pa_s=1.8e-5,density_kg_m3=1.2,max_gap_mm=4)
        expected=8*1.8e-5*.01/(np.pi*.002**4)
        self.assertAlmostEqual(n["edges"][0]["resistance_Pa_s_m3"],expected)
        r=simulate(n,{0:1,1:0},{})
        self.assertAlmostEqual(r["edges"][0]["flow_m3_s"],1/expected)
        self.assertGreater(r["edges"][0]["maximum_sampled_Reynolds_proxy"],0)
        with self.assertRaises(ValueError):build(g,m,[0],viscosity_pa_s=1.8e-5,density_kg_m3=1.2,max_gap_mm=1)
    def test_workflow_integrity(self):
        g,m=self.data()
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);pkg=root/"branches";pkg.mkdir()
            common={"ct_sha256":"a"*64,"mask_sha256":"b"*64,"structure":"airway_lumen","shape":[3,3,20],"voxel_to_ras_mm":np.eye(4).tolist()}
            assets={}
            for name,obj in (("branch-graph.json",g),("branch-morphometry.json",m)):
                p=pkg/name;p.write_text(json.dumps({**obj,**common}))
                assets[name]={"bytes":p.stat().st_size,"sha256":file_hash(p)}
            (pkg/"branch-analysis.json").write_text(json.dumps({"schema":"pulmo.branch-analysis/1",**common,"assets":assets}))
            config={"selected_branch_ids":[0],"viscosity_Pa_s":1.8e-5,"density_kg_m3":1.2,"max_gap_mm":4,
                    "pressures_Pa":{"0":1,"1":0},"injections_m3_s":{},"operator_selection_attested":True}
            r=run(pkg,root/"out",config)
            self.assertEqual(r["selected_branch_count"],1)
            self.assertEqual(len(r["assets"]),3)
            self.assertFalse(r["source_files_rehashed"])
            p=pkg/"branch-graph.json";p.write_text(p.read_text()+" ")
            with self.assertRaisesRegex(ValueError,"integrity"):run(pkg,root/"bad",config)
