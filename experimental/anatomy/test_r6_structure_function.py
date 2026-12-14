import unittest, tempfile, json
from pathlib import Path
from r6_structure_function import hydraulic_network,compare,report
from regional_twin import run,solve,LOBES,sha
from test_r414_regional_twin import params
import math

def graph():
    return dict(state="PARTIAL_OR_PARTITIONED",nodes_ras_mm=[[0,0,i] for i in range(6)],radii_mm=[2]*6,
                edges=[[i,i+1] for i in range(5)],node_lobes=[1,1,2,2,0,0],seam_nodes=[False,False,False,True,False,False])

def context():
    return {l:dict(lobe_voxels=100,unassigned_voxels=20,mask_volumes_ml=dict(airway=1,artery=2,vein=3)) for l in LOBES}

class TestStructureFunction(unittest.TestCase):
    def test_geometry_units_and_exclusions(self):
        q=hydraulic_network(graph());r=q["lobes"]["LUL"]
        f=8/math.pi*.001/.002**4
        self.assertAlmostEqual(r["edge_hydraulic_factor_m_inv3"]["median"]/f,1)
        self.assertAlmostEqual(r["radius_scale_sensitivity_median_m_inv3"]["0.8"]/f,.8**-4)
        self.assertEqual(q["eligible_edges"],1)
        self.assertEqual(q["eligible_edges"]+q["excluded_seam_edges"]+q["excluded_cross_lobe_edges_after_seam_unassigned"]+q["excluded_unassigned_edges_after_seam"],5)
        self.assertIsNone(q["lobes"]["RLL"]["edge_hydraulic_factor_m_inv3"]["median"])
    def test_agrees_with_spatial_solver_edge_quadrature(self):
        from spatial_twin import graph as spatial_graph
        g=graph();g["degrees"]=[1,2,2,2,2,1]
        factors=spatial_graph(g)[2]
        self.assertAlmostEqual(hydraulic_network(g)["lobes"]["LUL"]["edge_hydraulic_factor_m_inv3"]["median"]/factors[0],1)
    def test_bad_geometry(self):
        g=graph();g["radii_mm"][0]=0
        with self.assertRaises(ValueError):hydraulic_network(g)
    def test_independent_comparison(self):
        p=params();base=solve(p);sc=solve(p,{"lobe":"LUL","factors":{"airway_radius_factor":.5}})
        data=compare(context(),base,[sc])
        r=data["lobes"]["LUL"]
        self.assertEqual(data["hydraulic_state"],"NOT_PUBLISHED")
        self.assertAlmostEqual(r["labeled_volume_fraction"],.2)
        self.assertAlmostEqual(r["scenario_envelope"]["V_Q"]["min"]/r["baseline_model"]["V_Q"],1/16)
        self.assertEqual(r["geometry"],{})
    def test_run_legacy_and_identity_reject(self):
        p=params()
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); c=context()
            for row in c.values():row["structures"]={k:{"mask_voxels":1,"mask_volume_ml":v} for k,v in row["mask_volumes_ml"].items()}
            (root/"vascular.json").write_text(json.dumps({"schema":"pulmo.atlas-vascular/1","ct_sha256":"a"*64,"regional_correspondence":{"state":"REVIEW_PENDING","lobes":c}}))
            q=run(root,root/"out",p)
            self.assertEqual(q["structure_function"]["hydraulic_state"],"NOT_PUBLISHED")
            (root/"hydraulic-quality.json").write_text(json.dumps(report({"airway":graph()},"b"*64,{},"c"*64)))
            with self.assertRaises(ValueError):run(root,root/"bad",p)
            self.assertFalse((root/"bad").exists())
            (root/"network-graph.json").write_text(json.dumps({"networks":{"airway":graph()}}))
            (root/"hydraulic-quality.json").write_text(json.dumps(report({"airway":graph()},"a"*64,{},sha(root/"network-graph.json"))))
            q=run(root,root/"linked",p)["structure_function"]
            self.assertEqual(q["hydraulic_sha256"],sha(root/"hydraulic-quality.json"))
            self.assertEqual(q["lobes"]["LUL"]["geometry"]["airway"]["edge_count"],1)
            self.assertEqual(q["model_inputs"]["lobes"]["LUL"]["airway_radius_mm"],2)
            self.assertEqual(q["lobes"]["LUL"]["baseline_model"],compare(context(),solve(p),[])["lobes"]["LUL"]["baseline_model"])
            (root/"network-graph.json").write_text("{}")
            with self.assertRaises(ValueError):run(root,root/"bad_digest",p)

if __name__=="__main__":unittest.main()
