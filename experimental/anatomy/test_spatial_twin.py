import json,tempfile,unittest
from pathlib import Path
import numpy as np
from spatial_twin import run,solve,sha

class SpatialTests(unittest.TestCase):
    def test_series(self):
        p,q,n,a,r=solve(4,[[0,1],[1,2],[2,3]],[1.,2.,3.],{0:6.,3:0.})
        np.testing.assert_allclose(q,[1,1,1]);np.testing.assert_allclose(p,[6,5,3,0]);self.assertLess(r,1e-12)
    def test_disconnected(self):
        p,q,n,a,r=solve(4,[[0,1],[2,3]],[1.,1.],{0:2.,1:0.})
        self.assertFalse(a[2]);self.assertTrue(np.isnan(p[3]))
    def test_publication(self):
        net={"nodes_ras_mm":[[0,0,0],[1,0,0],[2,0,0]],"radii_mm":[1,1,1],"edges":[[0,1],[1,2]],"degrees":[1,2,1],"seam_nodes":[False]*3,"node_lobes":[1]*3}
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);a=root/"atlas";a.mkdir();out=root/"out"
            (a/"network-graph.json").write_text(json.dumps({"schema":"pulmo.atlas-networks/1","ct_sha256":"a"*64,"networks":{k:net for k in ("airway","artery","vein")}}))
            (a/"territories.json").write_text(json.dumps({"schema":"pulmo.atlas-territories/1","ct_sha256":"a"*64,"territories":{"seeds":[{"id":7,"airway_node_id":2}]}}))
            p=dict(operator_parameters_attested=True,parameter_source="ASSUMED_RESEARCH",air_viscosity_Pa_s=1.8e-5,blood_viscosity_Pa_s=.003,airway_inlet_pressure_Pa=20,alveolar_pressure_Pa=0,arterial_pressure_Pa=1000,venous_pressure_Pa=100,roots={"airway":0,"artery":0,"vein":0},terminal_pairs=[{"airway":2,"artery":2,"vein":2,"microvascular_resistance_Pa_s_m3":1e9,"fresh_fraction":.7}],scenarios=[{"name":"narrow","network":"airway","edge_ids":[0,1],"radius_factor":.5}])
            r=run(a,out,p);b=r["baseline"]["terminals"][0];s=r["scenarios"][0]["terminals"][0]
            self.assertAlmostEqual(s["fresh_L_min"]/b["fresh_L_min"],1/16);self.assertEqual(b["territory_id"],7);self.assertEqual(r["graph_sha256"],sha(a/"network-graph.json"))
            self.assertEqual(r["baseline"]["lobes"]["2"]["V_Q"],None)
            p["terminal_pairs"][0]["artery"]=0
            with self.assertRaises(ValueError):run(a,root/"bad",p)
if __name__=="__main__":unittest.main()
