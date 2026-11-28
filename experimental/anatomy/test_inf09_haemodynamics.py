import unittest
import tempfile
import json
from pathlib import Path
import numpy as np
from computational_assets import file_hash
from pulmonary_haemodynamics import run
from pulmonary_haemodynamics_workflow import run as workflow

def edge(k,i,j,r):return {"id":k,"start":i,"end":j,"resistance_Pa_s_m3":r}

def outlet(rp=2e6,rd=3e6,c=1e-7,p0=30.,pr=0.):
    return {"proximal_resistance_Pa_s_m3":rp,"distal_resistance_Pa_s_m3":rd,"compliance_m3_Pa":c,"initial_pressure_Pa":p0,"reservoir_pressure_Pa":pr}

class HaemodynamicsTests(unittest.TestCase):
    def test_rcr_equilibrium(self):
        # 60 Pa across 6e6 total resistance, 30 Pa at capacitor.
        a,r=run({"edges":[edge(0,0,1,1e6)]},[0,.1,.2],inlet_node=0,
            pressure_waveform_Pa=[60,60,60],outlets={1:outlet()})
        np.testing.assert_allclose(a["inlet_flow_m3_s"],1e-5,atol=1e-12)
        np.testing.assert_allclose(a["terminal_distal_flow_m3_s"],1e-5,atol=1e-12)
        self.assertLess(r["max_step_global_volume_residual_m3"],1e-12)
        self.assertAlmostEqual(r["terminal_beds"][0]["net_distal_flow_fraction"],1.)

    def test_pulsatile_storage_and_reversal(self):
        t=np.linspace(0,2,101);wave=1e-5*(1+np.sin(2*np.pi*t))
        a,r=run({"edges":[edge(0,0,1,1e6)]},t,inlet_node=0,flow_waveform_m3_s=wave,outlets={1:outlet()})
        np.testing.assert_allclose(a["inlet_flow_m3_s"],wave,atol=1e-12)
        self.assertGreater(np.ptp(a["terminal_storage_volume_m3"]),0)
        self.assertGreater(r["inlet_pulse_pressure_Pa"],0)
        self.assertLess(r["max_step_terminal_volume_residual_m3"],1e-12)
        self.assertLess(r["max_step_global_volume_residual_m3"],1e-12)

    def test_parallel_bed_allocation(self):
        # Common branch 1e6; two equal beds split flow equally.
        net={"edges":[edge(0,0,1,1e6),edge(1,1,2,1e6),edge(2,1,3,1e6)]}
        a,r=run(net,[0,.1,.2],inlet_node=0,flow_waveform_m3_s=[2e-5]*3,outlets={2:outlet(),3:outlet()})
        self.assertAlmostEqual(r["terminal_beds"][0]["net_distal_flow_fraction"],.5)
        np.testing.assert_allclose(a["terminal_distal_flow_m3_s"],1e-5,atol=1e-12)
        with self.assertRaisesRegex(ValueError,"terminal"):
            run(net,[0,.1],inlet_node=0,flow_waveform_m3_s=[2e-5]*2,outlets={2:outlet()})

    def test_workflow(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);pkg=root/"branches";pkg.mkdir()
            common={"ct_sha256":"a"*64,"mask_sha256":"b"*64,"structure":"pulmonary_artery","shape":[3,3,20],"voxel_to_ras_mm":np.eye(4).tolist()}
            g={"schema":"pulmo.anatomical-branch-graph/1","nodes_ras_mm":[[0,0,0],[0,0,10]],
               "branches":[{"id":0,"start":0,"end":1,"length_mm":10,"closed":False}]}
            m={"schema":"pulmo.branch-morphometry/1","sections":[{"branch_id":0,"arc_mm":t,"area_mm2":np.pi*4,"status":"ESTIMATED"} for t in (2,5,8)]}
            assets={}
            for name,obj in (("branch-graph.json",g),("branch-morphometry.json",m)):
                p=pkg/name;p.write_text(json.dumps({**obj,**common}))
                assets[name]={"bytes":p.stat().st_size,"sha256":file_hash(p)}
            (pkg/"branch-analysis.json").write_text(json.dumps({"schema":"pulmo.branch-analysis/1",**common,"assets":assets}))
            config={"selected_branch_ids":[0],"viscosity_Pa_s":.0035,"density_kg_m3":1060.,"max_gap_mm":4,
                "times_s":[0,.1,.2],"inlet_node":0,"pressure_waveform_Pa":None,"flow_waveform_m3_s":[1e-5]*3,
                "outlets":{"1":outlet()},"quadratic_losses_Pa_s2_m6":{},"operator_parameters_attested":True}
            r=workflow(pkg,root/"out",config)
            self.assertEqual(r["structure"],"pulmonary_artery")
            self.assertFalse(r["source_files_rehashed"])
            with np.load(root/"out"/"haemodynamic-fields.npz",allow_pickle=False) as z:
                self.assertEqual(z["terminal_distal_flow_m3_s"].shape,(3,1))
            p=pkg/"branch-graph.json";p.write_text(p.read_text()+" ")
            with self.assertRaisesRegex(ValueError,"integrity"):workflow(pkg,root/"bad",config)
