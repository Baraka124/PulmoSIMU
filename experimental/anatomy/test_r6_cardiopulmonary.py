import copy
import json
import math
import tempfile
import unittest
from pathlib import Path
from r6_cardiopulmonary import LOBES, gas_exchange, solve, run, sha, SOURCE, OUTPUT, oxygen_content

def params():
    return dict(operator_parameters_attested=True,parameter_source="ASSUMED_RESEARCH",
                pulmonary_arterial_pressure_Pa=2000,pulmonary_venous_pressure_Pa=600,
                dry_gas_pressure_mmHg=713,fresh_gas_STPD_per_source_L=.83,inspired_O2_fraction=.21,
                hemoglobin_g_dL=15,venous_PO2_mmHg=40,venous_PCO2_mmHg=46,venous_CO2_content_ml_dL=52,
                CO2_slope_ml_dL_mmHg=.6,P50_mmHg=26.8,hill_exponent=2.7,
                lobes={l:dict(reference_vascular_resistance_Pa_s_m3=8.4e7,volume_resistance_coefficient=2,fresh_fraction=.7) for l in LOBES})

def source():
    frames=[]
    for i in range(51):
        t=i/10;theta=2*math.pi*i/50
        frames.append(dict(time_s=t,flow_L_s=[.15*math.sin(theta)]*5,alveolar_pressure_Pa=[100*math.sin(theta)]*5,
                           deformation=dict(achieved_voxel_center_volume_fraction=[.1*(1-math.cos(theta))]*5)))
    return dict(schema="pulmo.coupled-respiration-experiment/1",review="PENDING",clinical_navigation_allowed=False,
                lobes=list(LOBES),ct_sha256="a"*64,last_cycle=dict(frames=frames))

class CardioTests(unittest.TestCase):
    def test_constant_circuit_and_symmetry(self):
        p=params()
        for r in p["lobes"].values():r["volume_resistance_coefficient"]=0
        out=solve(source(),p)
        self.assertAlmostEqual(out["totals"]["mean_pulmonary_flow_L_min"],5.)
        for frame in out["frames"]:self.assertAlmostEqual(frame["pulmonary_flow_L_min"],5.)
        for r in out["lobes"].values():self.assertEqual(r,out["lobes"]["LUL"])
    def test_volume_feedback_and_waterfall(self):
        s=source();r=solve(s,params())
        self.assertLess(r["frames"][25]["pulmonary_flow_L_min"],r["frames"][0]["pulmonary_flow_L_min"])
        s["last_cycle"]["frames"][25]["alveolar_pressure_Pa"]=[3000]*5
        self.assertEqual(solve(s,params())["frames"][25]["pulmonary_flow_L_min"],0)
    def test_mass_balances_and_content_mixing(self):
        p=params();p["lobes"]["LUL"]["fresh_fraction"]=0
        t=solve(source(),p);v=t["totals"];q=t["lobes"]["LUL"]
        self.assertAlmostEqual(q["O2_uptake_ml_min"],0,places=7)
        self.assertAlmostEqual(q["end_capillary_O2_ml_dL"],oxygen_content(40,p))
        self.assertAlmostEqual(v["O2_mixing_residual_ml_min"],0,places=7)
        self.assertAlmostEqual(v["CO2_mixing_residual_ml_min"],0,places=7)
        self.assertGreater(v["oxygen_delivery_proxy_ml_min"],v["O2_uptake_ml_min"])
    def test_gas_limits(self):
        p=params();g=gas_exchange(2,0,p)
        self.assertAlmostEqual(g["alveolar_PO2_mmHg"],.21*713)
        self.assertEqual(g["alveolar_PCO2_mmHg"],0)
        self.assertEqual(g["O2_uptake_ml_min"],0)
        self.assertIsNone(gas_exchange(0,0,p)["alveolar_PO2_mmHg"])
        self.assertLess(gas_exchange(.1,1,p)["alveolar_PO2_mmHg"],gas_exchange(2,1,p)["alveolar_PO2_mmHg"])
        self.assertGreater(gas_exchange(.1,1,p)["alveolar_PCO2_mmHg"],gas_exchange(2,1,p)["alveolar_PCO2_mmHg"])
    def test_reject_invalid(self):
        p=params();p["hemoglobin_g_dL"]=float("nan")
        with self.assertRaises(ValueError):solve(source(),p)
        s=source();s["last_cycle"]["frames"][2]["time_s"]=0
        with self.assertRaises(ValueError):solve(s,params())
        s=source();s["clinical_navigation_allowed"]=True
        with self.assertRaises(ValueError):solve(s,params())
    def test_real_coupled_solver_interface(self):
        import numpy as np
        from test_r6_coupled_respiration import config,mask
        from r6_coupled_respiration import geometry3,mechanics
        frames,_=mechanics(config(),geometry3(mask(),np.eye(4)))
        s=source();s["last_cycle"]["frames"]=frames
        out=solve(s,params())
        self.assertEqual(len(out["frames"]),len(frames))
        self.assertGreater(out["totals"]["mean_pulmonary_flow_L_min"],0)
        self.assertGreater(out["totals"]["O2_uptake_ml_min"],0)
    def test_publication(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);parent=root/"parent";parent.mkdir();f=parent/SOURCE;f.write_text(json.dumps(source()))
            report=run(parent,root/"out",params())
            self.assertEqual(report["parent_manifest_sha256"],sha(f))
            self.assertEqual(report["assets"]["experiment.json"]["sha256"],sha(root/"out/experiment.json"))
            self.assertEqual(json.loads((root/"out"/OUTPUT).read_text()),report)
if __name__=="__main__":unittest.main()
