import copy
import unittest
from regional_twin import LOBES,validate,solve

def params():
    row=dict(airway_length_mm=100,airway_radius_mm=2,fresh_fraction=.7,arterial_resistance_Pa_s_m3=1e8,microvascular_resistance_Pa_s_m3=2e8,venous_resistance_Pa_s_m3=1e8)
    return dict(operator_parameters_attested=True,parameter_source="ASSUMED_RESEARCH",air_viscosity_Pa_s=1.8e-5,airway_inlet_pressure_Pa=20,alveolar_pressure_Pa=0,arterial_pressure_Pa=2000,venous_pressure_Pa=500,lobes={l:dict(row) for l in LOBES},perturbations=[])

class TwinTests(unittest.TestCase):
    def test_radius_fourth_power(self):
        p=params();validate(p);a=solve(p);b=solve(p,{"lobe":"LUL","factors":{"airway_radius_factor":.5}})
        self.assertAlmostEqual(b["lobes"]["LUL"]["airway_flow_L_min"]/a["lobes"]["LUL"]["airway_flow_L_min"],1/16)
        self.assertEqual(a["lobes"]["RUL"],b["lobes"]["RUL"] | {"ventilation_fraction":a["lobes"]["RUL"]["ventilation_fraction"]})
    def test_pressure_and_fraction(self):
        p=params();validate(p);r=solve(p)
        self.assertAlmostEqual(sum(x["perfusion_fraction"] for x in r["lobes"].values()),1)
        self.assertAlmostEqual(sum(x["ventilation_fraction"] for x in r["lobes"].values()),1)
        self.assertAlmostEqual(r["totals"]["blood_flow_L_min"],5*1500/4e8*60000)
        self.assertLess(r["lobes"]["LUL"]["pressure_balance_residual_Pa"],1e-8)
    def test_reject_invalid(self):
        p=params();p["lobes"]["LUL"]["airway_radius_mm"]=0
        with self.assertRaises(ValueError):validate(p)
        p=params();p["operator_parameters_attested"]=False
        with self.assertRaises(ValueError):validate(p)

if __name__=="__main__":unittest.main()
