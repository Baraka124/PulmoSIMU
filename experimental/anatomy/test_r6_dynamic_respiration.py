import copy,json,math,sys,tempfile,types,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from r6_dynamic_respiration import LOBES,mechanics,geometry,fit,run,validate,sha

def params():
    return dict(operator_parameters_attested=True,parameter_source="ASSUMED_RESEARCH",period_s=4,cycles=3,steps_per_cycle=100,airway_opening_pressure_Pa=0,pleural_pressure_swing_Pa=250,central_resistance_Pa_s_m3=2e5,
                lobes={l:dict(reference_gas_volume_ml=800,compliance_ml_Pa=.5,resistance_Pa_s_m3=8e5,regional_effort_factor=1) for l in LOBES})

def mask():
    a=np.zeros((8,8,15),dtype=np.uint8)
    for i in range(5):a[1:7,1:7,3*i:3*i+3]=i+1
    return a

class DynamicTests(unittest.TestCase):
    def test_equilibrium_and_symmetry(self):
        p=params();p["pleural_pressure_swing_Pa"]=0
        f,s=mechanics(p);np.testing.assert_allclose(f[-1]["volume_ml"],[800]*5);self.assertEqual(f[-1]["total_flow_L_s"],0)
        self.assertEqual(s["LUL"]["inspired_ml"],0)
        f,s=mechanics(params());self.assertAlmostEqual(s["RLL"]["inspired_share"],.2)
        self.assertGreater(s["LUL"]["inspired_ml"],0);self.assertGreater(s["LUL"]["expired_ml"],0)
        self.assertLess(max(x["pressure_balance_residual_Pa"] for x in f),1e-8)
        self.assertAlmostEqual(s["LUL"]["inspired_ml"]-s["LUL"]["expired_ml"],s["LUL"]["net_volume_drift_ml"])
    def test_pressure_step_exact_backward_euler(self):
        p=params();p.update(pleural_pressure_swing_Pa=0,airway_opening_pressure_Pa=100,central_resistance_Pa_s_m3=0,cycles=1)
        f,_=mechanics(p);dt=4/100;tau=.5e-6*8e5
        expected=800+50*(1-(1+dt/tau)**-1)
        self.assertAlmostEqual(f[1]["volume_ml"][0],expected,places=9)
    def test_resistance_effort_and_shared_airway(self):
        p=params();f,s=mechanics(p);p["lobes"]["LUL"]["resistance_Pa_s_m3"]*=10
        g,t=mechanics(p);self.assertLess(t["LUL"]["volume_excursion_ml"],s["LUL"]["volume_excursion_ml"])
        self.assertNotAlmostEqual(t["RUL"]["volume_excursion_ml"],s["RUL"]["volume_excursion_ml"])
        p["lobes"]["LUL"]["regional_effort_factor"]=0;g,t=mechanics(p)
        self.assertTrue(all(math.isfinite(x["total_flow_L_s"]) for x in g))
    def test_invalid_parameters_and_volume(self):
        p=params();p["operator_parameters_attested"]=False
        with self.assertRaises(ValueError):validate(p)
        p=params();p["lobes"]["LUL"]["reference_gas_volume_ml"]=10;p["lobes"]["LUL"]["compliance_ml_Pa"]=20
        with self.assertRaises(ValueError):mechanics(p)
    def test_native_geometry_oblique_and_shared_map(self):
        a=np.eye(4);a[:3,:3]=[[1,0,0],[0,0,-2],[0,1.5,0]]
        k,w,s,n=geometry(mask(),a);self.assertEqual(n.tolist(),[108]*5);np.testing.assert_allclose(w.sum(axis=1),1)
        self.assertEqual(len(s[0]),108);self.assertTrue(all(k[0]<=p[2]<=k[-1] for l in s for p in l))
        for target in ([.1]*5,[.8]*5,[0]*5):
            out=fit(k,w,target);u=np.array(out["axial_displacement_mm"])
            self.assertEqual(u[-1],0);np.testing.assert_allclose(np.diff(u)/np.diff(k),out["axial_strain"])
            self.assertGreater(out["jacobian_min"],0)
            if target[0]==.8:self.assertEqual(out["fit_state"],"LIMITED")
            if target[0]==.1:self.assertLess(out["max_abs_residual_fraction"],.001)
    def test_lineage_publication_with_loader_stub(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);parent=root/"atlas";parent.mkdir();lm=root/"lung-model";lm.mkdir()
            m=lm/"lobes.nii.gz";m.write_bytes(b"synthetic fixture")
            t=parent/"territories.json";t.write_text(json.dumps(dict(schema="pulmo.atlas-territories/1",ct_sha256="a"*64,source_lobes_sha256=sha(m),lobar_geometry={"lobes":{l:{"voxels":108} for l in LOBES}})))
            q=parent/"quality.json";q.write_text(json.dumps(dict(schema="pulmo.computational-atlas/1",ct_sha256="a"*64,sources={"lobes":{"sha256":sha(m)}},assets={"atlas/territories.json":{"sha256":sha(t)}},source_shape=list(mask().shape),voxel_to_ras_mm=np.eye(4).tolist(),clinical_navigation_allowed=False)))
            stub=types.SimpleNamespace(load_mask=lambda *a:mask())
            with patch.dict(sys.modules,{"atlas_pipeline":stub}):
                report=run(parent,root/"out",params())
                self.assertEqual(report["lobes_mask_sha256"],sha(m));self.assertEqual(len(report["last_cycle"]["frames"]),101)
                self.assertEqual(report["assets"]["experiment.json"]["sha256"],sha(root/"out"/"experiment.json"))
                m.write_bytes(b"changed")
                with self.assertRaises(ValueError):run(parent,root/"rejected",params())
                self.assertFalse((root/"rejected").exists())

if __name__=="__main__":unittest.main()
