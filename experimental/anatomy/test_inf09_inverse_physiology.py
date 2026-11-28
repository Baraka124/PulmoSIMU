import unittest
import tempfile
import json
from pathlib import Path
import numpy as np
from computational_assets import file_hash
from inverse_network_physiology import fit
from inverse_physiology_workflow import run

def parameter(name,kind,ids):
    return {"name":name,"kind":kind,"ids":ids,"lower_multiplier":.25,"upper_multiplier":4.,"initial_multiplier":1.}

def fixture():
    t=np.arange(21)*.1;pressure=np.full(len(t),100.)
    R=2e6;C=5e-7
    p=100*(1-(1+.1/(R*C))**(-np.arange(len(t))))
    q=(100-p)/R
    edges=[{"id":0,"start":0,"end":1,"resistance_Pa_s_m3":1e6}]
    params=[parameter("R","resistance",[0]),parameter("C","compliance",[1])]
    obs=[{"quantity":name,"id":ident,"sample_indices":idx,"values":values[idx].tolist(),"sigma":sigma,"partition":part}
         for name,ident,values,sigma in (("pressure_Pa",1,p,.1),("flow_m3_s",0,q,1e-7))
         for idx,part in ((list(range(0,16)),"fit"),(list(range(16,21)),"holdout"))]
    return edges,t,pressure,params,obs

class InverseTests(unittest.TestCase):
    def test_analytic_recovery(self):
        e,t,p,params,obs=fixture()
        a,r=fit(e,t,{0:p},{1:1e-6},{1:0.},parameters=params,observations=obs)
        self.assertAlmostEqual(r["estimates"][0]["multiplier"],2.,places=5)
        self.assertAlmostEqual(r["estimates"][1]["multiplier"],.5,places=5)
        self.assertEqual(r["local_sensitivity_rank"],2)
        self.assertFalse(r["identifiability_review_required"])
        self.assertLess(r["fit_weighted_RMSE"],1e-5)
        self.assertLess(r["holdout_weighted_RMSE"],1e-5)
    def test_nonidentifiable_pressure_only(self):
        e,t,p,params,obs=fixture()
        a,r=fit(e,t,{0:p},{1:1e-6},{1:0.},parameters=params,observations=obs[:2])
        self.assertLess(r["fit_weighted_RMSE"],1e-5)
        self.assertLess(r["local_sensitivity_rank"],2)
        self.assertTrue(r["identifiability_review_required"])
    def test_partition_and_parameter_guards(self):
        e,t,p,params,obs=fixture()
        with self.assertRaisesRegex(ValueError,"Duplicate observation"):
            fit(e,t,{0:p},{1:1e-6},{1:0.},parameters=params,observations=obs+[dict(obs[0],partition="holdout")])
        with self.assertRaisesRegex(ValueError,"Overlapping"):
            fit(e,t,{0:p},{1:1e-6},{1:0.},parameters=params+[parameter("duplicate","resistance",[0])],observations=obs)
    def test_source_bound_workflow(self):
        e,t,p,params,obs=fixture()
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);parent=root/"network";parent.mkdir()
            f=parent/"network.json";f.write_text(json.dumps({"edges":e,"selected_branch_ids":[0]}))
            (parent/"flow-experiment.json").write_text(json.dumps({"schema":"pulmo.anatomical-flow-experiment/1","structure":"airway_lumen","ct_sha256":"a"*64,"mask_sha256":"b"*64,"selected_branch_count":1,"assets":{"network.json":{"bytes":f.stat().st_size,"sha256":file_hash(f)}}}))
            cfg={"times_s":t.tolist(),"pressure_waveforms_Pa":{"0":p.tolist()},"compliances_m3_Pa":{"1":1e-6},"initial_pressures_Pa":{"1":0.},
                 "quadratic_losses_Pa_s2_m6":{},"injection_waveforms_m3_s":{},"parameters":params,"observations":obs,
                 "measurement_source":"Analytical regression fixture","operator_measurements_and_parameters_attested":True,"max_evaluations":60}
            r=run(parent,root/"out",cfg)
            self.assertEqual(len(r["assets"]),3)
            self.assertFalse(r["identifiability_review_required"])
            with np.load(root/"out"/"fitted-fields.npz",allow_pickle=False) as z:
                self.assertEqual(z["weighted_fit_sensitivity"].shape,(32,2))
            f.write_text(f.read_text()+" ")
            with self.assertRaisesRegex(ValueError,"integrity"):run(parent,root/"bad",cfg)
