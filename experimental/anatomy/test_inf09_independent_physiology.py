import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from computational_assets import file_hash
from test_inf09_inverse_physiology import fixture
from independent_physiology_workflow import run
from transient_flow_workflow import run as transient
from export_computed_physiology import export

class SeparateAcquisitionTests(unittest.TestCase):
    def test_frozen_calibration_and_actual_computed_export(self):
        e,t,p,params,obs=fixture()
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);parent=root/"parent";parent.mkdir();f=parent/"network.json"
            f.write_text(json.dumps({"edges":e,"selected_branch_ids":[0]}))
            (parent/"flow-experiment.json").write_text(json.dumps({"schema":"pulmo.anatomical-flow-experiment/1","structure":"airway_lumen","ct_sha256":"a"*64,"mask_sha256":"b"*64,"selected_branch_count":1,"assets":{"network.json":{"bytes":f.stat().st_size,"sha256":file_hash(f)}}}))
            physical={"times_s":t.tolist(),"pressure_waveforms_Pa":{"0":p.tolist()},"compliances_m3_Pa":{"1":1e-6},"initial_pressures_Pa":{"1":0.},"quadratic_losses_Pa_s2_m6":{},"injection_waveforms_m3_s":{}}
            fit={**physical,"parameters":params,"observations":obs,"measurement_source":"Manufactured calibration","operator_measurements_and_parameters_attested":True,"max_evaluations":60}
            # Different manufactured excitation with analytic BE solution.
            pressure=np.full(len(t),60.);actual=60*(1-(1+.1/(2e6*5e-7))**(-np.arange(len(t))))
            evalcfg={**physical,"pressure_waveforms_Pa":{"0":pressure.tolist()},"observations":[{"quantity":"pressure_Pa","id":1,"sample_indices":list(range(len(t))),"values":actual.tolist(),"sigma":.1}],"operator_parameters_attested":True}
            ar=root/"fit.raw";br=root/"evaluation.raw";ar.write_text("manufactured fit");br.write_text("manufactured evaluation")
            a=root/"fit.json";b=root/"evaluation.json"
            for path,raw,cfg,name in ((a,ar,fit,"fit"),(b,br,evalcfg,"evaluation")):
                path.write_text(json.dumps({"acquisition_id":name,"raw_sha256":file_hash(raw),"measurement_basis":"Manufactured engineering fixture","operator_acquisition_attested":True,"config":cfg}))
            result=run(parent,a,ar,b,br,root/"out");self.assertFalse(result["evaluation_refitted"]);self.assertFalse(result["independent_validation_verified"]);self.assertLess(result["evaluation_weighted_RMSE"],1e-5)
            with self.assertRaises(ValueError):run(parent,a,ar,a,ar,root/"reject")
            cfg={**physical,"operator_parameters_attested":True};transient(parent,root/"transient",cfg)
            doc=export(root/"transient",root/"computed.json");self.assertEqual(doc["solved_count"],len(t));self.assertEqual(len(doc["channels"]),3);self.assertFalse(doc["anatomy_overlay_allowed"])
            (root/"transient"/"transient-trace.json").write_text("{}")
            with self.assertRaisesRegex(ValueError,"integrity"):export(root/"transient",root/"reject.json")
            print("PASS PHY10–11: frozen parameter evaluation with distinct manufactured excitation; actual transient export and tamper rejection",flush=True)
