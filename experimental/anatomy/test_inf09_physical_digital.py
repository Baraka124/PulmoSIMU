import unittest
import tempfile
import json
from pathlib import Path
import numpy as np
from computational_assets import file_hash
from experimental_measurements import calibrate,compare
from experimental_measurement_workflow import run

def settings():
    return {"quantity":"pressure","raw_unit":"mV","gain_SI_per_raw_unit":2.,
      "offset_SI":1.,"calibration_id":"analytical-test","valid_raw_range":[0,10],
      "clock_anchors":[[10,0],[12,2.0002],[14,4.0004]],
      "max_clock_residual_s":1e-6,"max_clock_drift_ppm":200}

class MeasurementTests(unittest.TestCase):
    def test_calibration_and_clock_alignment(self):
        t=np.arange(9.)*.5+10;v=np.arange(9.)
        a,r=calibrate(t,v,**settings())
        np.testing.assert_allclose(a["aligned_time_s"],(t-10)*1.0001,atol=1e-12)
        np.testing.assert_allclose(a["calibrated_values"],2*v+1)
        self.assertAlmostEqual(r["clock_drift_ppm"],100,places=6)
        self.assertEqual(r["valid_samples"],9)
        self.assertFalse(r["calibration_verified_independently"])
    def test_clock_and_range_guards(self):
        t=np.arange(9.)*.5+10;v=np.arange(9.)
        c=settings();c["max_clock_drift_ppm"]=50
        with self.assertRaisesRegex(ValueError,"Clock alignment"):calibrate(t,v,**c)
        c=settings();c["valid_raw_range"]=[1,7]
        a,r=calibrate(t,v,**c)
        self.assertEqual(r["valid_samples"],7)
        self.assertEqual(r["outside_calibration_range"],2)
        with self.assertRaisesRegex(ValueError,"increasing"):calibrate(t[::-1],v,**c)
    def test_gap_aware_comparison(self):
        measured={"aligned_time_s":np.array([0.,.5,1.,2.,3.,3.5,4.,5.]),
          "calibrated_values":np.array([1.,2.,3.,5.,7.,8.,9.,11.]),"valid_mask":np.ones(8)}
        a,r=compare(measured,[0,1,3,4],[2,4,8,10],max_model_gap_s=1.,measurement_sigma=.5)
        self.assertEqual(r["compared_samples"],6)
        np.testing.assert_allclose(a["residual"],1)
        self.assertAlmostEqual(r["RMSE"],1.)
        self.assertAlmostEqual(r["weighted_RMSE"],2.)
        self.assertEqual(a["comparison_valid_mask"].tolist(),[1,1,1,0,1,1,1,0])
    def test_source_linked_workflow(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);pkg=root/"model";pkg.mkdir()
            sensor=root/"sensor.csv";sensor.write_text("time_s,raw_value\n10,0\n11,1\n12,2\n13,3\n14,4\n")
            times=np.arange(5.)*1.0001
            f=pkg/"transient-fields.npz"
            np.savez_compressed(f,times_s=times,node_ids=np.array([3]),pressure_Pa=(2*np.arange(5.)+1)[:,None])
            h=file_hash(f);index=pkg/"transient-experiment.json"
            index.write_text(json.dumps({"schema":"pulmo.transient-flow-experiment/1","ct_sha256":"a"*64,"mask_sha256":"b"*64,
                "assets":{f.name:{"bytes":f.stat().st_size,"sha256":h}}}))
            c={"recording_id":"test-1","device_id":"test-device","measurement_source":"Analytical fixture",
               "calibration":settings(),"model_type":"network","model_manifest_sha256":file_hash(index),
               "model_field_sha256":h,"model_channel":{"quantity":"pressure","id":3},
               "max_model_gap_s":1.1,"measurement_sigma":.1,"operator_alignment_attested":True}
            r=run(sensor,pkg,root/"out",c)
            self.assertLess(r["comparison_quality"]["RMSE"],1e-10)
            self.assertEqual(r["sensor_csv_sha256"],file_hash(sensor))
            self.assertFalse(r["clinical_navigation_allowed"])
            c["model_field_sha256"]="0"*64
            with self.assertRaisesRegex(ValueError,"integrity"):run(sensor,pkg,root/"bad",c)
