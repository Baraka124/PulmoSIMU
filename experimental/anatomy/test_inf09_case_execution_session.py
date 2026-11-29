import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from computational_assets import file_hash
from test_inf09_browser_case_intake import BrowserCaseIntake
from case_execution_session import initialize,geometry,experiment,status

class SessionTests(unittest.TestCase):
    def test_solid_session_with_real_fem_and_immutable_reuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);f=BrowserCaseIntake();src,_,_=f.fixture(root)
            work=root/"session";r=initialize(f.archive(root,src),work,{"protocol":"solid","preparation":{"region_label":1}})
            self.assertEqual(r["state"],"GEOMETRY_APPROVAL_REQUIRED")
            waiting=geometry(work);self.assertEqual(waiting["geometry_stages"]["domain"]["state"],"WAITING_APPROVAL")
            key=waiting["geometry_stages"]["domain"]["execution_key"]
            self.assertEqual(geometry(work,{"domain":key})["state"],"GEOMETRY_READY_FOR_REVIEW")
            geo=work/"geometry/stages/domain/package"
            meta=json.loads((geo/"domain.json").read_text())
            with np.load(geo/"volume-mesh.npz",allow_pickle=False) as z:x=z["nodes_ras_mm"]
            c=[{"node_id":i,"component":k,"displacement_mm":float(.01*(p[k]-x[:,k].min()))} for i,p in enumerate(x) for k in range(3)]
            p={"mesh_asset":"volume-mesh.npz","young_modulus_Pa":10000.,"poisson_ratio":.25,"constraints":c,"tractions":[],"body_force_N_m3":[0,0,0],"operator_material_and_boundary_attested":True}
            req={"mode":"linear","parameters":p};pending=experiment(work,"elastic-one",req)
            self.assertEqual(pending["state"],"WAITING_APPROVAL")
            self.assertFalse((work/"experiments/elastic-one").exists())
            k=pending["execution_key"]
            done=experiment(work,"elastic-one",req,k);self.assertEqual(len(done["experiments"]),1)
            self.assertTrue(done["experiments"][0]["view_available"])
            self.assertEqual(json.loads((work/"session-report.json").read_text()),done)
            pkg=work/"experiments/elastic-one/package";view=json.loads((pkg/"case-physiology-view.json").read_text())
            self.assertEqual(view["source_sha256"],r["source_sha256"])
            self.assertAlmostEqual(view["fields"]["summary"]["minimum_J"],1.01**3)
            self.assertEqual(experiment(work,"elastic-one",req,k),done)
            self.assertNotEqual(experiment(work,"elastic-two",req)["execution_key"],k)
            (pkg/"case-physiology-view.json").write_text("{}")
            with self.assertRaisesRegex(ValueError,"integrity"):status(work)
if __name__=="__main__":unittest.main()
