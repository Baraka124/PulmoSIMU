import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from computational_assets import file_hash
from transient_network_physics import simulate
from transient_flow_workflow import run

def edge(k,i,j,r):return {"id":k,"start":i,"end":j,"resistance_Pa_s_m3":r}

class TransientTests(unittest.TestCase):
    def test_rc_step_backward_euler(self):
        R=2e6;C=5e-7;dt=.1
        t=np.arange(21)*dt
        p=np.full(len(t),100.)
        x=simulate([edge(0,0,1,R)],t,{0:p},{1:C},{1:0.})
        exact=100*(1-(1+dt/(R*C))**(-np.arange(len(t))))
        np.testing.assert_allclose(x["pressure_Pa"][:,1],exact,atol=1e-8)
        np.testing.assert_allclose(x["compliant_volume_m3"][:,1],C*exact,atol=1e-12)
        np.testing.assert_allclose(x["flow_m3_s"][:,0],(p-exact)/R,atol=1e-12)
        q=x["quality"]
        self.assertLess(q["max_nodal_residual_m3_s"],1e-12)
        self.assertLess(q["max_step_energy_residual_J"],1e-10)
        self.assertGreater(q["backward_euler_numerical_dissipation_J"],0)
        self.assertAlmostEqual(q["external_work_J"],q["viscous_and_quadratic_loss_J"]+q["elastic_energy_change_J"]+q["backward_euler_numerical_dissipation_J"],places=10)

    def test_nonlinear_signed_flow(self):
        R=1e6;K=2e10;expected=1e-4;dp=R*expected+K*expected**2
        x=simulate([edge(0,0,1,R)],[0,.1,.2],{0:[dp,0,-dp],1:[0,0,0]},{},{},quadratic_losses={0:K})
        np.testing.assert_allclose(x["flow_m3_s"][:,0],[expected,0,-expected],atol=1e-12)
        self.assertGreater(x["quality"]["viscous_and_quadratic_loss_J"],0)

    def test_nonlinear_internal_node(self):
        x=simulate([edge(0,0,1,1e6),edge(1,1,2,1e6)],[0,.1,1],{0:[100,200,100],2:[0,0,0]},{},{},quadratic_losses={0:1e10,1:1e10})
        np.testing.assert_allclose(x["pressure_Pa"][:,1],[50,100,50],atol=1e-6)
        np.testing.assert_allclose(x["flow_m3_s"][:,0],x["flow_m3_s"][:,1],atol=1e-12)

    def test_heterogeneous_compartments(self):
        t=np.linspace(0,1,21)
        x=simulate([edge(0,0,1,1e6),edge(1,0,2,4e6)],t,{0:np.full(len(t),100.)},{1:1e-6,2:1e-6},{1:0.,2:0.})
        self.assertGreater(x["pressure_Pa"][-1,1],x["pressure_Pa"][-1,2])
        np.testing.assert_allclose(x["external_injection_m3_s"][:,0],x["flow_m3_s"].sum(axis=1),atol=1e-12)
        self.assertLess(x["quality"]["max_step_energy_residual_J"],1e-10)

    def test_boundary_guards(self):
        e=[edge(0,0,1,1e6)]
        with self.assertRaises(ValueError):simulate(e,[0,1],{0:[0,1]},{},{})
        with self.assertRaises(ValueError):simulate(e,[0,1],{0:[0,1]},{1:1e-6},{})
        with self.assertRaises(ValueError):simulate(e,[0,1],{0:[0,1]},{1:1e-6},{1:0.},quadratic_losses={0:-1})

    def test_workflow_integrity(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);parent=root/"parent";parent.mkdir()
            p=parent/"network.json";p.write_text(json.dumps({"edges":[edge(0,0,1,1e6)],"selected_branch_ids":[0]}))
            (parent/"flow-experiment.json").write_text(json.dumps({"schema":"pulmo.anatomical-flow-experiment/1","structure":"airway_lumen","ct_sha256":"a"*64,"mask_sha256":"b"*64,"selected_branch_count":1,"assets":{"network.json":{"bytes":p.stat().st_size,"sha256":file_hash(p)}}}))
            c={"times_s":[0,.1,1],"pressure_waveforms_Pa":{"0":[0,100,100]},"compliances_m3_Pa":{"1":1e-6},"initial_pressures_Pa":{"1":0},"quadratic_losses_Pa_s2_m6":{},"injection_waveforms_m3_s":{},"operator_parameters_attested":True}
            r=run(parent,root/"out",c)
            self.assertEqual(r["time_samples"],3)
            self.assertFalse(r["source_files_rehashed"])
            with np.load(root/"out"/"transient-fields.npz",allow_pickle=False) as z:
                self.assertEqual(z["pressure_Pa"].shape,(3,2))
            p.write_text(p.read_text()+" ")
            with self.assertRaisesRegex(ValueError,"integrity"):run(parent,root/"bad",c)
