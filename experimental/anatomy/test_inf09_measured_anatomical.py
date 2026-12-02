"""Manufactured fixture only; exercises the production solver and exact JS export verifier."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
import numpy as np
from computational_assets import file_hash
from anatomical_flow_workflow import run as steady
from measured_anatomical_workflow import inspect,solve

HERE=Path(__file__).resolve().parent
class MeasuredAnatomicalTests(unittest.TestCase):
    def test_exact_export_review_and_network_handoff(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);csv=root/"source.csv";export=root/"boundary.json"
            csv.write_text("Time,Pressure,Flow,V_tidal,InspInd,Chest,Abd\n"+"\n".join(f"{i*.01},0,{.1*np.sin(i*.05)},0,,900,800" for i in range(101)))
            js="""import fs from 'node:fs';import crypto from 'node:crypto';
await import('./hosted-physiology-import.js');await import('./hosted-physiology-analysis.js');
const [csv,out]=process.argv.slice(1),bytes=fs.readFileSync(csv),sha256=crypto.createHash('sha256').update(bytes).digest('hex');
const r=globalThis.PulmoMeasuredPhysiology.parse(bytes.toString('utf8'));
const boundary=globalThis.PulmoMeasuredAnalysis.prepare(r,{startIndex:0,endIndex:100,sourceSha256:sha256});
fs.writeFileSync(out,JSON.stringify({source:{sha256},boundary}));"""
            subprocess.run(["node","--input-type=module","-e",js,str(csv),str(export)],cwd=HERE,check=True)
            pkg=root/"branches";pkg.mkdir()
            common={"ct_sha256":"a"*64,"mask_sha256":"b"*64,"structure":"airway_lumen","shape":[3,3,20],"voxel_to_ras_mm":np.eye(4).tolist()}
            graph={"schema":"pulmo.anatomical-branch-graph/1","nodes_ras_mm":[[0,0,0],[0,0,10],[0,0,20]],"branches":[{"id":k,"start":k,"end":k+1,"length_mm":10,"closed":False} for k in (0,1)]}
            morph={"schema":"pulmo.branch-morphometry/1","sections":[{"branch_id":k,"arc_mm":t,"area_mm2":np.pi*4,"status":"ESTIMATED"} for k in (0,1) for t in (2,5,8)]}
            assets={}
            for name,obj in (("branch-graph.json",graph),("branch-morphometry.json",morph)):
                f=pkg/name;f.write_text(json.dumps({**obj,**common}));assets[name]={"bytes":f.stat().st_size,"sha256":file_hash(f)}
            (pkg/"branch-analysis.json").write_text(json.dumps({"schema":"pulmo.branch-analysis/1",**common,"assets":assets}))
            parent=root/"steady";steady(pkg,parent,{"selected_branch_ids":[0,1],"viscosity_Pa_s":1.8e-5,"density_kg_m3":1.2,"max_gap_mm":4,"pressures_Pa":{"0":1,"2":0},"injections_m3_s":{},"operator_selection_attested":True})
            report,b=inspect(csv,export,parent);self.assertEqual(report["terminal_nodes"],[0,2]);self.assertFalse(report["original_ct_mask_rehashed"])
            r=report["review_template"];review=root/"review.json";review.write_text(json.dumps(r))
            with self.assertRaisesRegex(ValueError,"attestation"):solve(csv,export,parent,review,root/"reject")
            r.update(injection_node=0,flow_sign=-1,source_relationship="UNPAIRED_RESEARCH",parameter_basis="Manufactured fixture only",operator_parameters_attested=True)
            r["parameters"]["pressure_waveforms_Pa"]={"2":[0]*len(b["times_s"])}
            review.write_text(json.dumps(r))
            out=root/"out";result=solve(csv,export,parent,review,out)
            self.assertFalse(result["independent_validation"]);self.assertFalse(result["clinical_navigation_allowed"])
            with np.load(out/"result/transient-fields.npz",allow_pickle=False) as z:
                np.testing.assert_allclose(z["flow_m3_s"][:,0],-np.array(b["flow_m3_s"]),atol=1e-12)
                np.testing.assert_allclose(z["flow_m3_s"][:,1],z["flow_m3_s"][:,0],atol=1e-12)
            r["injection_node"]=1;review.write_text(json.dumps(r))
            with self.assertRaisesRegex(ValueError,"terminal"):solve(csv,export,parent,review,root/"bad-node")
            data=json.loads(export.read_text());data["boundary"]["flow_m3_s"][1]+=1e-5;export.write_text(json.dumps(data))
            with self.assertRaises(subprocess.CalledProcessError):inspect(csv,export,parent)
            self.assertFalse((root/"bad-node").exists())
            print("PASS PHY09: source-bound exact waveform, verified network, explicit review, actual two-edge solver and tamper rejection",flush=True)
