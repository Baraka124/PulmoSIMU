"""Execution and publication tests on a manufactured network fixture, not patient data."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import hosted_experiments as e
import hosted_workflow as w

class Experiments(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.case=self.root/"owner"/"case"
        self.parent=self.case/"anatomy"/"branches"
        self.parent.mkdir(parents=True)
        self.common={"ct_sha256":"a"*64,"mask_sha256":"b"*64,"structure":"airway_lumen","shape":[3,3,3],"voxel_to_ras_mm":[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]}
        graph={"schema":"pulmo.anatomical-branch-graph/1",**self.common,"nodes_ras_mm":[[0,0,0],[10,0,0]],"branches":[{"id":0,"start":0,"end":1,"length_mm":10,"closed":False}]}
        morph={"schema":"pulmo.branch-morphometry/1",**self.common,"sections":[{"branch_id":0,"arc_mm":2,"status":"ESTIMATED","area_mm2":4},{"branch_id":0,"arc_mm":8,"status":"ESTIMATED","area_mm2":4}]}
        for name,value in [("branch-graph.json",graph),("branch-morphometry.json",morph)]:
            w.atomic(self.parent/name,value)
        assets={p.name:{"sha256":w.sha(p),"bytes":p.stat().st_size} for p in self.parent.iterdir()}
        w.atomic(self.parent/"branch-analysis.json",{"schema":"pulmo.branch-analysis/1",**self.common,"assets":assets})
        w.atomic(self.case/"anatomy"/"anatomy-receipt.json",{})
        index=self.parent/"branch-analysis.json"
        self.summary={"assets":{f"branches/{p.name}":{"sha256":w.sha(p),"bytes":p.stat().st_size} for p in self.parent.iterdir()},"domain":{}}
        self.config={"mode":"steady_airway","parent_experiment_id":None,"parent_sha256":w.sha(index),"review_attested":True,
                     "parameters":{"selected_branch_ids":[0],"viscosity_Pa_s":1.8e-5,"density_kg_m3":1.2,"max_gap_mm":6,
                     "pressures_Pa":{"0":1.,"1":0.},"injections_m3_s":{},"operator_selection_attested":True}}
    def test_network_context_scoped_transfer(self):
        from fastapi import HTTPException
        root=self.case/"anatomy"
        (root/"atlas"/"surfaces").mkdir(parents=True)
        surface="atlas/surfaces/atlas.glb"
        quality="atlas/surfaces/quality.json"
        atlas_file="atlas/quality.json"
        (root/surface).write_bytes(b"synthetic mesh")
        (root/quality).write_text("{}")
        def meta(rel):
            p=root/rel
            return {"sha256":w.sha(p),"bytes":p.stat().st_size}
        inventory={r:meta(r) for r in (surface,quality)}
        atlas={"schema":"pulmo.computational-atlas/1","ct_sha256":"a"*64,"state":"PARTIAL_REVIEW_PENDING","clinical_navigation_allowed":False,"assets":dict(inventory)}
        w.atomic(root/atlas_file,atlas)
        inventory[atlas_file]=meta(atlas_file)
        sha=inventory[atlas_file]["sha256"]
        request={"normalized_sha256":"a"*64}
        receipt={"schema":"pulmo.hosted-anatomy/1","request":request,"assets":inventory}
        w.atomic(root/"anatomy-receipt.json",receipt)
        state={"normalized":{"sha256":"a"*64},"anatomy_request":request,"anatomy":{"assets":inventory,"atlas":{"quality_sha256":sha}}}
        w.transition(self.case,"ANATOMY_REVIEW_PENDING",**state)
        def asset_id(rel):
            return e.digest({"group":"anatomy","path":rel,"sha256":inventory[rel]["sha256"]})
        for rel in inventory:
            with patch.object(e,"catalogue",side_effect=AssertionError("Unrelated catalogue scan")):
                path,info=e.network_context_asset(self.case,asset_id(rel),sha)
                self.assertEqual(path,root/rel)
                self.assertEqual(info["sha256"],inventory[rel]["sha256"])
        with self.assertRaises(ValueError):
            e.network_context_asset(self.case,asset_id(surface),"b"*64)
        with self.assertRaises(HTTPException):
            e.network_context_asset(self.case,"c"*64,sha)
        (root/surface).write_bytes(b"tampered mesh!")
        with self.assertRaises(ValueError):
            e.network_context_asset(self.case,asset_id(surface),sha)
        w.transition(self.case,"ANATOMY_FAILED",**state)
        with self.assertRaises(HTTPException):
            e.network_context_asset(self.case,asset_id(quality),sha)

    def test_refinement_lifecycle_and_candidate_not_physiological_parent(self):
        import sys
        from fastapi import HTTPException
        sys.path.insert(0,str(Path(__file__).resolve().parent/"experimental"/"anatomy"))
        from test_dt08_hosted_refinement import fixture
        # All case contents are manufactured for this test.
        receipt=fixture(self.case/"anatomy",self.case/"normalized"/"source.nii")
        summary={"assets":receipt["assets"],"domain":{}}
        config={"mode":e.REFINEMENT_MODE,"parent_experiment_id":None,"parent_sha256":w.sha(self.case/"anatomy"/"anatomy-receipt.json"),"parameters":{"profile":e.REFINEMENT_PROFILE},"review_attested":True}
        with patch.object(e,"enabled",return_value=True),patch.object(e,"verified_anatomy",return_value=summary):
            with self.assertRaises(HTTPException):e.queue(self.case,{**config,"review_attested":False})
            with self.assertRaises(HTTPException):e.queue(self.case,{**config,"parameters":{"profile":"untrusted"}})
            first=e.queue(self.case,config,include_disposition=True);self.assertFalse(first["reused"])
            self.assertTrue(e.queue(self.case,config,include_disposition=True)["reused"])
            job=e.job_dir(self.case,first["experiment_id"]);e.run_job(self.case,job);self.assertEqual(e.job_status(job)["state"],"RESULT_REVIEW_PENDING")
            pub=e.verify_result(job);self.assertIn("candidate-atlas-review.glb",pub["assets"])
            self.assertFalse(w.read(job/"result"/"report.json")["physiology_promotion_allowed"])
            self.assertEqual(w.sha(self.case/"anatomy"/"anatomy-receipt.json"),config["parent_sha256"])
            cat=e.catalogue(self.case);candidate=next(row[0] for row in cat.values() if row[0]["name"]=="candidate-atlas-review.glb")
            self.assertEqual(candidate["group"],job.name);self.assertEqual(e.asset(self.case,candidate["asset_id"])[1],candidate)
            with self.assertRaises(HTTPException):e.parent_for(self.case,"cardiopulmonary",job.name,summary)
            (job/"result"/"candidate-lobes.nii.gz").write_bytes(b"corrupt")
            with self.assertRaises(ValueError):e.verify_result(job)

    def test_queue_creation_and_reuse(self):
        with patch.object(e,"enabled",return_value=True),patch.object(e,"verified_anatomy",return_value=self.summary):
            first=e.queue(self.case,self.config,include_disposition=True)
            again=e.queue(self.case,self.config,include_disposition=True)
            self.assertFalse(first["reused"]);self.assertTrue(again["reused"])
            self.assertEqual(first["experiment_id"],again["experiment_id"])
            self.assertEqual(first["created_at"],again["created_at"])
            job=e.job_dir(self.case,first["experiment_id"])
            e.set_state(job,"FAILED",reason="EXECUTION_TIMEOUT")
            row=e.list_jobs(self.case)[0]
            self.assertEqual(row["created_at"],first["created_at"])
            self.assertEqual(row["created_at_source"],"RECORDED")
            self.assertEqual(row["mode"],"steady_airway")
            self.assertTrue(e.delete_experiment(self.case,job.name)["deleted"])
            new=e.queue(self.case,self.config,include_disposition=True)
            self.assertFalse(new["reused"])
            self.assertEqual(new["experiment_id"],first["experiment_id"])
            self.assertNotEqual(new["created_at"],first["created_at"])

    def test_execution_catalogue_and_tamper(self):
        with patch.object(e,"enabled",return_value=True),patch.object(e,"verified_anatomy",return_value=self.summary),patch.object(e,"RESERVE",1024**2):
            queued=e.queue(self.case,self.config)
            self.assertEqual(e.queue(self.case,self.config),queued)
            job=e.job_dir(self.case,queued["experiment_id"])
            e.run_job(self.case,job)
            self.assertEqual(e.job_status(job)["state"],"RESULT_REVIEW_PENDING")
            pub=e.verify_result(job)
            self.assertIn("steady-flow.json",pub["assets"])
            result=w.read(job/"result"/"steady-flow.json")
            self.assertGreater(result["edges"][0]["flow_m3_s"],0)
            cat=e.catalogue(self.case)
            item=next(k for k,v in cat.items() if v[0]["name"]=="steady-flow.json")
            path,_=e.asset(self.case,item)
            path.write_text("{}")
            with self.assertRaises(ValueError):
                e.asset(self.case,item)
    def test_transient_execution_and_lineage(self):
        with patch.object(e,"enabled",return_value=True),patch.object(e,"verified_anatomy",return_value=self.summary):
            first=e.queue(self.case,self.config)
            parent=e.job_dir(self.case,first["experiment_id"]);e.run_job(self.case,parent)
            self.assertEqual(e.job_status(parent)["state"],"RESULT_REVIEW_PENDING")
            data={"mode":"transient_airway","parent_experiment_id":first["experiment_id"],
                "parent_sha256":w.sha(parent/"result"/"flow-experiment.json"),"review_attested":True,
                "parameters":{"times_s":[0.,.1,.2],"pressure_waveforms_Pa":{"0":[1.,2.,1.],"1":[0.,0.,0.]},
                "compliances_m3_Pa":{},"initial_pressures_Pa":{},"quadratic_losses_Pa_s2_m6":{},
                "injection_waveforms_m3_s":{},"operator_parameters_attested":True}}
            queued=e.queue(self.case,data);job=e.job_dir(self.case,queued["experiment_id"])
            e.run_job(self.case,job)
            self.assertEqual(e.job_status(job)["state"],"RESULT_REVIEW_PENDING")
            pub=e.verify_result(job);self.assertIn("transient-trace.json",pub["assets"])
            trace=w.read(job/"result"/"transient-trace.json")
            self.assertEqual(trace["times_s"],[0.,.1,.2])
            self.assertGreater(trace["edges"][0]["flow_m3_s"][1],trace["edges"][0]["flow_m3_s"][0])

    def test_cardiopulmonary_verified_parent_and_execution(self):
        import sys
        sys.path.insert(0,str(Path(__file__).parent/"experimental"/"anatomy"))
        try:
            from test_r6_cardiopulmonary import params,source
        finally:
            sys.path.pop(0)
        from fastapi import HTTPException
        receipt=w.sha(self.case/"anatomy"/"anatomy-receipt.json")
        req={"schema":"pulmo.hosted-experiment-request/1","mode":"coupled_respiration",
             "parent_experiment_id":None,"parent_sha256":"a"*64,"parameters":{},
             "review_attested":True,"anatomy_receipt_sha256":receipt}
        parent=self.case/"experiments"/e.digest(req)
        folder=parent/"result";folder.mkdir(parents=True)
        w.atomic(parent/"request.json",req)
        e.set_state(parent,"RESULT_REVIEW_PENDING",mode="coupled_respiration")
        w.atomic(folder/"experiment.json",{})
        manifest=source()
        manifest["territories_sha256"]=req["parent_sha256"]
        manifest["assets"]=e.result_inventory(folder)
        w.atomic(folder/"coupled-respiration-experiment.json",manifest)
        w.atomic(folder/"publication.json",{"schema":"pulmo.hosted-publication/1",
            "experiment_id":parent.name,"request":req,"assets":e.result_inventory(folder)})
        data={"mode":"cardiopulmonary","parent_experiment_id":parent.name,
              "parent_sha256":w.sha(folder/"coupled-respiration-experiment.json"),
              "review_attested":True,"parameters":params()}
        with patch.object(e,"enabled",return_value=True),patch.object(e,"verified_anatomy",return_value=self.summary):
            with self.assertRaises(HTTPException):e.queue(self.case,{**data,"parent_sha256":"f"*64})
            queued=e.queue(self.case,data);job=e.job_dir(self.case,queued["experiment_id"])
            e.run_job(self.case,job)
            self.assertEqual(e.job_status(job)["state"],"RESULT_REVIEW_PENDING")
            result=w.read(job/"result"/"cardiopulmonary-experiment.json")
            self.assertEqual(result["parent_manifest_sha256"],data["parent_sha256"])
            self.assertGreater(result["results"]["totals"]["O2_uptake_ml_min"],0)
            self.assertIn("cardiopulmonary-experiment.json",e.verify_result(job)["assets"])
            w.atomic(self.case/"anatomy"/"anatomy-receipt.json",{"changed":True})
            with self.assertRaises(HTTPException):e.queue(self.case,data)

    def test_mask_derived_coupled_job_without_native_glb(self):
        import sys
        import numpy as np
        import nibabel as nib
        sys.path.insert(0,str(Path(__file__).parent/"experimental"/"anatomy"))
        try:from test_r6_coupled_respiration import config,LOBES
        finally:sys.path.pop(0)
        a=self.case/"anatomy"/"atlas";a.mkdir();lm=self.case/"anatomy"/"lung-model";lm.mkdir()
        # Distinct bounded lobar ellipsoids; manufactured, not patient data.
        x,y,z=np.ogrid[:56,:48,:64];lab=np.zeros((56,48,64),dtype=np.uint8)
        for i,(cx,cz) in enumerate([(14,45),(14,17),(42,49),(42,32),(42,13)],1):
            lab[((x-cx)/10)**2+((y-24)/14)**2+((z-cz)/7)**2<=1]=i
        aff=np.diag([1.,1.,2.,1.]);image=nib.Nifti1Image(lab,aff);image.header.set_xyzt_units("mm");image.set_sform(aff,code=1);image.set_qform(None,code=0)
        mask=lm/"lobes.nii.gz";nib.save(image,str(mask))
        t=a/"territories.json";w.atomic(t,{"schema":"pulmo.atlas-territories/1","ct_sha256":"a"*64,"source_lobes_sha256":w.sha(mask),"lobar_geometry":{"lobes":{l:{"voxels":int(np.count_nonzero(lab==i))} for i,l in enumerate(LOBES,1)}}})
        q=a/"quality.json";w.atomic(q,{"schema":"pulmo.computational-atlas/1","ct_sha256":"a"*64,"clinical_navigation_allowed":False,"sources":{"lobes":{"sha256":w.sha(mask)}},"source_shape":list(lab.shape),"voxel_to_ras_mm":aff.tolist(),"assets":{"atlas/territories.json":{"sha256":w.sha(t)}}})
        summary={"assets":{str(p.relative_to(self.case/"anatomy")):{"sha256":w.sha(p),"bytes":p.stat().st_size} for p in (t,q,mask)}}
        params=config();params["surface_representation"]="MASK_DERIVED_DISPLAY";params["boundary"].update(constraint_profile="APEX_TO_BASE/1",max_lateral_displacement_mm=2,max_AP_displacement_mm=3,apical_strain_fraction=.2)
        data={"mode":"coupled_respiration","parent_experiment_id":None,"parent_sha256":w.sha(t),"review_attested":True,"parameters":params}
        from fastapi import HTTPException
        with patch.object(e,"enabled",return_value=True),patch.object(e,"verified_anatomy",return_value=summary):
            with self.assertRaises(HTTPException):e.queue(self.case,{**data,"parameters":config()})
            old_req={"schema":"pulmo.hosted-experiment-request/1",**data,"anatomy_receipt_sha256":w.sha(self.case/"anatomy"/"anatomy-receipt.json")}
            old_job=self.case/"experiments"/e.digest(old_req);old_job.mkdir(parents=True)
            w.atomic(old_job/"request.json",old_req)
            e.set_state(old_job,"FAILED",mode="coupled_respiration")
            queued=e.queue(self.case,data);job=e.job_dir(self.case,queued["experiment_id"]);e.run_job(self.case,job)
            self.assertEqual(e.job_status(job)["state"],"RESULT_REVIEW_PENDING")
            self.assertNotEqual(job,old_job)
            self.assertEqual(e.request_of(job)["display_refinement_profile"],"AR07/1")
            self.assertEqual(e.queue(self.case,data)["experiment_id"],job.name)
            self.assertEqual(e.request_of(old_job),old_req)
            pub=e.verify_result(job);self.assertIn("motion-display.glb",pub["assets"])
            self.assertIn("motion-display-quality.json",pub["assets"])
            self.assertFalse((a/"surfaces").exists())
            items=e.catalogue(self.case)
            g=next(k for k,v in items.items() if v[0]["name"]=="motion-display.glb")
            path,_=e.asset(self.case,g);self.assertEqual(w.sha(path),pub["assets"]["motion-display.glb"]["sha256"])
            path.write_bytes(b"tampered")
            with self.assertRaises(ValueError):e.verify_result(job)

    def test_missing_review_and_hash(self):
        from fastapi import HTTPException
        with patch.object(e,"enabled",return_value=True),patch.object(e,"verified_anatomy",return_value=self.summary):
            for data in [{**self.config,"review_attested":False},{**self.config,"parent_sha256":"f"*64}]:
                with self.assertRaises(HTTPException):
                    e.queue(self.case,data)

if __name__=="__main__":
    unittest.main()

