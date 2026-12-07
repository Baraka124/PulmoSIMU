"""Manufactured fixtures test geometry only; no model inference is mocked as clinical data."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4
import numpy as np
import nibabel as nib
import hosted_anatomy as g
import hosted_anatomy_runner as r
import hosted_workflow as w
from fastapi import HTTPException

class Geometry(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.ct=self.root/"ct.nii";self.mask=self.root/"mask.nii.gz"
        a=np.diag([1.,1.,1.5,1.]);a[:3,3]=[3.,7.,-9.]
        data=np.zeros((16,16,16),dtype=np.uint8)
        data[5:10,5:10,3:13]=1
        for path,arr in [(self.ct,np.full(data.shape,-700,dtype=np.int16)),(self.mask,data)]:
            im=nib.Nifti1Image(arr,a);im.header.set_xyzt_units("mm");im.set_sform(a,code=1);im.set_qform(None,code=0)
            nib.save(im,str(path))
    def test_undirected_junction_inventory(self):
        from anatomical_branch_graph import decompose,topology_inventory
        xyz=np.array([[0.,0.,0.],[3.,0.,0.],[0.,3.,0.],[-3.,0.,0.],[9.,9.,9.]])
        branches,components,degrees=decompose(xyz,[(0,1),(0,2),(0,3)],xyz,np.ones(5))
        t=topology_inventory(branches,xyz,degrees)
        self.assertEqual(t["terminal_nodes"],[1,2,3])
        self.assertEqual(t["isolated_nodes"],[4])
        self.assertFalse(t["root_inferred"])
        self.assertEqual(sorted(round(a["angle_deg"]) for a in t["junctions"][0]["angles"]),[90,90,180])
        self.assertEqual(len(components),2)

    def test_exact_crop(self):
        out=self.root/"package"
        report=g.geometry(self.ct,self.mask,out)
        self.assertEqual(report["crop_bounds_ijk"],[(4,11),(4,11),(2,14)])
        self.assertEqual(report["crop_voxel_to_ras_mm"][2][3],-6.)
        self.assertFalse(report["resampling"])
        self.assertFalse(report["solver_ready"])
        self.assertEqual(report["pulmonary_evidence"]["state"],"REVIEW_PENDING")
        q=w.read(out/"pulmonary-evidence"/"quality.json")
        self.assertEqual(q["airway"]["foreground_voxels"],250)
        self.assertEqual(q["lung_field_candidate"]["state"],"NO_CANDIDATE")
        self.assertFalse(q["clinical_validation"])
        import hosted_experiments as ex
        self.assertIn("pulmonary-evidence/quality.json",ex.ANATOMY_ASSETS)
        self.assertIn("pulmonary-evidence/lung-field-candidate.nii.gz",ex.ANATOMY_ASSETS)
        self.assertTrue((out/"airway-surface/airway.glb").is_file())
        self.assertTrue((out/"airway.nii.gz").is_file())
        self.assertEqual(report["domain"]["state"],"REVIEW_PENDING")
        self.assertTrue((out/"domain/volume-mesh.npz").is_file())
    def test_boundary_face_index_and_fem_handoff(self):
        from hosted_experiments import queue,job_dir,run_job,job_status,verify_result
        import hosted_experiments as ex
        case=self.root/"owner"/"case";case.mkdir(parents=True)
        out=case/"anatomy";report=g.geometry(self.ct,self.mask,out)
        index=w.read(out/"domain"/"boundary-face-index.json")
        self.assertEqual(index["mesh_sha256"],w.sha(out/"domain"/"volume-mesh.npz"))
        z=np.asarray(index["centroid_ras_mm"])[:,2]
        lo=np.flatnonzero(np.isclose(z,z.min())).tolist();hi=np.flatnonzero(np.isclose(z,z.max())).tolist()
        self.assertTrue(lo and hi)
        req={"normalized_sha256":w.sha(self.ct)}
        w.atomic(out/"anatomy-receipt.json",{"schema":"pulmo.hosted-anatomy/1","request":req,"assets":r.inventory(out)})
        summary=r.verify_package(out,req)
        data={"mode":"fluid_fem","parent_experiment_id":None,"parent_sha256":w.sha(out/"domain"/"domain.json"),
            "review_attested":True,"parameters":{"mesh_asset":"volume-mesh.npz","mesh_sha256":index["mesh_sha256"],
            "patches":[{"name":"fixture inlet","role":"inlet","face_ids":lo,"pressure_Pa":.001},
                       {"name":"fixture outlet","role":"outlet","face_ids":hi,"pressure_Pa":0.}],
            "viscosity_Pa_s":1.8e-5,"density_kg_m3":1.2,"operator_boundary_attested":True}}
        with patch.object(ex,"enabled",return_value=True),patch.object(ex,"verified_anatomy",return_value=summary):
            q=queue(case,data);job=job_dir(case,q["experiment_id"]);run_job(case,job)
            self.assertEqual(job_status(job)["state"],"RESULT_REVIEW_PENDING")
            self.assertIn("stokes-fields.npz",verify_result(job)["assets"])

    def test_regional_geometry_source_lineage(self):
        import hosted_regions as regions
        output=self.root/"region"
        result=regions.one(self.ct,self.mask,output,"pulmonary_artery")
        self.assertEqual(result["ct_sha256"],w.sha(self.ct))
        self.assertEqual(result["mask_sha256"],w.sha(self.mask))
        self.assertEqual(result["structure"],"pulmonary_artery")
        self.assertTrue((output/"mask.nii.gz").is_file())
        self.assertFalse(result["clinical_navigation_allowed"])
        self.assertEqual(w.read(output/"domain"/"domain.json")["structure"],"pulmonary_artery")

    def test_native_candidate_publication(self):
        from pulmonary_mask_evidence import publish
        ct=np.full((48,48,36),-1000,dtype=np.int16)
        ct[2:-2,2:-2,:]=30
        ct[6:18,10:24,7:25]=-820
        ct[29:41,10:24,7:25]=-780
        air=np.zeros_like(ct,dtype=np.uint8);air[8:10,12:14,8:12]=1
        affine=np.diag([2.,2.,2.,1.])
        for path,data in [(self.ct,ct),(self.mask,air)]:
            im=nib.Nifti1Image(data,affine);im.header.set_xyzt_units("mm")
            im.set_sform(affine,code=1);im.set_qform(None,code=0);nib.save(im,str(path))
        destination=self.root/"native-evidence"
        result=publish(self.ct,self.mask,destination)
        asset=destination/result["lung_candidate_asset"]["name"]
        im=nib.load(str(asset));self.assertTrue(np.array_equal(im.affine,affine))
        self.assertEqual(int(np.asarray(im.dataobj).sum()),6048)
        self.assertEqual(result["lung_candidate_asset"]["sha256"],w.sha(asset))
        self.assertEqual(result["airway_mask_sha256"],w.sha(self.mask))

    def test_pulmonary_evidence_identity(self):
        out=self.root/"package"
        g.geometry(self.ct,self.mask,out)
        req={"normalized_sha256":w.sha(self.ct)}
        qpath=out/"pulmonary-evidence"/"quality.json"
        q=w.read(qpath)
        w.atomic(out/"anatomy-receipt.json",{"schema":"pulmo.hosted-anatomy/1","request":req,"assets":r.inventory(out)})
        self.assertEqual(r.verify_package(out,req)["pulmonary_evidence"]["state"],"REVIEW_PENDING")
        q["ct_sha256"]="0"*64
        w.atomic(qpath,q)
        report=w.read(out/"geometry.json")
        report["pulmonary_evidence"]["quality_sha256"]=w.sha(qpath)
        w.atomic(out/"geometry.json",report)
        w.atomic(out/"anatomy-receipt.json",{"schema":"pulmo.hosted-anatomy/1","request":req,"assets":r.inventory(out)})
        with self.assertRaises(ValueError):r.verify_package(out,req)

    def test_provider_output_label_extraction_and_frame(self):
        from lung_model_evidence import provider_output
        img=nib.load(str(self.ct));a=img.affine
        p=np.full(img.shape,17,dtype=np.uint8);p[2:5,3:6,4:7]=10;p[6:9,3:6,4:7]=14
        path=self.root/"lung-only.nii.gz"
        provider_output(nib.Nifti1Image(p,a),self.ct,path)
        q=np.asarray(nib.load(str(path)).dataobj)
        self.assertEqual(set(np.unique(q)),{0,1,5})
        self.assertEqual(int(np.count_nonzero(q)),54)
        a=a.copy();a[0,3]+=1
        with self.assertRaises(ValueError):provider_output(nib.Nifti1Image(p,a),self.ct,self.root/"wrong.nii.gz")

    def test_lung_model_package_and_overlay(self):
        from lung_model_evidence import publish,save_native,MODEL
        out=self.root/"package"
        g.geometry(self.ct,self.mask,out)
        labels=np.zeros((16,16,16),dtype=np.uint8)
        for i in range(1,6):labels[2*i:2*i+1,3:8,3:9]=i
        source=self.root/"lung-only.nii.gz"
        save_native(labels,nib.load(str(self.ct)).affine,source)
        req={"normalized_sha256":w.sha(self.ct),"model_manifest_sha256":"a"*64,"lung_model":MODEL}
        q=publish(self.ct,source,None,out/"lung-model","a"*64)
        self.assertEqual(q["sides"]["whole"]["foreground_voxels"],150)
        profile=q["native_profile"]
        self.assertEqual(profile["schema"],"pulmo.native-lobar-profile/1")
        self.assertEqual(np.asarray(profile["slice_voxels"]).sum(axis=0).tolist(),[30]*5)
        for name in profile["label_order"]:
            self.assertEqual(sum(profile["lobes"][name]["hu_bin_voxels"]),30)
        self.assertEqual(q["state"],"MODEL_LABELS_REVIEW_PENDING")
        self.assertEqual(q["model_label_sha256"],w.sha(source))
        w.atomic(out/"anatomy-receipt.json",{"schema":"pulmo.hosted-anatomy/1","request":req,"assets":r.inventory(out)})
        self.assertEqual(r.verify_package(out,req)["lung_model"]["state"],q["state"])
        q["model_manifest_sha256"]="b"*64
        w.atomic(out/"lung-model"/"quality.json",q)
        w.atomic(out/"anatomy-receipt.json",{"schema":"pulmo.hosted-anatomy/1","request":req,"assets":r.inventory(out)})
        with self.assertRaises(ValueError):r.verify_package(out,req)

    def test_lung_model_blocked_status_and_legacy(self):
        out=self.root/"package"
        g.geometry(self.ct,self.mask,out)
        req={"normalized_sha256":w.sha(self.ct),"model_manifest_sha256":"a"*64,"lung_model":r.LUNG_MODEL}
        (out/"lung-model").mkdir()
        w.atomic(out/"lung-model"/"quality.json",{"schema":"pulmo.lung-model-evidence/1","model":r.LUNG_MODEL,
            "state":"BLOCKED","reason":"TEST_FIXTURE","ct_sha256":req["normalized_sha256"],
            "model_manifest_sha256":"a"*64,"review":"PENDING","clinical_validation":False,
            "clinical_navigation_allowed":False,"assets":{}})
        w.atomic(out/"anatomy-receipt.json",{"schema":"pulmo.hosted-anatomy/1","request":req,"assets":r.inventory(out)})
        self.assertEqual(r.verify_package(out,req)["lung_model"]["state"],"BLOCKED")
        req.pop("lung_model")
        w.atomic(out/"anatomy-receipt.json",{"schema":"pulmo.hosted-anatomy/1","request":req,"assets":r.inventory(out)})
        with self.assertRaises(ValueError):r.verify_package(out,req)

    def test_integrated_computational_atlas_package(self):
        from lung_model_evidence import publish as lung_publish,save_native,MODEL
        from atlas_pipeline import publish,PROFILE
        out=self.root/"package";g.geometry(self.ct,self.mask,out)
        a=nib.load(str(self.ct)).affine
        labels=np.zeros((16,16,16),dtype=np.uint8)
        labels[2:8,3:9,2:8]=1;labels[2:8,3:9,8:14]=2
        labels[8:14,3:9,2:6]=3;labels[8:14,3:9,6:10]=4;labels[8:14,3:9,10:14]=5
        src=self.root/"lobes.nii.gz";save_native(labels,a,src)
        lung_publish(self.ct,src,None,out/"lung-model","a"*64)
        inf=self.root/"inference";inf.mkdir()
        artery=np.zeros_like(labels);artery[3:6,4:7,3:13]=1
        vein=np.zeros_like(labels);vein[10:13,4:7,3:13]=1
        for name,data in [("lung_arteries.nii.gz",artery),("lung_veins.nii.gz",vein)]:
            save_native(data,a,inf/name)
        req={"normalized_sha256":w.sha(self.ct),"model_manifest_sha256":"a"*64,"lung_model":MODEL,"atlas_profile":PROFILE}
        result=publish(self.ct,out,inf,"a"*64)
        self.assertEqual(set(result["stages"]),{"R4.3","R4.4","R4.5","R4.6"})
        self.assertEqual(result["sources"]["artery"]["sha256"],w.sha(inf/"lung_arteries.nii.gz"))
        self.assertTrue((out/"atlas"/"terminal-territories.nii.gz").is_file())
        self.assertTrue((out/"atlas"/"surfaces"/"atlas.glb").is_file())
        self.assertTrue((out/"atlas"/"surfaces"/"artery.stl").is_file())
        graph=w.read(out/"atlas"/"network-graph.json")
        self.assertEqual(set(graph["networks"]),{"airway","artery","vein"})
        self.assertFalse(graph["cross_network_connectivity_inferred"])
        self.assertEqual(graph["networks"]["artery"]["foreground_voxels"],90)
        for name,data in (("artery",artery),("vein",vein)):
            p=np.asarray(graph["networks"][name]["nodes_ijk"],dtype=int)
            self.assertGreater(len(p),0)
            self.assertTrue(np.all(data[tuple(p.T)]))
        w.atomic(out/"anatomy-receipt.json",{"schema":"pulmo.hosted-anatomy/1","request":req,"assets":r.inventory(out)})
        self.assertEqual(r.verify_package(out,req)["atlas"]["state"],result["state"])
        result["sources"]["artery"]["sha256"]="b"*64
        w.atomic(out/"atlas"/"quality.json",result)
        w.atomic(out/"anatomy-receipt.json",{"schema":"pulmo.hosted-anatomy/1","request":req,"assets":r.inventory(out)})
        with self.assertRaises(ValueError):r.verify_package(out,req)

    def test_atlas_blocked_preserves_airway(self):
        out=self.root/"package";g.geometry(self.ct,self.mask,out)
        req={"normalized_sha256":w.sha(self.ct),"model_manifest_sha256":"a"*64,"atlas_profile":r.ATLAS_PROFILE}
        (out/"atlas").mkdir()
        w.atomic(out/"atlas"/"quality.json",{"schema":"pulmo.computational-atlas/1","profile":r.ATLAS_PROFILE,
            "state":"BLOCKED","reason":"FIXTURE","ct_sha256":req["normalized_sha256"],"model_manifest_sha256":"a"*64,
            "review":"PENDING","clinical_validation":False,"clinical_navigation_allowed":False,"assets":{}})
        w.atomic(out/"anatomy-receipt.json",{"schema":"pulmo.hosted-anatomy/1","request":req,"assets":r.inventory(out)})
        self.assertEqual(r.verify_package(out,req)["atlas"]["state"],"BLOCKED")
        self.assertTrue((out/"airway.nii.gz").is_file())

    def test_grid_budget(self):
        with patch.object(g,"MAX_GRID",1):
            report=g.geometry(self.ct,self.mask,self.root/"package")
        self.assertEqual(report["domain"],{"state":"BLOCKED","reason":"GRID_BUDGET"})
    def test_provider_off(self):
        with patch.dict("os.environ",{},clear=True):
            self.assertIsNone(r.provider())
            with self.assertRaises(HTTPException) as e:
                r.approval(self.root,"a"*64)
            self.assertEqual(e.exception.status_code,503)
    def test_package_tamper(self):
        out=self.root/"package"
        g.geometry(self.ct,self.mask,out)
        req={"normalized_sha256":w.sha(self.ct)}
        w.atomic(out/"anatomy-receipt.json",{"schema":"pulmo.hosted-anatomy/1","request":req,"assets":r.inventory(out)})
        r.verify_package(out,req)
        (out/"airway.nii.gz").write_bytes(b"bad")
        with self.assertRaises(ValueError):
            r.verify_package(out,req)

if __name__=="__main__":
    unittest.main()





