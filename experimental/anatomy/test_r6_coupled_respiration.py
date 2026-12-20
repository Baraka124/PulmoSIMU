import copy,json,tempfile,types,sys,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from test_r6_dynamic_respiration import params,mask
from r6_dynamic_respiration import mechanics as axial
from r6_coupled_respiration import LOBES,geometry3,fit3,map_points,resistance,mechanics,run,sha,validate

def config():
    p=params();p["cycles"]=1;p["steps_per_cycle"]=50
    return {"mechanics":p,"boundary":{"max_radial_wall_displacement_mm":5,"max_diaphragm_displacement_mm":5,"lateral_share":.25,"anterior_share":.25},"feedback":{"radius_exponent":1/3,"length_exponent":1/3}}

class CoupledTests(unittest.TestCase):
    def setUp(self):self.g=geometry3(mask(),np.eye(4));self.p=config()
    def test_map_continuity_jacobian_and_bounds(self):
        m=fit3(self.g,[.13]*5,self.p["boundary"]);k=self.g["knots"];u=m["axial_displacement_mm"]
        points=np.array([[2,2,k[-1]],[2,2,k[0]],[2,2,k[4]-.000001],[2,2,k[4]+.000001]])
        v=map_points(points,self.g,m)
        np.testing.assert_array_equal(points[0],v[0]);self.assertLess(np.linalg.norm(v[2]-v[3]),.00001)
        self.assertGreater(m["jacobian_min"],0)
        self.assertLessEqual(m["radial_wall_bound_mm"],5)
        self.assertLessEqual(max(map(abs,u)),5)
        self.assertGreater(np.linalg.norm(v[1,:2]-points[1,:2]),0)
        # Numerical derivative away from knots agrees with analytic determinant.
        z=(k[3]+k[4])/2;x=np.array([[2.,2.,z]]);h=1e-5
        J=np.column_stack([(map_points(x+np.eye(3)[i]*h,self.g,m)-map_points(x-np.eye(3)[i]*h,self.g,m))[0]/(2*h) for i in range(3)])
        taper=(k[-1]-z)/(k[-1]-k[0]);want=(1+m["transverse_R_amplitude"]*taper)*(1+m["transverse_A_amplitude"]*taper)*(1+m["axial_strain"][3])
        self.assertAlmostEqual(np.linalg.det(J),want,places=7)
    def test_voxel_center_volume_estimate(self):
        target=[.06,.08,.15,.1,.02];m=fit3(self.g,target,self.p["boundary"]);lab=mask();k=self.g["knots"]
        for i in range(5):
            z=np.argwhere(lab==i+1)[:,2];sl=np.clip(np.searchsorted(k,z,side="right")-1,0,11);t=(k[-1]-z)/(k[-1]-k[0])
            jac=(1+m["transverse_R_amplitude"]*t)*(1+m["transverse_A_amplitude"]*t)*(1+np.asarray(m["axial_strain"])[sl])
            self.assertAlmostEqual(jac.mean()-1,m["achieved_voxel_center_volume_fraction"][i],places=9)
    def test_zero_envelope_limited_and_bounds(self):
        p=self.p["boundary"]|{"max_radial_wall_displacement_mm":0,"max_diaphragm_displacement_mm":0}
        m=fit3(self.g,[.2]*5,p);self.assertEqual(m["fit_state"],"LIMITED")
        self.assertEqual(m["jacobian_min"],1);np.testing.assert_allclose(m["achieved_voxel_center_volume_fraction"],0,atol=1e-12)
    def test_ar08_directional_caps_zero_apical_and_conservation(self):
        from r6_coupled_respiration import strain_envelope
        p=copy.deepcopy(self.p);b=p["boundary"]
        b.update(constraint_profile="APEX_TO_BASE/1",max_lateral_displacement_mm=.2,max_AP_displacement_mm=.1,apical_strain_fraction=0.)
        validate(p);lim=strain_envelope(self.g["knots"],b)
        self.assertEqual(lim[-1],0);self.assertGreater(lim[0],lim[-1])
        for sign in (-1,1):
            m=fit3(self.g,[sign*.3]*5,b)
            self.assertLessEqual(abs(m["transverse_R_amplitude"]*self.g["half"][0]),.2000001)
            self.assertLessEqual(abs(m["transverse_A_amplitude"]*self.g["half"][1]),.1000001)
            self.assertEqual(m["axial_strain"][-1],0.)
            self.assertTrue(np.all(np.abs(m["axial_strain"])<=lim+1e-8))
            self.assertLessEqual(max(map(abs,m["axial_displacement_mm"])),5.0000001)
            self.assertGreater(m["jacobian_min"],0)
        f,s=mechanics(p,self.g)
        self.assertLess(max(x["pressure_balance_residual_Pa"] for x in f),.01)
        self.assertAlmostEqual(s["LUL"]["inspired_ml"]-s["LUL"]["expired_ml"],s["LUL"]["net_volume_drift_ml"],places=7)
        m=fit3(self.g,[.3]*5,b|{"max_lateral_displacement_mm":0})
        self.assertEqual(m["transverse_R_amplitude"],0)
        self.assertGreater(m["transverse_A_amplitude"],0)
        b["apical_strain_fraction"]=1.01
        with self.assertRaises(ValueError):validate(p)

    def test_ar07_detects_displaced_mesh_and_rejects_worse_fairing(self):
        from r6_motion_surface import native_face_samples,surface_fidelity,fidelity_allows_fairing
        from atlas_mesh import frame
        from skimage.measure import marching_cubes
        lab=mask();a=np.eye(4);s=np.ones(3);ref=native_face_samples(lab,a,s)["LUL"]
        vox=np.pad(lab==1,1);p,f,_,_=marching_cubes(vox.astype(float),.5)
        p-=1
        original=surface_fidelity(p,f,ref,s);shift=surface_fidelity(p+20,f,ref,s)
        self.assertEqual(original["state"],"WITHIN_DESCRIPTIVE_GUARD")
        self.assertEqual(shift["state"],"REVIEW_REQUIRED")
        self.assertGreater(shift["display_to_source"]["p95_mm"],original["display_to_source"]["p95_mm"]+10)
        self.assertFalse(fidelity_allows_fairing(original,shift))
        self.assertEqual(original,surface_fidelity(p,f,ref,s))

    def test_zero_feedback_matches_existing_solver(self):
        p=copy.deepcopy(self.p);p["feedback"]={"radius_exponent":0,"length_exponent":0}
        f,s=mechanics(p,self.g);old,_=axial(p["mechanics"])
        np.testing.assert_allclose([x["volume_ml"] for x in f],[x["volume_ml"] for x in old],atol=1e-8)
        np.testing.assert_allclose([x["flow_L_s"] for x in f],[x["flow_L_s"] for x in old],atol=1e-8)
    def test_feedback_and_conservation(self):
        f,s=mechanics(self.p,self.g)
        self.assertLess(min(min(x["resistance_ratio"]) for x in f),.99)
        self.assertTrue(all(x["coupling_iterations"]<=32 for x in f))
        self.assertLess(max(x["pressure_balance_residual_Pa"] for x in f),.01)
        self.assertAlmostEqual(s["LUL"]["inspired_ml"]-s["LUL"]["expired_ml"],s["LUL"]["net_volume_drift_ml"],places=7)
        p=copy.deepcopy(self.p);p["feedback"]={"radius_exponent":0,"length_exponent":0};fixed,_=mechanics(p,self.g)
        self.assertGreater(max(x["volume_ml"][0] for x in f),max(x["volume_ml"][0] for x in fixed))
    def test_periodic_assessment_and_effort_timing(self):
        from r6_coupled_respiration import cycle_evidence
        f,_=mechanics(self.p,self.g)
        self.assertEqual(cycle_evidence(f,self.p)["state"],"TRANSIENT")
        p=copy.deepcopy(self.p);p["mechanics"].update(cycles=8,steps_per_cycle=100);p["inspiration_fraction"]=.4
        f,s=mechanics(p,self.g);e=cycle_evidence(f,p)
        self.assertEqual(e["state"],"PERIODIC_WITHIN_TOLERANCE")
        self.assertEqual(e["simulated_duration_s"],32)
        self.assertAlmostEqual(f[40]["pleural_pressure_Pa"][0],-250)
        self.assertAlmostEqual(s["LUL"]["inspired_ml"]-s["LUL"]["expired_ml"],s["LUL"]["net_volume_drift_ml"],places=7)
        p["inspiration_fraction"]=.99
        with self.assertRaises(ValueError):validate(p)
    def test_parameter_rejection(self):
        p=copy.deepcopy(self.p);p["boundary"]["lateral_share"]=1
        with self.assertRaises(ValueError):validate(p)
    def test_publication_hash_and_native_frame(self):
        from atlas_mesh import frame
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);a=root/"atlas";a.mkdir();(a/"surfaces").mkdir();(root/"lung-model").mkdir()
            m=root/"lung-model/lobes.nii.gz";m.write_bytes(b"fixture")
            surface=a/"surfaces/atlas.glb";surface.write_bytes(b"fixture native surface")
            t=a/"territories.json";t.write_text(json.dumps({"schema":"pulmo.atlas-territories/1","ct_sha256":"a"*64,"source_lobes_sha256":sha(m),"lobar_geometry":{"lobes":{l:{"voxels":108} for l in LOBES}}}))
            transform=frame(mask().shape,np.eye(4));q=a/"surfaces/quality.json";q.write_text(json.dumps({"schema":"pulmo.atlas-surfaces/1","ct_sha256":"a"*64,"glb":"atlas.glb","glb_units":"m","layers":{l:{"state":"SURFACE_REVIEW_PENDING","source_mask_sha256":sha(m)} for l in LOBES},"model_from_ras_mm":transform.tolist(),"ras_from_model":np.linalg.inv(transform).tolist()}))
            quality=a/"quality.json";quality.write_text(json.dumps({"schema":"pulmo.computational-atlas/1","ct_sha256":"a"*64,"clinical_navigation_allowed":False,"sources":{"lobes":{"sha256":sha(m)}},"source_shape":list(mask().shape),"voxel_to_ras_mm":np.eye(4).tolist(),"assets":{str(x.relative_to(root)):{"sha256":sha(x)} for x in [t,surface,q]}}))
            with patch.dict(sys.modules,{"atlas_pipeline":types.SimpleNamespace(load_mask=lambda *a:mask())}):
                report=run(a,root/"out",self.p)
                self.assertEqual(report["native_surface_sha256"],sha(surface))
                self.assertEqual(report["last_cycle"]["frames"][0]["time_s"],0.)
                from r6_coupled_respiration import verify_boundary_evidence
                p=copy.deepcopy(self.p);p["boundary"].update(constraint_profile="APEX_TO_BASE/1",max_lateral_displacement_mm=2,max_AP_displacement_mm=3,apical_strain_fraction=.2)
                constrained=run(a,root/"constrained",p)
                self.assertTrue(verify_boundary_evidence(constrained))
                constrained["boundary_evidence"]["observed_max_AP_displacement_bound_mm"]+=1
                with self.assertRaises(ValueError):verify_boundary_evidence(constrained)
                surface.write_bytes(b"tampered")
                with self.assertRaises(ValueError):run(a,root/"bad",self.p)

    def test_mask_derived_display_without_atlas_surfaces(self):
        import struct
        # Manufactured five-lobe labels with anisotropic acquisition spacing.
        x,y,z=np.ogrid[:96,:80,:80];lab=np.zeros((96,80,80),dtype=np.uint8)
        for i,(cx,cy,cz,rx,ry,rz) in enumerate([(24,40,52,15,23,19),(24,40,20,17,25,17),(70,40,59,15,22,14),(70,30,38,13,16,8),(70,44,17,17,23,14)],1):
            m=((x-cx)/rx)**2+((y-cy)/ry)**2+((z-cz)/rz)**2<=1
            lab[m]=i
        aff=np.diag([.8,1.1,2.4,1.]);p=copy.deepcopy(self.p);p["surface_representation"]="MASK_DERIVED_DISPLAY"
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);a=root/"atlas";a.mkdir();(root/"lung-model").mkdir()
            m=root/"lung-model/lobes.nii.gz";m.write_bytes(b"fixture");counts=np.bincount(lab.ravel(),minlength=6)[1:]
            t=a/"territories.json";t.write_text(json.dumps({"schema":"pulmo.atlas-territories/1","ct_sha256":"a"*64,"source_lobes_sha256":sha(m),"lobar_geometry":{"lobes":{l:{"voxels":int(n)} for l,n in zip(LOBES,counts)}}}))
            q=a/"quality.json";q.write_text(json.dumps({"schema":"pulmo.computational-atlas/1","ct_sha256":"a"*64,"clinical_navigation_allowed":False,"sources":{"lobes":{"sha256":sha(m)}},"source_shape":list(lab.shape),"voxel_to_ras_mm":aff.tolist(),"assets":{"atlas/territories.json":{"sha256":sha(t)}}}))
            before={str(f):sha(f) for f in (m,t,q)}
            with patch.dict(sys.modules,{"atlas_pipeline":types.SimpleNamespace(load_mask=lambda *a:lab)}):
                r=run(a,root/"out",p)
                self.assertEqual(r["surface_representation"],"MASK_DERIVED_DISPLAY")
                self.assertNotIn("native_surface_sha256",r)
                self.assertEqual(r["display_surface_sha256"],sha(root/"out"/"motion-display.glb"))
                quality=json.loads((root/"out"/"motion-display-quality.json").read_text())
                self.assertEqual(set(quality["layers"]),set(LOBES));self.assertTrue(quality["display_only"])
                self.assertTrue(all(v["closed_edges"] and abs(v["volume_difference_fraction"])<=.20 for v in quality["layers"].values()))
                refinement=quality["refinement"];partition=refinement["partition"]
                self.assertEqual(refinement["profile"],"AR07/1")
                self.assertTrue(all(v["fidelity"]["state"]=="WITHIN_DESCRIPTIVE_GUARD" and v["fidelity"]["samples_per_direction"]==24000 for v in quality["layers"].values()))
                self.assertEqual(partition["state"],"SHARED_PARTITION")
                self.assertEqual([partition[k] for k in ("overlap_samples","unassigned_inside_samples","outside_samples")],[0,0,0])
                self.assertEqual(partition["new_contact_pairs"],[])
                self.assertTrue(all(v["fairing"]["free_vertex_laplacian_rms_after_mm"]<=v["fairing"]["free_vertex_laplacian_rms_before_mm"] and v["fairing"]["max_shift_mm"]<=.85 for v in quality["layers"].values()))

                raw=(root/"out"/"motion-display.glb").read_bytes()
                j=struct.unpack_from("<I",raw,12)[0];doc=json.loads(raw[20:20+j])
                self.assertEqual([n["name"] for n in doc["nodes"]],list(LOBES))
                self.assertLessEqual(quality["triangles"],1500000)
                self.assertEqual(before,{str(f):sha(f) for f in (m,t,q)})
                self.assertFalse((a/"surfaces").exists())
                # Mechanics is invariant to selecting a display representation.
                frames,_=mechanics(self.p,geometry3(lab,aff))
                self.assertEqual(frames,r["last_cycle"]["frames"])
                lab[lab==4]=0
                with self.assertRaises(ValueError):run(a,root/"rejected",p)

    def test_shared_lobar_interfaces_acquisition_contact_and_fallback(self):
        from r6_motion_surface import build,source_audit
        # Large touching synthetic lobes, anisotropic slices, deliberate inferior acquisition contact.
        x,y,z=np.ogrid[:104,:84,:64];lab=np.zeros((104,84,64),dtype=np.uint8)
        left=((x-25)/20)**2+((y-42)/28)**2+((z-26)/32)**2<=1
        right=((x-78)/20)**2+((y-42)/28)**2+((z-26)/32)**2<=1
        lab[left&(z>=25)]=1;lab[left&(z<25)]=2
        lab[right&(z>=40)]=3;lab[right&(z>=19)&(z<40)]=4;lab[right&(z<19)]=5
        a=np.diag([.8,1.,2.8,1.]);original=lab.copy()
        with tempfile.TemporaryDirectory() as td:
            out=Path(td);build(lab,a,out,"a"*64,"b"*64)
            q=json.loads((out/"motion-display-quality.json").read_text());r=q["refinement"];p=r["partition"]
            self.assertEqual(p["state"],"SHARED_PARTITION")
            self.assertGreater(p["source_interfaces"]["LUL:LLL"]["area_mm2"],0)
            self.assertGreater(p["display_grid_interfaces"]["LUL:LLL"]["area_mm2"],0)
            self.assertEqual(p["new_contact_pairs"],[])
            self.assertTrue(r["source_lobes"]["LLL"]["source_boundary_contact"])
            self.assertGreater(r["source_lobes"]["LLL"]["acquisition_face_voxels"]["2:min"],0)
            self.assertGreater(q["layers"]["LLL"]["acquisition_pinned_vertices"],0)
            self.assertGreater(q["layers"]["LUL"]["seam_pinned_vertices"],0)
            self.assertEqual(p["overlap_samples"],0);self.assertEqual(p["unassigned_inside_samples"],0)
            np.testing.assert_array_equal(lab,original)
            # Failure must be visible, not reported as AR shared-partition success.
            with patch("r6_motion_surface.shared_candidate",side_effect=ValueError("test guard")):
                build(lab,a,out,"a"*64,"b"*64)
            fallback=json.loads((out/"motion-display-quality.json").read_text())["refinement"]["partition"]
            self.assertEqual(fallback["state"],"LEGACY_FALLBACK");self.assertEqual(len(fallback["candidate_failures"]),5)
            self.assertNotIn("overlap_samples",fallback)
            q=json.loads((out/"motion-display-quality.json").read_text())
            self.assertTrue(all(v["fidelity"]["samples_per_direction"]==24000 for v in q["layers"].values()))
            with patch("r6_motion_surface.fidelity_allows_fairing",return_value=False):
                build(lab,a,out,"a"*64,"b"*64)
            q=json.loads((out/"motion-display-quality.json").read_text())
            self.assertTrue(all(v["fairing"]["state"]=="UNCHANGED_FIDELITY_GUARD" and v["fairing"]["max_shift_mm"]==0 for v in q["layers"].values()))
            build(lab,a,out,"a"*64,"b"*64,profile="AR01-03/1")
            q=json.loads((out/"motion-display-quality.json").read_text())
            self.assertEqual(q["refinement"]["profile"],"AR01-03/1")
            self.assertTrue(all("fidelity" not in v for v in q["layers"].values()))

if __name__=="__main__":unittest.main()
