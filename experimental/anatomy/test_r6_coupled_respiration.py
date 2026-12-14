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
                surface.write_bytes(b"tampered")
                with self.assertRaises(ValueError):run(a,root/"bad",self.p)

if __name__=="__main__":unittest.main()
