import os,sys,json,base64,tempfile
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,os.getcwd());sys.path.insert(0,str(Path.cwd()/"experimental/anatomy"))
import hosted_experiments as e,hosted_workflow as w,numpy as np,nibabel as nib
from test_r6_coupled_respiration import config,LOBES
from test_r6_cardiopulmonary import params
id="12345678-0000-4000-8000-000000000001"
with tempfile.TemporaryDirectory() as td:
 case=Path(td)/"owner"/id; a=case/"anatomy"/"atlas";a.mkdir(parents=True);lm=a.parent/"lung-model";lm.mkdir()
 x,y,z=np.ogrid[:96,:80,:80];lab=np.zeros((96,80,80),dtype=np.uint8)
 for i,(cx,cy,cz,rx,ry,rz) in enumerate([(24,40,52,15,23,19),(24,40,20,17,25,17),(70,40,59,15,22,14),(70,30,38,13,16,8),(70,44,17,17,23,14)],1):
  lab[((x-cx)/rx)**2+((y-cy)/ry)**2+((z-cz)/rz)**2<=1]=i
 aff=np.diag([.8,1.1,2.4,1.]);im=nib.Nifti1Image(lab,aff);im.header.set_xyzt_units("mm");im.set_sform(aff,code=1);im.set_qform(None,code=0)
 mask=lm/"lobes.nii.gz";nib.save(im,str(mask));t=a/"territories.json";q=a/"quality.json"
 w.atomic(t,{"schema":"pulmo.atlas-territories/1","ct_sha256":"a"*64,"source_lobes_sha256":w.sha(mask),"lobar_geometry":{"lobes":{l:{"voxels":int(np.count_nonzero(lab==i))} for i,l in enumerate(LOBES,1)}}})
 # Manufactured source atlas context (not patient anatomy): three small closed tubes.
 from atlas_mesh import glb,frame
 from skimage.measure import marching_cubes
 surfaces=a/"surfaces";surfaces.mkdir();mesh=surfaces/"atlas.glb";sq=surfaces/"quality.json"
 native_layers=[];network_audit={};networks={};sources={"lobes":{"state":"AVAILABLE","path":"lung-model/lobes.nii.gz","sha256":w.sha(mask)}};network_masks=[]
 for name,cx,cy in [("airway",24,40),("artery",70,38),("vein",72,45)]:
  vox=(((x-cx)/3)**2+((y-cy)/3)**2<=1)&(z>=18)&(z<=60)
  pp,ff,_,_=marching_cubes(vox.astype(np.uint8),.5,allow_degenerate=False)
  pp=pp@aff[:3,:3].T;ff=ff.astype(np.int32)
  tri=pp[ff]-pp.mean(axis=0)
  if np.einsum("ij,ij->i",tri[:,0],np.cross(tri[:,1],tri[:,2])).sum()<0:ff=ff[:,[0,2,1]]
  rel="airway.nii.gz" if name=="airway" else "atlas/"+name+"-mask.nii.gz";vpath=a.parent/rel
  ni=nib.Nifti1Image(vox.astype(np.uint8),aff);ni.header.set_xyzt_units("mm");ni.set_sform(aff,code=1);ni.set_qform(None,code=0);nib.save(ni,str(vpath));network_masks.append(vpath)
  sources[name]={"state":"AVAILABLE","path":rel,"sha256":w.sha(vpath)}
  native_layers.append((name,pp,ff));network_audit[name]={"state":"SURFACE_REVIEW_PENDING","faces":len(ff),"source_voxels":int(vox.sum()),"source_mask_sha256":w.sha(vpath),"source_label":None}
  pts=np.array([[cx,cy,z] for z in range(18,61)]);networks[name]={"state":"REVIEW_PENDING","nodes_ijk":pts.tolist(),"nodes_ras_mm":(pts@aff[:3,:3].T).tolist(),"edges":[[i,i+1] for i in range(len(pts)-1)],"node_lobes":lab[tuple(pts.T)].tolist(),"seam_nodes":[False]*len(pts)}
 graph=a/"network-graph.json";w.atomic(graph,{"schema":"pulmo.atlas-networks/1","ct_sha256":"a"*64,"sources":sources,"source_shape":list(lab.shape),"voxel_to_ras_mm":aff.tolist(),"networks":networks,"cross_network_connectivity_inferred":False,"tile_seams_connected":False,"review":"PENDING","clinical_navigation_allowed":False})
 transform=frame(lab.shape,aff);mesh.write_bytes(glb(native_layers,transform))
 w.atomic(sq,{"schema":"pulmo.atlas-surfaces/1","ct_sha256":"a"*64,"clinical_navigation_allowed":False,"glb":"atlas.glb","glb_units":"m","model_from_ras_mm":transform.tolist(),"ras_from_model":np.linalg.inv(transform).tolist(),"triangles":sum(len(f) for _,_,f in native_layers),"layers":network_audit})
 def entry(path):return {"sha256":w.sha(path),"bytes":path.stat().st_size}
 w.atomic(q,{"schema":"pulmo.computational-atlas/1","ct_sha256":"a"*64,"state":"PARTIAL_REVIEW_PENDING","review":"PENDING","clinical_validation":False,"clinical_navigation_allowed":False,"stages":{"R4.6":{"layers":network_audit}},"sources":sources,"source_shape":list(lab.shape),"voxel_to_ras_mm":aff.tolist(),"assets":{str(v.relative_to(a.parent)):entry(v) for v in (t,mesh,sq,graph,*network_masks[1:])}})
 w.atomic(a.parent/"anatomy-receipt.json",{})
 summary={"assets":{str(p.relative_to(a.parent)):{"sha256":w.sha(p),"bytes":p.stat().st_size} for p in (t,q,mask,mesh,sq,graph,*network_masks)}}
 p=config();p["mechanics"].update(cycles=8,steps_per_cycle=100);p["inspiration_fraction"]=.4;p["surface_representation"]="MASK_DERIVED_DISPLAY";p["boundary"].update(constraint_profile="APEX_TO_BASE/1",max_radial_wall_displacement_mm=15,max_diaphragm_displacement_mm=20,max_lateral_displacement_mm=12,max_AP_displacement_mm=10,apical_strain_fraction=.2)
 with patch.object(e,"enabled",return_value=True),patch.object(e,"verified_anatomy",return_value=summary):
  j=e.queue(case,{"mode":"coupled_respiration","parent_experiment_id":None,"parent_sha256":w.sha(t),"review_attested":True,"parameters":p});job=e.job_dir(case,j["experiment_id"]);e.run_job(case,job);assert e.job_status(job)["state"]=="RESULT_REVIEW_PENDING";report=json.loads((job/"result"/"coupled-respiration-experiment.json").read_text());assert all(v.get("frames") for v in report["network_motion"]["networks"].values());assert report["interface_motion"]["profile"]=="AR11-12/1";assert len(report["interface_motion"]["frames"])==len(report["last_cycle"]["frames"])
  from r6_temporal_audit import validate_evidence
  assert report["temporal_audit"]["alternate_steps_per_cycle"]==50;assert validate_evidence(report["temporal_audit"],report)
  c=e.queue(case,{"mode":"cardiopulmonary","parent_experiment_id":j["experiment_id"],"parent_sha256":w.sha(job/"result"/"coupled-respiration-experiment.json"),"review_attested":True,"parameters":params()});child=e.job_dir(case,c["experiment_id"]);e.run_job(case,child);assert e.job_status(child)["state"]=="RESULT_REVIEW_PENDING"
  inv=e.catalogue(case);payload={k:base64.b64encode((v[1]/v[2]).read_bytes()).decode() for k,v in inv.items()}
  fixture={"record":{"case_id":id,"received_at":"2026-01-01T10:00:00+00:00","workflow":{"state":"ANATOMY_REVIEW_PENDING","normalized":{"sha256":"a"*64,"shape":list(lab.shape),"spacing_mm":[.8,1.1,2.4]},"anatomy":summary}},"assets":[v[0] for v in inv.values()],"jobs":e.list_jobs(case),"bytes":payload}
  Path(os.environ.get("PULMO_FIXTURE","/tmp/pulmo-fixture.json")).write_text(json.dumps(fixture))
