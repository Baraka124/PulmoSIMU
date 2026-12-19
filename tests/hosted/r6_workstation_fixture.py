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
 w.atomic(q,{"schema":"pulmo.computational-atlas/1","ct_sha256":"a"*64,"clinical_navigation_allowed":False,"sources":{"lobes":{"sha256":w.sha(mask)}},"source_shape":list(lab.shape),"voxel_to_ras_mm":aff.tolist(),"assets":{"atlas/territories.json":{"sha256":w.sha(t)}}})
 w.atomic(a.parent/"anatomy-receipt.json",{})
 summary={"assets":{str(p.relative_to(a.parent)):{"sha256":w.sha(p),"bytes":p.stat().st_size} for p in (t,q,mask)}}
 p=config();p["mechanics"].update(cycles=8,steps_per_cycle=100);p["inspiration_fraction"]=.4;p["surface_representation"]="MASK_DERIVED_DISPLAY";p["boundary"].update(max_radial_wall_displacement_mm=15,max_diaphragm_displacement_mm=20)
 with patch.object(e,"enabled",return_value=True),patch.object(e,"verified_anatomy",return_value=summary):
  j=e.queue(case,{"mode":"coupled_respiration","parent_experiment_id":None,"parent_sha256":w.sha(t),"review_attested":True,"parameters":p});job=e.job_dir(case,j["experiment_id"]);e.run_job(case,job);assert e.job_status(job)["state"]=="RESULT_REVIEW_PENDING"
  c=e.queue(case,{"mode":"cardiopulmonary","parent_experiment_id":j["experiment_id"],"parent_sha256":w.sha(job/"result"/"coupled-respiration-experiment.json"),"review_attested":True,"parameters":params()});child=e.job_dir(case,c["experiment_id"]);e.run_job(case,child);assert e.job_status(child)["state"]=="RESULT_REVIEW_PENDING"
  inv=e.catalogue(case);payload={k:base64.b64encode((v[1]/v[2]).read_bytes()).decode() for k,v in inv.items()}
  fixture={"record":{"case_id":id,"workflow":{"state":"ANATOMY_REVIEW_PENDING","normalized":{"sha256":"a"*64,"shape":list(lab.shape),"spacing_mm":[.8,1.1,2.4]},"anatomy":summary}},"assets":[v[0] for v in inv.values()],"jobs":[e.job_status(job),e.job_status(child)],"bytes":payload}
  Path(os.environ.get("PULMO_FIXTURE","/tmp/pulmo-fixture.json")).write_text(json.dumps(fixture))
