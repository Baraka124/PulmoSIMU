"""Prepare unclassified vascular candidates from a verified browser archive.
The mask remains at the analysis-grid resolution, not a native lumen mask.
"""
import argparse
import json
from pathlib import Path
import tempfile
import numpy as np
import nibabel as nib
from browser_case_intake import unpack,require,read_json
from computational_assets import file_hash
from case_domain_preparation import occupancy,bounds_of,slices
from anatomical_branch_graph import MAX_VOXELS

def prepare(archive,output,*,side,roi=None,radius_mm=8.,interval_mm=3.):
    require(side in ("left","right"),"Explicit candidate side required")
    require(np.isfinite([radius_mm,interval_mm]).all() and .5<=radius_mm<=30 and .5<=interval_mm<=50,"Bounded section parameters required")
    out=Path(output).resolve();require(not out.exists(),"Choose new output")
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".vascular-",dir=out.parent) as tmp:
        stage=Path(tmp)/"package";stage.mkdir();src=stage/"source";src.mkdir()
        report,reg,ct,a,binary,airway=unpack(Path(archive),src)
        vm=read_json(src/"vascular-evidence.json");assets=report["assets"]
        require(vm.get("schema")=="pulmo.vascular-candidate/1" and vm.get("arterial_venous_identity")=="UNRESOLVED" and vm.get("ct_sha256")==report["source_sha256"] and vm.get("labels_sha256")==assets["vascular-labels.raw"]["sha256"] and vm.get("labelmap_sha256")==assets["airspace-labels.raw"]["sha256"] and vm.get("airway_mask_sha256")==assets["airway-candidate.raw"]["sha256"],"Vascular lineage mismatch")
        shape=vm["grid_shape"];f=vm["stride_vox"]
        require(len(shape)==len(f)==3 and all(type(x) is int and x>0 for x in shape+f) and shape==[(n+s-1)//s for n,s in zip(ct.shape,f)] and np.prod(shape)<=3_000_000,"Invalid analysis grid")
        h=np.linalg.norm(a[:3,:3],axis=0)*f
        require(np.allclose((a[:3,:3]/np.linalg.norm(a[:3,:3],axis=0)).T@(a[:3,:3]/np.linalg.norm(a[:3,:3],axis=0)),np.eye(3),atol=1e-5,rtol=0) and np.all((h>=.1)&(h<=4)),"Unsupported vascular spacing")
        lab=np.fromfile(src/"vascular-labels.raw",dtype=np.uint8)
        score=np.fromfile(src/"vascular-score.raw",dtype=np.uint8)
        require(lab.size==score.size==np.prod(shape) and np.max(lab)<=2 and int(np.count_nonzero(lab))==vm["retained_cells"] and np.all(score[lab>0]>=vm["threshold"]),"Invalid vascular field")
        lab=lab.reshape(shape,order="F")
        selected=(lab==(1 if side=="left" else 2))
        # Partial end cells have nonuniform centres: do not pretend they are
        # full uniform analysis cells or include them in a numerical mask.
        full=[n//s for n,s in zip(ct.shape,f)]
        base=[(0,n) for n in full]
        if roi is not None:
            require(isinstance(roi,list) and len(roi)==3 and all(isinstance(v,list) and len(v)==2 and all(type(i) is int for i in v) and 0<=v[0]<v[1]<=full[k] for k,v in enumerate(roi)),"Invalid analysis-grid ROI")
            base=[tuple(v) for v in roi]
        local=selected[slices(base)]
        bounds=[(lo+b[0],hi+b[0]) for (lo,hi),b in zip(bounds_of(local,margin=int(np.ceil(radius_mm/min(h)))+2),base)]
        mask=np.array(selected[slices(bounds)],dtype=np.uint8)
        require(min(mask.shape)>=3 and mask.size<=MAX_VOXELS,"Candidate crop exceeds branch engine budget")
        native=[(lo*s,hi*s) for (lo,hi),s in zip(bounds,f)]
        hu=np.asarray(ct.dataobj[slices(native)],dtype=np.float64);require(np.isfinite(hu).all(),"Nonfinite CT")
        axes=tuple(v for pair in zip(mask.shape,f) for v in pair)
        mean=hu.reshape(axes).mean(axis=(1,3,5))
        b=a.copy();b[:3,:3]=a[:3,:3]*f;b[:3,3]=a[:3,3]+a[:3,:3]@(np.array([lo for lo,_ in native])+(np.array(f)-1)/2)
        for name,data in (("domain-ct.nii",mean),("domain-mask.nii",mask)):
            im=nib.Nifti1Image(data,b);im.set_sform(b,code=1);im.set_qform(None,code=0);im.header.set_xyzt_units("mm");nib.save(im,str(src/name))
        sources={k:{"path":n,"sha256":file_hash(src/n)} for k,n in (("ct","domain-ct.nii"),("mask","domain-mask.nii"))}
        plan={"schema":"pulmo.execution-plan/1","case_id":"ct-"+report["source_sha256"][:32],"sources":sources,"stages":[{"id":"branches","operation":"branch_geometry","inputs":{k:{"source":k} for k in sources},"parameters":{"structure":"vascular_candidate","section_parameters":{"radius_mm":radius_mm,"interval_mm":interval_mm}}}]}
        from computational_pipeline import compile_plan
        from pulmo_automation import OPERATIONS
        compile_plan(plan,OPERATIONS)
        (stage/"execution-plan.json").write_text(json.dumps(plan,indent=2,allow_nan=False))
        receipt={"schema":"pulmo.case-vascular-preparation/1","state":"PLAN_PREPARED_APPROVAL_REQUIRED","selection":"vascular_candidate","side":side,"source_sha256":report["source_sha256"],"registry_sha256":assets["integrated-case.json"]["sha256"],"vascular_labels_sha256":assets["vascular-labels.raw"]["sha256"],"arterial_venous_identity":"UNRESOLVED","analysis_crop_bounds":bounds,"native_crop_bounds":native,"prepared_shape":list(mask.shape),"prepared_voxel_to_ras_mm":b.tolist(),"selected_grid_cells":int(selected.sum()),"retained_grid_cells":int(mask.sum()),"grid_step_mm":h.tolist(),"review":"PENDING","solver_ready":False,"clinical_navigation_allowed":False}
        (stage/"domain-preparation.json").write_text(json.dumps(receipt,indent=2,allow_nan=False))
        del binary,airway,ct
        require(not out.exists(),"Output appeared");stage.rename(out)
    return receipt

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("archive");p.add_argument("output");p.add_argument("--side",required=True,choices=("left","right"));p.add_argument("--roi-json");p.add_argument("--radius-mm",type=float,default=8.);p.add_argument("--interval-mm",type=float,default=3.)
    args=vars(p.parse_args());roi=args.pop("roi_json");args["roi"]=json.loads(roi) if roi else None
    print(json.dumps(prepare(**args),indent=2))
