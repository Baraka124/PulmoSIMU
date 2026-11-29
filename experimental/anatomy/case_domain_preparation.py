"""Prepare numerical geometry from a verified GEO-C08 case, without running a solver.
Native crops are exact. Optional lung-only occupancy coarsening is explicit,
audited against the native mask and never used for airway branch geometry.
"""
import argparse
import json
from pathlib import Path
import tempfile
import numpy as np
import nibabel as nib
from scipy import ndimage as ndi
from browser_case_intake import unpack,require
from computational_assets import file_hash
from tetrahedral_domain import MAX_GRID,MAX_FOREGROUND
from anatomical_branch_graph import MAX_VOXELS as BRANCH_LIMIT
from volumetric_geometry import MAX_VOXELS as FIELD_LIMIT
from computational_pipeline import compile_plan

def bounds_of(mask,margin=1):
    require(np.any(mask),"Selected candidate is empty")
    result=[]
    for axis in range(3):
        ix=np.flatnonzero(np.any(mask,axis=tuple(i for i in range(3) if i!=axis)))
        result.append((max(0,int(ix[0])-margin),min(mask.shape[axis],int(ix[-1])+margin+1)))
    return result

def slices(bounds):
    return tuple(slice(lo,hi) for lo,hi in bounds)

def occupancy(mask,ct,factors):
    """Block occupancy and mean calibrated CT; partial blocks pad occupancy
    with zero, not CT. Exact block-centre affine handled by caller."""
    shape=np.asarray(mask.shape);f=np.asarray(factors,dtype=int);g=(shape+f-1)//f
    pad=g*f-shape;den=int(np.prod(f))
    count=np.empty(tuple(g),dtype=np.int64);mean=np.empty(tuple(g),dtype=np.float64)
    # Process bounded z slabs to avoid allocating padded native CT copies.
    for k in range(g[2]):
        lo=int(k*f[2]);hi=min(int(shape[2]),lo+int(f[2]))
        p=[(0,int(pad[0])),(0,int(pad[1])),(0,int(f[2]-(hi-lo)))]
        axes=tuple(int(v) for pair in zip([g[0],g[1],1],f) for v in pair)
        count[:,:,k]=np.pad(mask[:,:,lo:hi],p).reshape(axes).sum(axis=(1,3,5),dtype=np.int64)[:,:,0]
        h=np.pad(ct[:,:,lo:hi],p).reshape(axes).sum(axis=(1,3,5),dtype=np.float64)[:,:,0]
        nx=np.minimum(f[0],shape[0]-np.arange(g[0])*f[0])
        ny=np.minimum(f[1],shape[1]-np.arange(g[1])*f[1])
        mean[:,:,k]=h/(nx[:,None]*ny[None,:]*(hi-lo))
    return count,mean,den

def prepare(archive,output,*,selection,region_label=None,roi=None,mesh="surface",
            allow_coarsening=False,max_relative_volume_error=.05,max_symmetric_difference=.15,
            refinement_factors=(1,),differential=False,section_parameters=None):
    require(section_parameters is None or (selection=="airway_lumen" and isinstance(section_parameters,dict) and set(section_parameters)<={"interval_mm","tangent_window_mm","radius_mm","step_mm","max_sections"}),"Invalid section configuration")
    section_parameters=section_parameters or {}
    radius=section_parameters.get("radius_mm",8.)
    require(type(radius) in (float,int) and np.isfinite(radius) and .5<=radius<=30,"Invalid section radius")
    require(selection in ("lung","airway_lumen"),"Explicit candidate selection required")
    require(region_label is None or (selection=="lung" and type(region_label) is int and 1<=region_label<=4),"Invalid airspace region label")
    require(mesh in ("none","surface","volume"),"Unsupported mesh request")
    require(type(allow_coarsening) is bool and type(differential) is bool and (not allow_coarsening or selection=="lung"),"Coarsening is only allowed for airspace domains")
    require(not differential or selection=="airway_lumen","Differential geometry requires an airway branch stage")
    require(selection=="airway_lumen" or mesh!="none","Select at least one geometry operation")
    require(0<=max_relative_volume_error<=.2 and 0<=max_symmetric_difference<=.3,"Invalid occupancy error bounds")
    require(list(refinement_factors) in ([1],[1,2],[1,2,4],[1,4]) and (mesh=="volume" or list(refinement_factors)==[1]),"Invalid refinement request")
    out=Path(output).resolve();require(not out.exists(),"Choose new output")
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".case-domain-",dir=out.parent) as tmp:
        stage=Path(tmp)/"package";stage.mkdir();source=stage/"source";source.mkdir()
        report,reg,ci,a,binary,airway=unpack(Path(archive),source)
        spacing=np.linalg.norm(a[:3,:3],axis=0)
        require(np.isfinite(a).all() and np.allclose(a[3],[0,0,0,1]) and np.all((spacing>=.1)&(spacing<=10)) and np.allclose((a[:3,:3]/spacing).T@(a[:3,:3]/spacing),np.eye(3),rtol=0,atol=1e-5),"Orthogonal physical source grid required")
        raw=airway if selection=="airway_lumen" else binary
        if region_label is not None:
            labels=np.memmap(source/"airspace-labels.raw",dtype=np.uint8,mode="r",shape=ci.shape,order="F")
            raw=np.asarray(labels==region_label,dtype=np.uint8);del labels
        full_count=int(np.count_nonzero(raw));require(full_count>0,"Selected candidate is empty")
        if roi is not None:
            require(isinstance(roi,(list,tuple)) and len(roi)==3 and all(isinstance(p,(list,tuple)) and len(p)==2 and all(type(i) is int for i in p) and 0<=p[0]<p[1]<=ci.shape[k] for k,p in enumerate(roi)),"ROI must use valid half-open native index bounds")
            base=[tuple(p) for p in roi]
        else:base=[(0,n) for n in ci.shape]
        # Do not invent an ROI: crop all support within the requested bounds.
        local=raw[slices(base)]
        # Preserve the physical plane raster halo for native airway sections.
        margin=int(np.ceil(radius/np.min(spacing)))+2 if selection=="airway_lumen" else 1
        local_bounds=bounds_of(local,margin=margin)
        bounds=[(lo+b[0],hi+b[0]) for (lo,hi),b in zip(local_bounds,base)]
        m=np.array(raw[slices(bounds)],dtype=np.uint8,copy=True)
        count=int(m.sum());shape=list(m.shape);ref=max(refinement_factors)
        limit=MAX_GRID//ref**3 if mesh!="none" else BRANCH_LIMIT
        if selection=="airway_lumen":limit=min(limit,BRANCH_LIMIT,FIELD_LIMIT if differential else BRANCH_LIMIT)
        foreground_limit=MAX_FOREGROUND//ref**3 if mesh=="volume" else None
        affine=a.copy();affine[:3,3]=a[:3,:3]@np.array([lo for lo,_ in bounds])+a[:3,3]
        touch=any(bool(np.take(m,i,axis=k).any()) for k in range(3) for i in (0,-1))
        receipt={"schema":"pulmo.case-domain-preparation/1","source_sha256":report["source_sha256"],
         "registry_sha256":report["assets"]["integrated-case.json"]["sha256"],"selection":selection,"region_label":region_label,
         "requested_roi":roi,"native_crop_bounds":bounds,"native_crop_shape":shape,"native_candidate_voxels":count,
         "full_selected_candidate_voxels":full_count,"retained_fraction":count/full_count,"touches_crop_boundary":touch,
         "mesh_request":mesh,"section_parameters":section_parameters,"grid_limit":limit,"foreground_limit":foreground_limit,"refinement_factors":list(refinement_factors),
         "attempts":[],"state":"PREPARATION_REQUIRED","solver_ready":False,"clinical_navigation_allowed":False,
         "review":"PENDING","boundary_conditions_assigned":False}
        hu=None
        if (min(shape)>=(5 if differential else 3) and int(np.prod(shape))<=limit and (foreground_limit is None or count<=foreground_limit)) or allow_coarsening:
            hu=np.asarray(ci.dataobj[slices(bounds)],dtype=np.float64)
            require(np.isfinite(hu).all(),"Nonfinite native CT")
        def fits(s,n,sp):
            return min(s)>=(5 if differential else 3) and int(np.prod(s))<=limit and (foreground_limit is None or n<=foreground_limit) and np.min(sp)/ref>=.1 and np.max(sp)<=10
        selected=None
        if fits(shape,count,spacing):
            require(hu is not None,"Missing native CT crop")
            selected=(m,hu,affine)
            receipt["resolution"]={"method":"native exact crop","factors":[1,1,1],"relative_volume_error":0.,"symmetric_difference_fraction":0.}
        elif allow_coarsening:
            # Enumerate bounded physical target sizes; deterministic first
            # eligible grid. No interpolation or automatic topology repair.
            factors_seen=set()
            for target in np.arange(.5,10.01,.5):
                factors=tuple(int(x) for x in np.maximum(1,np.floor(target/spacing)))
                if factors in factors_seen or factors==(1,1,1):continue
                factors_seen.add(factors)
                f=np.array(factors);g=(np.array(shape)+f-1)//f
                if min(g)<3 or np.prod(g)>limit or np.max(spacing*f)>10:continue
                counts,avg,den=occupancy(m,hu,factors);coarse=(2*counts>=den).astype(np.uint8)
                n=int(coarse.sum());overlap=int(counts[coarse!=0].sum())
                approx=n*den;error=(approx-count)/count;difference=(approx+count-2*overlap)/count
                entry={"factors":list(factors),"shape":g.tolist(),"foreground":n,"relative_volume_error":error,"symmetric_difference_fraction":difference}
                receipt["attempts"].append(entry)
                if not n or not fits(g,n,spacing*f) or abs(error)>max_relative_volume_error or difference>max_symmetric_difference:continue
                b=affine.copy();b[:3,:3]=a[:3,:3]*f;b[:3,3]=affine[:3,3]+a[:3,:3]@((f-1)/2)
                selected=(coarse,avg,b);receipt["resolution"]={"method":"majority occupancy; partial-block zero occupancy padding; CT mean over valid samples",**entry}
                break
        if selected is None:
            receipt["reason"]="No requested domain fits grid, foreground, resolution and error bounds; select an explicit smaller ROI or revise the research domain request."
        else:
            mm,hh,aa=selected
            # Component counts are evidence, not an assurance of equivalent topology.
            structure=ndi.generate_binary_structure(3,1)
            receipt["native_components_6"]=int(ndi.label(m,structure=structure)[1])
            receipt["prepared_components_6"]=int(ndi.label(mm,structure=structure)[1])
            receipt["prepared_voxel_to_ras_mm"]=aa.tolist()
            receipt["prepared_shape"]=list(mm.shape)
            for name,data in (("domain-ct.nii",hh),("domain-mask.nii",mm)):
                im=nib.Nifti1Image(data,aa);im.set_sform(aa,code=1);im.set_qform(None,code=0);im.header.set_xyzt_units("mm");nib.save(im,str(source/name))
            sources={k:{"path":name,"sha256":file_hash(source/name)} for k,name in (("ct","domain-ct.nii"),("mask","domain-mask.nii"))}
            inputs={k:{"source":k} for k in sources};stages=[]
            if selection=="airway_lumen":
                stages.append({"id":"branches","operation":"branch_geometry","inputs":inputs,"parameters":{"structure":selection,"section_parameters":section_parameters}})
                if differential:stages.append({"id":"differential","operation":"differential_geometry","inputs":{**inputs,"branches":{"stage":"branches"}},"parameters":{}})
            if mesh!="none":
                params={"structure":selection,"volume_mesh":mesh=="volume"}
                if mesh=="volume" and ref>1:params["refinement_factors"]=list(refinement_factors)
                stages.append({"id":"domain","operation":"numerical_domain","inputs":inputs,"parameters":params})
            plan={"schema":"pulmo.execution-plan/1","case_id":"ct-"+report["source_sha256"][:32],"sources":sources,"stages":stages}
            from pulmo_automation import OPERATIONS
            compile_plan(plan,OPERATIONS)
            (stage/"execution-plan.json").write_text(json.dumps(plan,indent=2,allow_nan=False))
            receipt.update(state="PLAN_PREPARED_APPROVAL_REQUIRED",plan="execution-plan.json",operations=[s["operation"] for s in stages])
        del local,raw,binary,airway,ci
        (stage/"domain-preparation.json").write_text(json.dumps(receipt,indent=2,allow_nan=False))
        require(not out.exists(),"Output appeared during preparation");stage.rename(out)
    return receipt

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("archive");p.add_argument("output")
    p.add_argument("--selection",required=True,choices=("lung","airway_lumen"));p.add_argument("--region-label",type=int)
    p.add_argument("--roi-json",help="Three half-open native index intervals as JSON")
    p.add_argument("--mesh",choices=("none","surface","volume"),default="surface")
    p.add_argument("--allow-coarsening",action="store_true");p.add_argument("--differential",action="store_true")
    p.add_argument("--section-parameters-json",help="Physical plane sampling parameters as JSON");p.add_argument("--refinement-factors",nargs="+",type=int,default=[1])
    p.add_argument("--max-relative-volume-error",type=float,default=.05);p.add_argument("--max-symmetric-difference",type=float,default=.15)
    a=p.parse_args();args=vars(a);roi=args.pop("roi_json");args["roi"]=json.loads(roi) if roi else None;params=args.pop("section_parameters_json");args["section_parameters"]=json.loads(params) if params else None
    print(json.dumps(prepare(**args),indent=2,allow_nan=False))
