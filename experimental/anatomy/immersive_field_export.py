"""Export actual computed scalar samples for local immersive inspection."""
import argparse
import hashlib
import json
from pathlib import Path
import nibabel as nib
import numpy as np
from computational_assets import checked_file,file_hash

MODELS={
 "stokes":("stokes-experiment.json","pulmo.stokes-experiment/1","stokes-fields.npz",{"pressure":("node_pressure_Pa","Pa"),"speed":("node_velocity_RAS_m_s","m/s")}),
 "linear_solid":("elastic-experiment.json","pulmo.linear-solid-experiment/1","elastic-fields.npz",{"displacement":("node_displacement_RAS_mm","mm")}),
 "hyperelastic":("hyperelastic-experiment.json","pulmo.hyperelastic-solid-experiment/1","hyperelastic-fields.npz",{"displacement":("node_displacement_RAS_mm","mm")}),
}
def run(package,mask,output,*,mode,quantity,max_points=10000):
    root=Path(package).resolve(strict=True);mask=Path(mask).resolve(strict=True);out=Path(output).resolve()
    if out.exists() or mode not in MODELS or type(max_points) is not int or not 100<=max_points<=20000:raise ValueError("Explicit bounded new field export required")
    index,schema,asset,quantities=MODELS[mode]
    if quantity not in quantities:raise ValueError("Unsupported quantity")
    p=checked_file(root,index);ih=file_hash(p);meta=json.loads(p.read_text())
    if meta.get("schema")!=schema or meta.get("structure") not in ("airway_lumen","pulmonary_artery","pulmonary_vein","lung","RUL","RML","RLL","LUL","LLL"):
        raise ValueError("Unsupported experiment identity")
    mh=file_hash(mask)
    if mh!=meta["mask_sha256"]:raise ValueError("Mask source mismatch")
    im=nib.load(str(mask))
    if len(im.shape)!=3 or np.prod(im.shape)>2_000_000:raise ValueError("Bounded source mask required")
    m=np.asarray(im.dataobj)
    if not np.all((m==0)|(m==1)):raise ValueError("Binary mask required")
    raw_hash=hashlib.sha256(m.astype(np.uint8).tobytes(order="F")).hexdigest()
    f=checked_file(root,asset);info=meta["assets"][asset];h=file_hash(f)
    if h!=info["sha256"] or f.stat().st_size!=info["bytes"] or f.stat().st_size>150_000_000:raise ValueError("Field integrity mismatch")
    key,unit=quantities[quantity]
    with np.load(f,allow_pickle=False) as z:
        x=z["nodes_RAS_mm"];v=z[key]
    if x.ndim!=2 or x.shape[1]!=3 or not len(x) or len(x)>20000 or v.shape not in ((len(x),),(len(x),3)) or not np.isfinite(x).all() or not np.isfinite(v).all():raise ValueError("Aligned finite nodal field required")
    if v.ndim==2:v=np.linalg.norm(v,axis=1)
    ids=np.linspace(0,len(x)-1,min(len(x),max_points),dtype=int)
    if file_hash(p)!=ih or file_hash(f)!=h or file_hash(mask)!=mh:raise ValueError("Source changed during export")
    record={"schema":"pulmo.immersive-scalar-field/1","ct_sha256":meta["ct_sha256"],"mask_raw_sha256":raw_hash,
        "mask_file_sha256":mh,"experiment_sha256":ih,"field_sha256":h,"structure":meta["structure"],
        "quantity":quantity,"unit":unit,"positions_RAS_mm":x[ids].tolist(),"values":v[ids].tolist(),
        "range":[float(v.min()),float(v.max())],"sampling":"deterministic nodal subset; reference coordinates",
        "clinical_navigation_allowed":False}
    with out.open("x") as handle:json.dump(record,handle,separators=(",",":"),allow_nan=False)
    return record

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("package");p.add_argument("mask");p.add_argument("output");p.add_argument("--mode",required=True);p.add_argument("--quantity",required=True)
    a=p.parse_args();run(a.package,a.mask,a.output,mode=a.mode,quantity=a.quantity)
