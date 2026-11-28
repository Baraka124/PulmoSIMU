"""Local instrument mechanics experiment on verified airway implicit geometry."""
import argparse
import json
from pathlib import Path
import tempfile
import numpy as np
import nibabel as nib
from computational_assets import checked_file,file_hash
from instrument_mechanics import solve

def run(parent,output,config):
    root=Path(parent).resolve(strict=True);out=Path(output).resolve()
    if out.exists() or out==root or root in out.parents:raise ValueError("Separate new output required")
    required={"geometry_manifest_sha256","field_sha256","initial_RAS_mm","rest_segment_mm","axial_rigidity_N",
      "bending_rigidity_N_mm2","radius_mm","contact_stiffness_N_mm","friction_coefficient",
      "sliding_velocity_RAS_mm_s","tip_force_RAS_N","max_iterations","operator_instrument_and_pose_attested"}
    if not isinstance(config,dict) or set(config)!=required or config["operator_instrument_and_pose_attested"] is not True:
        raise ValueError("Explicit instrument parameters and pose required")
    index=checked_file(root,"geometry.json")
    if index.stat().st_size>262144:raise ValueError("Oversized geometry manifest")
    ih=file_hash(index);meta=json.loads(index.read_text())
    if ih!=config["geometry_manifest_sha256"] or meta.get("schema")!="pulmo.differential-geometry-package/1" or meta.get("structure")!="airway_lumen":
        raise ValueError("Airway geometry identity mismatch")
    name="signed-distance-mm.nii";p=checked_file(root,name);info=meta["assets"][name]
    if config["field_sha256"]!=info["sha256"] or p.stat().st_size!=info["bytes"] or p.stat().st_size>20_000_000 or file_hash(p)!=info["sha256"]:
        raise ValueError("Lumen field integrity mismatch")
    im=nib.load(str(p));a,ac=im.get_sform(coded=True);q,qc=im.get_qform(coded=True)
    if len(im.shape)!=3 or list(im.shape)!=meta["shape"] or np.prod(im.shape)>2_000_000 or not ac or im.header.get_xyzt_units()[0]!="mm" or not np.allclose(a,meta["voxel_to_ras_mm"],atol=1e-4,rtol=0) or (qc and not np.allclose(q,a,atol=1e-4,rtol=0)):
        raise ValueError("Unambiguous aligned physical grid required")
    kwargs={k:config[k] for k in required-{"geometry_manifest_sha256","field_sha256","initial_RAS_mm","operator_instrument_and_pose_attested"}}
    fields,quality=solve(np.asarray(im.dataobj),a,config["initial_RAS_mm"],**kwargs)
    if file_hash(index)!=ih or file_hash(p)!=info["sha256"]:raise ValueError("Geometry changed during experiment")
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".instrument-",dir=out.parent) as tmp:
        stage=Path(tmp)/"package";stage.mkdir()
        np.savez_compressed(stage/"instrument-fields.npz",**fields)
        (stage/"experiment.json").write_text(json.dumps(config,indent=2,allow_nan=False))
        manifest={"schema":"pulmo.instrument-mechanics/1","geometry_manifest_sha256":ih,
          "field_sha256":info["sha256"],"ct_sha256":meta["ct_sha256"],"mask_sha256":meta["mask_sha256"],
          "source_files_rehashed":False,"quality":quality,
          "assets":{p.name:{"sha256":file_hash(p),"bytes":p.stat().st_size} for p in stage.iterdir()},
          "review":"PENDING","clinical_navigation_allowed":False}
        (stage/"instrument-experiment.json").write_text(json.dumps(manifest,indent=2,allow_nan=False))
        if out.exists():raise ValueError("Output appeared during experiment")
        stage.rename(out)
    return manifest

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("geometry");p.add_argument("config_json");p.add_argument("output")
    a=p.parse_args()
    print(json.dumps(run(a.geometry,a.output,json.loads(Path(a.config_json).read_text())),indent=2))
