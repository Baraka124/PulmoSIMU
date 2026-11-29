"""Run the existing partitioned Stokes/elastic solver on a prepared case."""
import argparse
import json
from pathlib import Path
import tempfile
import numpy as np
from browser_case_intake import require,read_json
from computational_assets import checked_file,file_hash
from fsi_workflow import run as coupled

def verify(prepared):
    root=Path(prepared).resolve(strict=True)
    receipt=checked_file(root,"fsi-preparation.json");r=read_json(receipt)
    require(r.get("schema")=="pulmo.case-fsi-preparation/1" and r.get("state")=="INTERFACE_REVIEW_REQUIRED" and r.get("clinical_navigation_allowed") is False,"Prepared coupled case required")
    tracked={receipt:file_hash(receipt)}
    def check(name,expected):
        p=checked_file(root,name);h=file_hash(p)
        require(h==expected,"Prepared FSI identity mismatch: "+name);tracked[p]=h
        return p
    check("source/source.nii",r["source_sha256"]);check("source/integrated-case.json",r["registry_sha256"])
    check("source/airway-candidate.raw",r["airway_mask_sha256"])
    rp=checked_file(root,"source/case-report.json");rep=read_json(rp);tracked[rp]=file_hash(rp)
    require(rep["source_sha256"]==r["source_sha256"] and rep["assets"]["integrated-case.json"]["sha256"]==r["registry_sha256"] and rep["assets"]["airway-candidate.raw"]["sha256"]==r["airway_mask_sha256"],"Case lineage mismatch")
    for n,h in r["crop_assets"].items():check("source/"+n,h)
    for role in ("fluid","solid"):
        index=check(role+"/domain.json",r["domains"][role]["manifest_sha256"]);m=read_json(index)
        require(m["ct_sha256"]==r["crop_assets"]["coupled-ct.nii"] and m["mask_sha256"]==r["crop_assets"][role+"-mask.nii"],"Domain crop mismatch")
        check(role+"/volume-mesh.npz",r["domains"][role]["mesh_sha256"])
    interface=read_json(check("interface.json",r["interface_sha256"]))
    return root,r,interface,tracked

def run(prepared,output,config):
    root,r,interface,tracked=verify(prepared)
    out=Path(output).resolve();require(not out.exists() and out!=root and root not in out.parents,"Separate new output required")
    require(isinstance(config,dict) and set(config)=={"preparation_sha256","interface_sha256","experiment"} and config["preparation_sha256"]==tracked[root/"fsi-preparation.json"] and config["interface_sha256"]==r["interface_sha256"],"Explicit reviewed preparation and interface identity required")
    ex=config["experiment"]
    require(isinstance(ex,dict) and ex.get("operator_interface_and_material_attested") is True and ex.get("interface_face_pairs")==interface["face_pairs"] and all(ex.get(role+"_mesh_sha256")==r["domains"][role]["mesh_sha256"] for role in ("fluid","solid")),"Explicit reviewed interface and mesh selection required")
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".case-fsi-",dir=out.parent) as tmp:
        stage=Path(tmp)/"package";result=coupled(root/"fluid",root/"solid",stage,ex)
        require(all(file_hash(p)==h for p,h in tracked.items()),"Prepared source changed during coupling")
        with np.load(stage/"coupled-fields.npz",allow_pickle=False) as z:
            x=z["solid_nodes_reference_RAS_mm"];u=z["solid_node_displacement_RAS_mm"];f=z["solid_boundary_triangles"];t=z["solid_tetrahedra"];J=z["solid_element_deformation_determinant"]
            stress=z["solid_element_linear_stress_Pa"];dev=stress-np.trace(stress,axis1=1,axis2=2)[:,None,None]*np.eye(3)/3
            vm=np.sqrt(1.5*np.sum(dev**2,axis=(1,2)))
            summary={"peak_displacement_mm":float(np.linalg.norm(u,axis=1).max()),"peak_von_mises_Pa":float(vm.max()),
                     "minimum_fluid_element_volume_ratio":result["quality"]["iterations"][-1]["minimum_fluid_element_volume_ratio"],
                     "interface_residual_mm":result["quality"]["iterations"][-1]["interface_displacement_residual_mm"],
                     "patch_fluxes_m3_s":result["quality"]["iterations"][-1]["patch_fluxes_m3_s"]}
            # Actual boundary and displacement, without invented stress interpolation.
            used,inv=np.unique(f,return_inverse=True)
            owners={tuple(sorted(map(int,face))):i for i,tet in enumerate(t) for face in (tet[[1,2,3]],tet[[0,3,2]],tet[[0,1,3]],tet[[0,2,1]])}
            owner=np.array([owners[tuple(sorted(map(int,face)))] for face in f])
            fields={"kind":"solid_surface","summary":{**summary,"minimum_J":float(J.min()),"maximum_J":float(J.max())},"nodes_RAS_mm":x[used].tolist(),"displacement_RAS_mm":u[used].tolist(),"triangles":inv.reshape(-1,3).tolist(),"face_von_mises_Pa":vm[owner].tolist(),"face_J":J[owner].tolist()}
        view={"schema":"pulmo.case-fsi-view/1","source_sha256":r["source_sha256"],"registry_sha256":r["registry_sha256"],"airway_mask_sha256":r["airway_mask_sha256"],
              "preparation_sha256":config["preparation_sha256"],"interface_sha256":r["interface_sha256"],"fields_sha256":file_hash(stage/"coupled-fields.npz"),
              "fields":fields,"quality":result["quality"],"review":"PENDING","clinical_navigation_allowed":False}
        (stage/"case-fsi-view.json").write_text(json.dumps(view,separators=(",",":"),allow_nan=False))
        # Reuse the existing source-bound physiology inspection contract.
        pv={**view,"schema":"pulmo.case-physiology-view/1","mode":"fsi","candidate_asset":"airway-candidate.raw","candidate_sha256":r["airway_mask_sha256"],"geometry_manifest_sha256":r["interface_sha256"],"result_manifest_sha256":file_hash(stage/"fsi-experiment.json"),"scope":"quasi-static coupled airway and explicitly reviewed solid region"}
        (stage/"case-physiology-view.json").write_text(json.dumps(pv,separators=(",",":"),allow_nan=False))
        pm={"schema":"pulmo.case-physiology-experiment/1","mode":"fsi","source_sha256":r["source_sha256"],"registry_sha256":r["registry_sha256"],"geometry_manifest_sha256":r["interface_sha256"],"assets":{n:{"sha256":file_hash(stage/n),"bytes":(stage/n).stat().st_size} for n in ("case-physiology-view.json","fsi-experiment.json","coupled-fields.npz")},"review":"PENDING","clinical_navigation_allowed":False}
        (stage/"case-physiology.json").write_text(json.dumps(pm,indent=2,allow_nan=False))
        manifest={"schema":"pulmo.case-fsi-experiment/1","source_sha256":r["source_sha256"],"registry_sha256":r["registry_sha256"],
                  "airway_mask_sha256":r["airway_mask_sha256"],"preparation_sha256":config["preparation_sha256"],"interface_sha256":r["interface_sha256"],
                  "config":config,"summary":summary,"assets":{p.name:{"sha256":file_hash(p),"bytes":p.stat().st_size} for p in stage.iterdir()},
                  "review":"PENDING","clinical_navigation_allowed":False}
        (stage/"case-fsi.json").write_text(json.dumps(manifest,indent=2,allow_nan=False))
        require(not out.exists(),"Output appeared");stage.rename(out)
    return manifest

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("prepared","output","config_json"):p.add_argument(n)
    a=p.parse_args();print(json.dumps(run(a.prepared,a.output,read_json(Path(a.config_json))),indent=2))
