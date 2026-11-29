"""Execute reviewed research experiments from prepared PulmoSIMU domains.
All physical parameters come from explicit configuration. Browser view files
are bounded inspection derivatives; full numerical fields remain in NPZ.
"""
import argparse
import json
from pathlib import Path
import tempfile
import numpy as np
from computational_assets import checked_file,file_hash
from browser_case_intake import require,read_json
from pulmonary_haemodynamics_workflow import run as haemodynamics
from linear_solid_workflow import run as linear
from hyperelastic_solid_workflow import run as hyperelastic

MODES={"haemodynamics":(haemodynamics,"branch-analysis.json","haemodynamic-experiment.json","haemodynamic-fields.npz"),
       "linear":(linear,"domain.json","elastic-experiment.json","elastic-fields.npz"),
       "hyperelastic":(hyperelastic,"domain.json","hyperelastic-experiment.json","hyperelastic-fields.npz")}

def view_fields(mode,stage,field_name,quality):
    with np.load(stage/field_name,allow_pickle=False) as z:
        if mode=="haemodynamics":
            t=z["times_s"];ids=z["node_ids"];i=int(np.flatnonzero(ids==quality["inlet_node"])[0])
            # Preserve exact selected time samples, including both endpoints.
            pick=np.unique(np.linspace(0,len(t)-1,min(1001,len(t)),dtype=int))
            return {"kind":"waveform","sample_count":len(t),"sampled_indices":pick.tolist(),
                "times_s":t[pick].tolist(),"inlet_pressure_Pa":z["pressure_Pa"][pick,i].tolist(),
                "inlet_flow_m3_s":z["inlet_flow_m3_s"][pick].tolist(),
                "distal_total_flow_m3_s":z["terminal_distal_flow_m3_s"][pick].sum(axis=1).tolist(),
                "storage_volume_m3":z["terminal_storage_volume_m3"][pick].sum(axis=1).tolist()}
        x=z["nodes_RAS_mm"];u=z["node_displacement_RAS_mm"];f=z["boundary_triangles"]
        t=z["tetrahedra"];J=z["element_deformation_determinant"]
        sigma=z["element_linear_stress_Pa"] if mode=="linear" else z["element_cauchy_stress_Pa"]
        dev=sigma-np.trace(sigma,axis1=1,axis2=2)[:,None,None]*np.eye(3)/3
        vm=np.sqrt(1.5*np.sum(dev**2,axis=(1,2)))
        # Exact boundary face -> owning tetrahedron, no smoothing or interpolation.
        summary={"peak_displacement_mm":float(np.linalg.norm(u,axis=1).max()),"peak_von_mises_Pa":float(vm.max()),
                 "minimum_J":float(J.min()),"maximum_J":float(J.max()),"tetrahedra":len(t),"boundary_faces":len(f)}
        if len(f)>30000:
            return {"kind":"solid_summary","summary":summary,"reason":"Boundary display budget exceeded; full fields in NPZ"}
        owners={tuple(sorted(map(int,face))):i for i,tet in enumerate(t) for face in (tet[[1,2,3]],tet[[0,3,2]],tet[[0,1,3]],tet[[0,2,1]])}
        owner=np.array([owners[tuple(sorted(map(int,face)))] for face in f])
        used,inv=np.unique(f,return_inverse=True)
        return {"kind":"solid_surface","summary":summary,"nodes_RAS_mm":x[used].tolist(),
                "displacement_RAS_mm":u[used].tolist(),"triangles":inv.reshape(-1,3).tolist(),
                "face_von_mises_Pa":vm[owner].tolist(),"face_J":J[owner].tolist()}

def run(prepared,geometry,output,config):
    root=Path(prepared).resolve(strict=True);geo=Path(geometry).resolve(strict=True);out=Path(output).resolve()
    require(not out.exists() and out not in (root,geo) and root not in out.parents and geo not in out.parents,"Separate new experiment output required")
    require(isinstance(config,dict) and set(config)=={"mode","geometry_manifest_sha256","experiment"} and config["mode"] in MODES,"Explicit model, geometry identity and experiment required")
    mode=config["mode"];solver,index_name,manifest_name,field_name=MODES[mode]
    receipt_path=checked_file(root,"domain-preparation.json");plan_path=checked_file(root,"execution-plan.json")
    receipt=read_json(receipt_path);plan=read_json(plan_path);src=root/"source"
    require(receipt.get("state")=="PLAN_PREPARED_APPROVAL_REQUIRED" and receipt.get("clinical_navigation_allowed") is False,"Prepared candidate required")
    if mode=="haemodynamics":
        require(receipt.get("schema")=="pulmo.case-vascular-preparation/1" and receipt.get("selection")=="vascular_candidate" and receipt.get("arterial_venous_identity")=="UNRESOLVED","Unclassified vascular preparation required")
    else:
        require(receipt.get("schema")=="pulmo.case-domain-preparation/1" and receipt.get("selection")=="lung" and receipt.get("mesh_request")=="volume","Prepared volumetric airspace region required")
    ct=checked_file(src,"domain-ct.nii");mask=checked_file(src,"domain-mask.nii")
    original=checked_file(src,"source.nii");registry=checked_file(src,"integrated-case.json")
    index=checked_file(geo,index_name);meta=read_json(index)
    tracked={p:file_hash(p) for p in (receipt_path,plan_path,ct,mask,original,registry,index)}
    require(tracked[original]==receipt["source_sha256"] and tracked[registry]==receipt["registry_sha256"],"Original case identity mismatch")
    require(tracked[ct]==plan["sources"]["ct"]["sha256"] and tracked[mask]==plan["sources"]["mask"]["sha256"],"Prepared domain identity mismatch")
    require(tracked[index]==config["geometry_manifest_sha256"],"Reviewed geometry identity mismatch")
    require(meta.get("ct_sha256")==tracked[ct] and meta.get("mask_sha256")==tracked[mask] and meta.get("structure")==("vascular_candidate" if mode=="haemodynamics" else "lung"),"Geometry source identity mismatch")
    asset_name="vascular-labels.raw" if mode=="haemodynamics" else "airspace-labels.raw"
    evidence=checked_file(src,asset_name);tracked[evidence]=file_hash(evidence)
    original_report=checked_file(src,"case-report.json");tracked[original_report]=file_hash(original_report)
    rep=read_json(original_report)
    require(rep["source_sha256"]==tracked[original] and rep["assets"]["integrated-case.json"]["sha256"]==tracked[registry] and rep["assets"][asset_name]["sha256"]==tracked[evidence],"Candidate evidence identity mismatch")
    for name in (("branch-graph.json","branch-morphometry.json") if mode=="haemodynamics" else (config["experiment"]["mesh_asset"],)):
        p=checked_file(geo,name);tracked[p]=file_hash(p)
        require(tracked[p]==meta["assets"][name]["sha256"],"Geometry asset identity mismatch")
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".case-physiology-",dir=out.parent) as tmp:
        stage=Path(tmp)/"package"
        result=solver(geo,stage,config["experiment"])
        require(all(file_hash(p)==h for p,h in tracked.items()),"Input changed during experiment")
        view={"schema":"pulmo.case-physiology-view/1","mode":mode,"source_sha256":tracked[original],"registry_sha256":tracked[registry],
              "candidate_asset":asset_name,"candidate_sha256":tracked[evidence],"geometry_manifest_sha256":tracked[index],
              "result_manifest_sha256":file_hash(stage/manifest_name),"fields_sha256":file_hash(stage/field_name),
              "native_crop_bounds":receipt["native_crop_bounds"],"quality":result["quality"],"fields":view_fields(mode,stage,field_name,result["quality"]),
              "scope":"unclassified vascular candidate hypothesis" if mode=="haemodynamics" else "homogenized intensity-selected airspace region",
              "review":"PENDING","clinical_navigation_allowed":False}
        (stage/"case-physiology-view.json").write_text(json.dumps(view,separators=(",",":"),allow_nan=False))
        handoff={"schema":"pulmo.case-physiology-experiment/1","mode":mode,"source_sha256":tracked[original],"registry_sha256":tracked[registry],
                 "preparation_sha256":tracked[receipt_path],"plan_sha256":tracked[plan_path],"crop_ct_sha256":tracked[ct],"crop_mask_sha256":tracked[mask],
                 "geometry_manifest_sha256":tracked[index],"assets":{p.name:{"sha256":file_hash(p),"bytes":p.stat().st_size} for p in stage.iterdir()},
                 "review":"PENDING","clinical_navigation_allowed":False}
        (stage/"case-physiology.json").write_text(json.dumps(handoff,indent=2,allow_nan=False))
        require(not out.exists(),"Output appeared");stage.rename(out)
    return handoff

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("prepared","geometry","output","config_json"):p.add_argument(name)
    a=p.parse_args()
    print(json.dumps(run(a.prepared,a.geometry,a.output,json.loads(Path(a.config_json).read_text())),indent=2,allow_nan=False))
