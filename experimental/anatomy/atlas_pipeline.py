"""R4.3–R4.6 research atlas publication, using only actual source-aligned provider masks."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import numpy as np
from scipy import ndimage as ndi
from atlas_territories import grid,lobe_geometry,territories,LOBES,validate_labels
from atlas_networks import network,proximity
from atlas_mesh import export

SCHEMA="pulmo.computational-atlas/1"
PROFILE={"version":"R4.3-R4.6/1","territories":"terminal-euclidean-with-unresolved","network":"native-bounded-skeleton","surface":"native-lewiner-0.5"}
SOURCES={"airway":"airway.nii.gz","lobes":"lung-model/lobes.nii.gz","artery":"atlas/artery-mask.nii.gz","vein":"atlas/vein-mask.nii.gz"}
PROVIDER={"artery":"lung_arteries.nii.gz","vein":"lung_veins.nii.gz"}

def sha(path):
    with Path(path).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def write(path,obj):
    path.write_text(json.dumps(obj,allow_nan=False,separators=(",",":"))+"\n")

def load_mask(path,shape,a,lobes=False):
    import nibabel as nib
    if not path.is_file() or path.is_symlink() or not 0<path.stat().st_size<=128*1024**2:raise ValueError("Missing bounded mask")
    im=nib.load(str(path));s,sc=im.get_sform(coded=True);q,qc=im.get_qform(coded=True)
    if im.shape!=shape or sc<=0 or im.header.get_xyzt_units()[0]!="mm" or not np.allclose(s,a,rtol=0,atol=1e-4) or (qc and not np.allclose(s,q,rtol=0,atol=1e-4)):
        raise ValueError("Source mask grid mismatch")
    m=np.asarray(im.dataobj)
    if lobes:validate_labels(m)
    elif not np.all((m==0)|(m==1)):raise ValueError("Nonbinary source mask")
    return m.astype(np.uint8,copy=False)

def save(path,data,a):
    import nibabel as nib
    im=nib.Nifti1Image(data,a);im.header.set_xyzt_units("mm");im.set_sform(a,code=1);im.set_qform(None,code=0);nib.save(im,str(path))

def vascular(mask,other,airway,labels,a):
    count=int(np.count_nonzero(mask));_,n=ndi.label(mask,structure=ndi.generate_binary_structure(3,1))
    overlap=int(np.count_nonzero(mask & other)) if other is not None else None
    airway_overlap=int(np.count_nonzero(mask & airway)) if airway is not None else None
    groups=None
    if labels is not None:
        groups={name:int(np.count_nonzero((labels==i)&mask.astype(bool,copy=False))) for i,name in LOBES.items()}
        groups["outside_lobe_masks"]=count-sum(groups.values())
    return {"foreground_voxels":count,"volume_ml":count*abs(float(np.linalg.det(a[:3,:3])))/1000,
            "face_connected_components":int(n),"other_vascular_mask_overlap_voxels":overlap,"airway_overlap_voxels":airway_overlap,
            "lobe_voxels":groups,"perfusion_inferred":False,"flow_direction_inferred":False}

def regional_correspondence(labels,assignment,terr,masks,networks,a):
    """Native voxel occupancy, not vascular supply or ventilation."""
    if labels is None:
        return {"state":"BLOCKED","reason":"MODEL_LOBES_UNAVAILABLE"}
    seeds=terr.get("seeds",[])
    n=len(seeds)+1
    ml=abs(float(np.linalg.det(a[:3,:3])))/1000
    rows={name:{"lobe_voxels":int(np.count_nonzero(labels==i)),
                "territory_state":terr.get("state"),"structures":{}}
          for i,name in LOBES.items()}
    for name,row in rows.items():
        row["assigned_voxels"]=terr.get("lobes",{}).get(name,{}).get("assigned_voxels",0)
        row["unassigned_voxels"]=row["lobe_voxels"]-row["assigned_voxels"]
    terminal=[{"id":s["id"],"lobe":s["lobe"],"structures":{}} for s in seeds]
    outside={}
    for structure in ("airway","artery","vein"):
        mask=masks.get(structure)
        net=networks.get(structure)
        node_lobes=np.asarray(net["node_lobes"],dtype=int) if net else np.empty(0,dtype=int)
        for i,name in LOBES.items():
            row=rows[name]
            if mask is None:
                row["structures"][structure]={"state":"SOURCE_UNAVAILABLE"}
                continue
            inside=(labels==i)&(mask!=0)
            count=int(np.count_nonzero(inside))
            assigned=int(np.count_nonzero(inside&(assignment!=0)))
            row["structures"][structure]={"state":"REVIEW_PENDING","mask_voxels":count,
                "mask_volume_ml":count*ml,"assigned_mask_voxels":assigned,
                "unassigned_mask_voxels":count-assigned,
                "graph_state":net["state"] if net else "UNAVAILABLE",
                "graph_nodes":int(np.count_nonzero(node_lobes==i)) if net else None}
        if mask is None:
            outside[structure]=None
            for row in terminal:row["structures"][structure]=None
            continue
        outside[structure]=int(np.count_nonzero((labels==0)&(mask!=0)))
        counts=np.zeros(n,dtype=np.int64)
        for k in range(labels.shape[2]):
            counts+=np.bincount(assignment[:,:,k][mask[:,:,k]!=0],minlength=n)
        for row in terminal:row["structures"][structure]=int(counts[row["id"]])
    return {"state":"PARTIAL_REVIEW_PENDING" if any(k not in masks for k in ("airway","artery","vein")) or terr.get("state")!="ESTIMATED_REVIEW_PENDING" else "REVIEW_PENDING",
            "method":"Native-grid mask intersection with lobes and estimated airway terminal territories",
            "lobes":rows,"outside_lobe_mask_voxels":outside,"terminal_occupancy":terminal,
            "perfusion_inferred":False,"ventilation_inferred":False,"connectivity_inferred":False}

def publish(ct_path,package,inference,manifest_sha):
    import nibabel as nib
    from study_worker import validate_ct
    ct_path,package,inference=map(Path,(ct_path,package,inference));out=package/"atlas"
    if len(manifest_sha)!=64 or any(x not in "0123456789abcdef" for x in manifest_sha):raise ValueError("Model manifest identity required")
    ct=validate_ct(ct_path);a,_=grid(ct.shape,ct.affine);before=sha(ct_path)
    out.mkdir();sources={};masks={};originals={}
    for name,rel in SOURCES.items():
        original=package/rel if name not in PROVIDER else inference/PROVIDER[name]
        try:
            h=sha(original);m=load_mask(original,ct.shape,a,name=="lobes")
            if name in PROVIDER:
                regional=package/"regions"/name/"mask.nii.gz"
                if regional.exists() and sha(regional)!=h:raise ValueError("Regional provider identity mismatch")
                shutil.copyfile(original,package/rel)
                if sha(package/rel)!=h:raise ValueError("Mask copy changed")
            if sha(original)!=h:raise ValueError("Source changed")
            sources[name]={"state":"AVAILABLE","path":rel,"sha256":h};masks[name]=m;originals[name]=original
        except (ValueError,OSError,MemoryError):
            if name in PROVIDER and (package/rel).is_file():(package/rel).unlink()
            sources[name]={"state":"BLOCKED","reason":"SOURCE_UNAVAILABLE_OR_INVALID"}
    labels=masks.get("lobes");networks={}
    for name in ("airway","artery","vein"):
        if name in masks:
            networks[name]=network(masks[name],a,labels)
    summaries={k:{x:v[x] for x in ("state","foreground_voxels","volume_ml","graph_components","cycle_rank","total_branch_length_mm","blocked_input_voxels") if x in v}|{"nodes":len(v["nodes_ijk"]),"edges":len(v["edges"]),"branches":len(v["branches"]),"tile_count":len(v["tiles"])} for k,v in networks.items()}
    links,near=proximity(networks)
    write(out/"network-graph.json",{"schema":"pulmo.atlas-networks/1","ct_sha256":before,"sources":sources,"source_shape":list(ct.shape),"voxel_to_ras_mm":a.tolist(),
        "networks":networks,"cross_network_proximity":links,"proximity_summary":near,
        "cross_network_connectivity_inferred":False,"tile_seams_connected":False,"review":"PENDING","clinical_navigation_allowed":False})
    if labels is None:
        lobar={"state":"BLOCKED","reason":"MODEL_LOBES_UNAVAILABLE"}
        terr={"state":"BLOCKED","reason":"MODEL_LOBES_UNAVAILABLE"}
        assignment=None
    else:
        interfaces,lobar=lobe_geometry(labels,a);lobar["state"]="REVIEW_PENDING"
        save(out/"lobar-interfaces.nii.gz",interfaces,a);del interfaces
        assignment,terr=territories(labels,a,networks.get("airway"))
        save(out/"terminal-territories.nii.gz",assignment,a)
    write(out/"territories.json",{"schema":"pulmo.atlas-territories/1","ct_sha256":before,"lobar_geometry":lobar,"territories":terr,"source_lobes_sha256":sources["lobes"].get("sha256"),"review":"PENDING","clinical_navigation_allowed":False})
    regional=regional_correspondence(labels,assignment,terr,masks,networks,a)
    del assignment
    vascular_rows={}
    for name,other in (("artery","vein"),("vein","artery")):
        vascular_rows[name]=vascular(masks[name],masks.get(other),masks.get("airway"),labels,a) if name in masks else {"state":"SOURCE_UNAVAILABLE"}
    write(out/"vascular.json",{"schema":"pulmo.atlas-vascular/1","ct_sha256":before,"networks":vascular_rows,"regional_correspondence":regional,"review":"PENDING","clinical_navigation_allowed":False})
    # Lazy layer masks: don't hold five full native-volume boolean copies simultaneously.
    def layers():
        for key in ("airway","artery","vein"):
            if key in masks:yield key,masks[key]
        if labels is not None:
            for i,name in LOBES.items():yield name,labels==i
    mesh=export(out/"surfaces",ct.shape,a,layers(),display_refinement=os.environ.get("PULMO_R5_DISPLAY")=="1")
    for name,row in mesh["layers"].items():
        source=name if name in ("airway","artery","vein") else "lobes"
        row["source_mask_sha256"]=sources[source].get("sha256")
        row["source_label"]=next((i for i,v in LOBES.items() if v==name),None)
    write(out/"surfaces"/"quality.json",{"schema":"pulmo.atlas-surfaces/1","ct_sha256":before,**mesh})
    from r6_morphometry import report as morphometry_report
    try:write(out/"morphometry-quality.json",morphometry_report(labels,a,lobar,networks,mesh,before,sources))
    except (ValueError,RuntimeError,MemoryError):
        write(out/"morphometry-quality.json",{"schema":"pulmo.atlas-morphometry/1","ct_sha256":before,"source_hashes":{k:v.get("sha256") for k,v in sources.items()},"state":"BLOCKED","reason":"METRIC_COMPUTATION_REJECTED","review":"PENDING","clinical_validation":False,"clinical_navigation_allowed":False})
    from r6_structure_function import report as hydraulic_report, SCHEMA as hydraulic_schema
    graph_hash=sha(out/"network-graph.json")
    try:write(out/"hydraulic-quality.json",hydraulic_report(networks,before,sources,graph_hash))
    except (ValueError,RuntimeError,MemoryError):
        write(out/"hydraulic-quality.json",{"schema":hydraulic_schema,"ct_sha256":before,"graph_sha256":graph_hash,"source_hashes":{k:v.get("sha256") for k,v in sources.items()},"state":"BLOCKED","reason":"METRIC_COMPUTATION_REJECTED","review":"PENDING","clinical_validation":False,"clinical_navigation_allowed":False})
    if sha(ct_path)!=before or any(sha(originals[k])!=s["sha256"] or sha(package/s["path"])!=s["sha256"] for k,s in sources.items() if s["state"]=="AVAILABLE"):
        raise ValueError("Atlas input identity changed")
    assets={p.relative_to(package).as_posix():{"sha256":sha(p),"bytes":p.stat().st_size} for p in out.rglob("*") if p.is_file()}
    report={"schema":SCHEMA,"profile":PROFILE,"state":"REVIEW_PENDING" if all(s["state"]=="AVAILABLE" for s in sources.values()) and all(v["state"]=="REVIEW_PENDING" for v in networks.values()) and set(mesh["layers"])=={"airway","artery","vein",*LOBES.values()} and all(v["state"]=="SURFACE_REVIEW_PENDING" for v in mesh["layers"].values()) and terr["state"]=="ESTIMATED_REVIEW_PENDING" else "PARTIAL_REVIEW_PENDING",
        "ct_sha256":before,"model_manifest_sha256":manifest_sha,"source_shape":list(ct.shape),"voxel_to_ras_mm":a.tolist(),"sources":sources,
        "stages":{"R4.3":{"lobar_state":lobar["state"],"territory_state":terr["state"],"assigned_voxels":terr.get("assigned_voxels"),"unassigned_voxels":terr.get("unassigned_voxels")},
                  "R4.4":{"artery":summaries.get("artery"),"vein":summaries.get("vein")},
                  "R4.5":{"networks":summaries,"proximity":near,"cross_network_connectivity_inferred":False},
                  "R4.6":{"state":mesh["state"],"triangles":mesh["triangles"],"layers":{k:{"state":v["state"],"stl":v["stl"]} for k,v in mesh["layers"].items()},"glb":mesh["glb"],"display_glb":mesh.get("display_glb"),"print_certified":False}},
        "assets":assets,"review":"PENDING","clinical_validation":False,"clinical_navigation_allowed":False,
        "limitations":["Provider anatomy is not clinically validated","Lobar interfaces are not observed fissures","Terminal territories are geometric estimates, not physiological or named bronchopulmonary segments","No vascular flow or inter-network connectivity inferred","Tile seams are not connected","Mesh self-intersection and print suitability not certified"]}
    write(out/"quality.json",report)
    return report

if __name__=="__main__":
    import resource
    resource.setrlimit(resource.RLIMIT_AS,(4*1024**3,4*1024**3))
    resource.setrlimit(resource.RLIMIT_FSIZE,(256*1024**2,256*1024**2))
    resource.setrlimit(resource.RLIMIT_CPU,(840,850));resource.setrlimit(resource.RLIMIT_CORE,(0,0));os.umask(0o077)
    publish(*sys.argv[1:])

