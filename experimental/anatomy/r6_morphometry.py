"""R6 source-linked quantitative anatomy, research candidates only."""
import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from atlas_territories import LOBES,grid,validate_labels

def distribution(values):
    v=np.asarray(values,dtype=float)
    if not v.size:return {"count":0,"min":None,"median":None,"p95":None,"max":None}
    if not np.isfinite(v).all():raise ValueError("Nonfinite metric")
    return {"count":len(v),"min":float(v.min()),"median":float(np.median(v)),"p95":float(np.percentile(v,95)),"max":float(v.max())}

def lobar_metrics(labels,affine,geometry,mesh):
    if labels is None:return {"state":"SOURCE_UNAVAILABLE","lobes":{}}
    a,spacing=grid(labels.shape,affine);validate_labels(labels)
    voxel=float(abs(np.linalg.det(a[:3,:3])));total=int(np.count_nonzero(labels));rows={}
    for i,name in LOBES.items():
        m=labels==i;n=int(np.count_nonzero(m));q=geometry.get("lobes",{}).get(name,{})
        row={"voxel_count":n,"volume_ml":n*voxel/1000,"fraction_of_labeled_lung":n/total if total else None,
             "centroid_ras_mm":q.get("centroid_ras_mm"),"bounds_ijk":q.get("bounds_ijk"),"boundary_faces":q.get("boundary_faces",[])}
        if n:
            cs,nc=ndi.label(m,structure=ndi.generate_binary_structure(3,1))
            sizes=np.zeros(nc+1,dtype=np.int64)
            for k in range(cs.shape[2]):sizes+=np.bincount(cs[:,:,k].ravel(),minlength=nc+1)
            sizes=sizes[1:];del cs
            row.update(components_6=int(nc),largest_component_fraction=float(sizes.max()/n))
            profiles=[]
            for axis in range(3):
                count=m.sum(axis=tuple(k for k in range(3) if k!=axis),dtype=np.int64)
                peak=int(np.argmax(count))
                profiles.append({"axis":axis,"peak_slice_index":peak,"peak_area_mm2":float(count[peak]*voxel/spacing[axis]),
                                 "occupied_slices":int(np.count_nonzero(count))})
            row["native_slice_profiles"]=profiles
        else:row.update(components_6=0,largest_component_fraction=None,native_slice_profiles=[])
        surface=mesh.get("layers",{}).get(name,{})
        mv=surface.get("signed_volume_mm3");area=surface.get("surface_area_mm2")
        row.update(native_mesh_state=surface.get("state","UNAVAILABLE"),native_mesh_area_mm2=area,
                   native_mesh_volume_ml=mv/1000 if mv is not None else None,
                   mesh_mask_volume_difference_fraction=(mv-n*voxel)/(n*voxel) if n and mv is not None else None)
        rows[name]=row
    return {"state":"REVIEW_PENDING","total_labeled_volume_ml":total*voxel/1000,"lobes":rows}

def network_metrics(g):
    if not g:return {"state":"SOURCE_UNAVAILABLE"}
    p=np.asarray(g["nodes_ras_mm"],dtype=float).reshape(-1,3);n=len(p)
    if not n:return {"state":g["state"],"nodes":0,"foreground_voxels":g.get("foreground_voxels")}
    e=np.asarray(g["edges"],dtype=int).reshape(-1,2)
    if not np.isfinite(p).all() or (e.size and (e.min()<0 or e.max()>=n)):raise ValueError("Invalid graph")
    adj=coo_matrix((np.ones(len(e)),(e[:,0],e[:,1])),shape=(n,n)).tocsr()
    nc,ids=connected_components(adj,directed=False);counts=np.bincount(ids,minlength=nc)
    degree=np.asarray(g["degrees"]);seam=np.asarray(g["seam_nodes"],dtype=bool)
    ratios=[];lengths=[];min_radii=[];excluded=0;regional={name:[] for name in LOBES.values()}
    for b in g["branches"]:
        path=np.asarray(b["nodes"],dtype=int)
        if len(path)<2 or path.min()<0 or path.max()>=n:raise ValueError("Invalid branch")
        length=float(b["length_mm"]);chord=float(np.linalg.norm(p[path[-1]]-p[path[0]]))
        if b.get("closed") or b.get("seam_contact") or chord<=1e-9:excluded+=1;continue
        ratios.append(length/chord);lengths.append(length);min_radii.append(float(b["minimum_EDT_radius_mm"]))
        if b.get("dominant_lobe") in regional:regional[b["dominant_lobe"]].append(length)
    return {"state":g["state"],"nodes":n,"edges":len(e),"graph_components":int(nc),
            "largest_component_node_fraction":float(counts.max()/n),"nonseam_terminal_nodes":int(np.count_nonzero((degree==1)&~seam)),
            "nonseam_junction_nodes":int(np.count_nonzero((degree>=3)&~seam)),"seam_nodes":int(seam.sum()),
            "branch_length_mm":distribution(lengths),"branch_minimum_EDT_radius_mm":distribution(min_radii),
            "branch_path_to_chord_ratio":distribution(ratios),"closed_seam_or_zero_chord_excluded":excluded,
            "skeletonized_input_fraction":g.get("skeletonized_input_voxels",0)/g["foreground_voxels"] if g.get("foreground_voxels") else None,
            "dominant_lobe_branch_lengths_mm":{name:distribution(v) for name,v in regional.items()},
            "continuity_certified":False,"generation_inferred":False}

def report(labels,a,lobar,networks,mesh,ct_sha,sources):
    return {"schema":"pulmo.atlas-morphometry/1","ct_sha256":ct_sha,
            "source_hashes":{k:v.get("sha256") for k,v in sources.items()},
            "lobar":lobar_metrics(labels,a,lobar,mesh),
            "networks":{k:network_metrics(networks.get(k)) for k in ("airway","artery","vein")},
            "review":"PENDING","clinical_validation":False,"clinical_navigation_allowed":False,
            "limitations":["Mask volume is segmentation-derived, not functional lung volume.","Slice areas use native voxel faces.","EDT radii are distance-transform indicators, not measured luminal diameters.","Graph components exclude connections across tile seams; continuity not certified.","No clinical thresholds or ground-truth segmentation comparison."]}
