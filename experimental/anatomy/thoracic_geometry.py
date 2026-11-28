"""Coverage-aware geometric relations between independently supplied anatomical masks."""
import itertools
import numpy as np
from scipy import ndimage as ndi
from segmentation_pipeline import KINDS

LOBES={"RUL","RML","RLL","LUL","LLL"}
MAX_GRID=2_000_000

def analyze(structures,affine):
    if not isinstance(structures,dict) or not 2<=len(structures)<=len(KINDS) or not set(structures)<=set(KINDS):
        raise ValueError("At least two supported anatomical structure claims required")
    a=np.asarray(affine,dtype=float)
    if a.shape!=(4,4) or not np.isfinite(a).all() or not np.allclose(a[3],[0,0,0,1]):
        raise ValueError("Invalid affine")
    s=np.linalg.norm(a[:3,:3],axis=0)
    if np.any(s<.1) or np.any(s>10) or not np.allclose((a[:3,:3]/s).T@(a[:3,:3]/s),np.eye(3),rtol=0,atol=1e-5):
        raise ValueError("Orthogonal mm grid required")
    data={};rows={};shape=None;voxel_ml=abs(float(np.linalg.det(a[:3,:3])))/1000
    for name,item in structures.items():
        if not isinstance(item,dict) or set(item)!={"mask","roi"}:raise ValueError("Explicit mask and evaluated ROI required")
        m=np.asarray(item["mask"]);roi=item["roi"]
        if m.ndim!=3 or min(m.shape)<3 or m.size>MAX_GRID or not np.all((m==0)|(m==1)) or not m.any():
            raise ValueError("Nonempty bounded binary mask required")
        if shape is None:shape=m.shape
        if shape!=m.shape or not isinstance(roi,(tuple,list)) or len(roi)!=6 or any(type(x) is not int for x in roi) or any(not 0<=roi[2*i]<roi[2*i+1]<=shape[i] for i in range(3)):
            raise ValueError("Invalid common grid or evaluated ROI")
        sl=tuple(slice(roi[i],roi[i+1]) for i in (0,2,4))
        m=m.astype(bool);n=int(m.sum())
        if int(m[sl].sum())!=n:raise ValueError("Foreground outside declared evaluated ROI")
        coords=np.argwhere(m);ras=coords@a[:3,:3].T+a[:3,3]
        data[name]=(m,list(roi))
        rows[name]={"roi":list(roi),"foreground_voxels":n,"volume_ml":n*voxel_ml,
            "centroid_RAS_mm":ras.mean(axis=0).tolist(),"foreground_center_bounds_RAS_mm":[ras.min(axis=0).tolist(),ras.max(axis=0).tolist()],
            "touches_roi_boundary":any(bool(np.take(m[sl],k,axis=i).any()) for i in range(3) for k in (0,-1)),
            "components_6":int(ndi.label(m,structure=ndi.generate_binary_structure(3,1))[1])}
    pairs=[]
    for left,right in itertools.combinations(sorted(data),2):
        m,r=data[left];n,t=data[right]
        lo=[max(r[2*i],t[2*i]) for i in range(3)];hi=[min(r[2*i+1],t[2*i+1]) for i in range(3)]
        policy="expected_disjoint_review" if {left,right}<=LOBES or {left,right}=={"pulmonary_artery","pulmonary_vein"} else "descriptive"
        containment="lung" in (left,right) and bool({left,right}&LOBES)
        result={"structures":[left,right],"policy":"lobe_within_lung_review" if containment else policy,
           "common_evaluated_voxels":0,"intersection_ml":None,"center_distance_min_mm":None,
           "left_foreground_coverage":None,"right_foreground_coverage":None,"dice_common_roi":None,
           "lobe_outside_lung_ml":None,"review":"NO_COMMON_ROI"}
        if any(i>=j for i,j in zip(lo,hi)):pairs.append(result);continue
        sl=tuple(slice(i,j) for i,j in zip(lo,hi));x=m[sl];y=n[sl]
        nx=int(x.sum());ny=int(y.sum());overlap=int(np.count_nonzero(x&y))
        result.update(common_evaluated_voxels=int(x.size),intersection_ml=overlap*voxel_ml,
           left_foreground_coverage=nx/rows[left]["foreground_voxels"],right_foreground_coverage=ny/rows[right]["foreground_voxels"],
           dice_common_roi=2*overlap/(nx+ny) if nx+ny else None,review="PENDING")
        if nx and ny:
            result["center_distance_min_mm"]=float(ndi.distance_transform_edt(~y,sampling=s)[x].min())
        if policy=="expected_disjoint_review" and overlap:result["review"]="OVERLAP_REVIEW_REQUIRED"
        if containment:
            outside=int(np.count_nonzero(y&~x if left=="lung" else x&~y))
            result["lobe_outside_lung_ml"]=outside*voxel_ml
            if outside:result["review"]="CONTAINMENT_REVIEW_REQUIRED"
        pairs.append(result)
    return {"schema":"pulmo.thoracic-geometry/1","structure_metrics":rows,"pairwise_geometry":pairs,
       "missing_supported_structures":[name for name in KINDS if name not in data],
       "distance_convention":"minimum foreground voxel-center distance within common evaluated ROI; not surface clearance",
       "coverage_convention":"outside declared ROI unassessed; no automatic repair or inferred missing anatomy",
       "review":"PENDING","clinical_navigation_allowed":False}
