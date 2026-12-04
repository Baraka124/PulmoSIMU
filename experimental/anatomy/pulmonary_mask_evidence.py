"""R4.2: bounded native-grid lung-field candidate and independent airway mask QC.

No clinical segmentation claim, no threshold airway fallback, no resampling.
The low attenuation candidate intentionally omits dense disease and can include
non-pulmonary gas; anatomical review is always required.
"""
import json
from pathlib import Path
import hashlib
import numpy as np
from scipy import ndimage as ndi

MAX_VOXELS = 60_000_000
LOW_HU = -400.0
MIN_COMPONENT_ML = 15.0
RELATIVE_COMPONENT = 0.10
SCHEMA = "pulmo.pulmonary-mask-evidence/1"

def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()

def grid(data, affine):
    a = np.asarray(affine, dtype=float)
    if len(data.shape)!=3 or min(data.shape)<3 or np.prod(data.shape)>MAX_VOXELS:
        raise ValueError("Native-grid segmentation budget")
    if a.shape!=(4,4) or not np.isfinite(a).all() or not np.allclose(a[3],[0,0,0,1],rtol=0,atol=1e-8):
        raise ValueError("Invalid affine")
    spacing=np.linalg.norm(a[:3,:3],axis=0)
    if np.any(spacing<.001) or np.any(spacing>100):
        raise ValueError("Invalid spacing")
    direction=a[:3,:3]/spacing
    if not np.allclose(direction.T@direction,np.eye(3),rtol=0,atol=1e-5):
        raise ValueError("Non-orthogonal grid")
    axis=int(np.argmax(np.abs(direction[2])))
    if abs(direction[2,axis])<.90:
        raise ValueError("Acquisition too oblique for axial candidate")
    return axis, abs(float(np.linalg.det(a[:3,:3])))/1000

def components(mask):
    labels,n=ndi.label(mask,structure=ndi.generate_binary_structure(3,1))
    counts=np.bincount(labels.ravel(),minlength=n+1)
    counts[0]=0
    return labels,counts

def mask_stats(mask, data, affine, ml):
    count=int(np.count_nonzero(mask))
    labels,counts=components(mask)
    del labels
    stats={"foreground_voxels":count,"volume_ml":count*ml,
           "components_6_connected":int(np.count_nonzero(counts)),
           "largest_component_fraction":float(counts.max()/count) if count else None,
           "boundary_faces":[],"bounds_ijk":None,"hu":None}
    if not count:return stats
    bounds=[]
    for axis in range(3):
        occupied=np.flatnonzero(np.any(mask,axis=tuple(i for i in range(3) if i!=axis)))
        lo,hi=int(occupied[0]),int(occupied[-1])+1
        bounds.append([lo,hi])
        if lo==0:stats["boundary_faces"].append(f"{axis}:min")
        if hi==mask.shape[axis]:stats["boundary_faces"].append(f"{axis}:max")
    stats["bounds_ijk"]=bounds
    # Streaming native slices; no full foreground-value copy.
    minhu=float("inf");maxhu=float("-inf");total=0.;above=0
    for k in range(mask.shape[2]):
        m=mask[:,:,k].astype(bool,copy=False)
        if not m.any():continue
        v=np.asarray(data[:,:,k],dtype=np.float32)[m]
        if not np.isfinite(v).all():raise ValueError("Nonfinite intensities")
        minhu=min(minhu,float(v.min()));maxhu=max(maxhu,float(v.max()))
        total+=float(v.sum(dtype=np.float64));above+=int(np.count_nonzero(v>LOW_HU))
    stats["hu"]={"min":minhu,"max":maxhu,"mean":total/count,"fraction_above_minus_400":above/count}
    return stats

def assess(data, affine, airway=None):
    """Return candidate uint8 (native grid), QC dict; airway is optional binary provider mask."""
    axial,ml=grid(data,affine)
    if airway is not None:
        if airway.shape!=data.shape or not np.all((airway==0)|(airway==1)):
            raise ValueError("Airway must be binary on the same grid")
    candidate=np.zeros(data.shape,dtype=bool)
    # Exclude external air by face-connected 2D hole filling on each axial
    # acquisition plane. Keep only low attenuation voxels; do not fill vessels.
    for k in range(data.shape[axial]):
        sl=[slice(None)]*3;sl[axial]=k;sl=tuple(sl)
        v=np.asarray(data[sl],dtype=np.float32)
        if not np.isfinite(v).all():raise ValueError("Nonfinite intensities")
        low=v<=LOW_HU
        candidate[sl]=low & ndi.binary_fill_holes(~low,structure=ndi.generate_binary_structure(2,1))
    labels,counts=components(candidate)
    order=np.argsort(counts)[::-1]
    largest=int(counts.max()); selected=[]
    for index in order[:2]:
        n=int(counts[index])
        if index and n*ml>=MIN_COMPONENT_ML and n>=RELATIVE_COMPONENT*largest:
            selected.append(int(index))
    # Keep only explicitly selected components without changing native voxels.
    candidate.fill(False)
    for index in selected:candidate |= labels==index
    del labels
    lung=mask_stats(candidate,data,affine,ml)
    lung["selected_component_count"]=len(selected)
    lung["discarded_low_attenuation_voxels"]=int(counts.sum())-lung["foreground_voxels"]
    lung["state"]="CANDIDATE_REVIEW_PENDING" if selected else "NO_CANDIDATE"
    flags=["NOT_ANATOMICAL_LUNG_SEGMENTATION","DENSE_DISEASE_MAY_BE_EXCLUDED","NONPULMONARY_GAS_MAY_BE_INCLUDED"]
    if len(selected)!=2:flags.append("BILATERAL_COMPONENTS_NOT_ESTABLISHED")
    if lung["boundary_faces"]:flags.append("LUNG_CANDIDATE_TOUCHES_VOLUME_BOUNDARY")
    if not selected:flags.append("NO_LUNG_CANDIDATE")
    report={"schema":SCHEMA,"source_shape":list(data.shape),"voxel_to_ras_mm":np.asarray(affine).tolist(),
            "voxel_volume_ml":ml,"axial_axis":axial,"resampling":False,
            "algorithm":{"name":"enclosed-low-attenuation-components","version":"1",
                         "threshold_hu":LOW_HU,"min_component_ml":MIN_COMPONENT_ML,
                         "min_relative_component":RELATIVE_COMPONENT,"max_components":2},
            "lung_field_candidate":lung,"airway":{"state":"NOT_PROVIDED"},"review_flags":flags,
            "review":"PENDING","clinical_validation":False,"clinical_navigation_allowed":False}
    if airway is not None:
        a=mask_stats(airway,data,affine,ml)
        n=a["foreground_voxels"]
        overlap=int(np.count_nonzero(candidate & airway.astype(bool,copy=False)))
        a.update(state="PROVIDER_MASK_REVIEW_PENDING" if n else "EMPTY_MASK",
                 overlap_with_lung_candidate_voxels=overlap,
                 fraction_inside_lung_candidate=overlap/n if n else None)
        report["airway"]=a
        if a["components_6_connected"]>1:flags.append("AIRWAY_MASK_DISCONNECTED")
        if a["boundary_faces"]:flags.append("AIRWAY_MASK_TOUCHES_VOLUME_BOUNDARY")
        if not n:flags.append("EMPTY_AIRWAY_MASK")
        if n and a["hu"]["fraction_above_minus_400"]>0.10:flags.append("AIRWAY_HIGH_ATTENUATION_REVIEW")
    return candidate.astype(np.uint8),report

def publish(ct_path, airway_path, out):
    """Persist an exact candidate and report in an already staged anatomy package."""
    import nibabel as nib
    from study_worker import validate_ct
    from segmentation_pipeline import load_source
    ct_path,airway_path,out=map(Path,(ct_path,airway_path,out))
    ct=validate_ct(ct_path)
    before=digest(ct_path); airway_hash=digest(airway_path)
    airway,affine=load_source(ct_path,airway_path)
    im=nib.load(str(airway_path));s,sc=im.get_sform(coded=True);q,qc=im.get_qform(coded=True)
    if sc<=0 or not np.allclose(s,affine,atol=1e-4,rtol=0) or (qc and not np.allclose(q,s,atol=1e-4,rtol=0)):
        raise ValueError("Airway frame mismatch")
    candidate,report=assess(ct.dataobj,affine,airway)
    out.mkdir()
    report.update(ct_sha256=before,airway_mask_sha256=airway_hash,lung_candidate_asset=None)
    if candidate.any():
        p=out/"lung-field-candidate.nii.gz"
        image=nib.Nifti1Image(candidate,affine)
        image.header.set_xyzt_units("mm");image.set_sform(affine,code=1);image.set_qform(None,code=0)
        nib.save(image,str(p))
        report["lung_candidate_asset"]={"name":p.name,"sha256":digest(p),"bytes":p.stat().st_size}
    if digest(ct_path)!=before or digest(airway_path)!=airway_hash:raise ValueError("Segmentation source changed")
    (out/"quality.json").write_text(json.dumps(report,allow_nan=False,indent=2)+"\n")
    return report
