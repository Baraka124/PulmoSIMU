"""R4.2B: source-bound whole-lung labels from TotalSegmentator total-fast.

Pure label extraction and agreement metrics; no clinical accuracy claim.
The provider's 3 mm inference is restored to the original CT grid by the
provider. Our publication does not interpolate or repair its labels.
"""
import base64
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np

from pulmonary_mask_evidence import grid,mask_stats,MAX_VOXELS

PROVIDER_LABELS={10:"lung_upper_lobe_left",11:"lung_lower_lobe_left",12:"lung_upper_lobe_right",13:"lung_middle_lobe_right",14:"lung_lower_lobe_right"}
LOBES={1:"LUL",2:"LLL",3:"RUL",4:"RML",5:"RLL"}
MODEL={"provider":"TotalSegmentator","version":"2.13.0","task":"total","dataset_id":297,"inference_resolution_mm":3.0}
SCHEMA="pulmo.lung-model-evidence/1"
FILES=("lobes.nii.gz","left-lung.nii.gz","right-lung.nii.gz","whole-lung.nii.gz","overlay.json")

def digest(path):
    with Path(path).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def extract_labels(data,shape):
    if tuple(data.shape)!=tuple(shape) or len(shape)!=3 or np.prod(shape)>MAX_VOXELS:
        raise ValueError("Provider grid or budget mismatch")
    out=np.zeros(shape,dtype=np.uint8)
    for k in range(shape[2]):
        a=np.asarray(data[:,:,k])
        if not np.isfinite(a).all() or np.any(a<0) or np.any(a>255) or not np.all(a==np.floor(a)):
            raise ValueError("Invalid provider labels")
        for i in PROVIDER_LABELS:
            out[:,:,k][a==i]=i-9
    return out

def save_native(data,affine,path):
    import nibabel as nib
    im=nib.Nifti1Image(data.astype(np.uint8,copy=False),affine)
    im.header.set_xyzt_units("mm");im.set_sform(affine,code=1);im.set_qform(None,code=0)
    nib.save(im,str(path))

def provider_output(seg,ct_path,out):
    """Called in separately isolated model environment; discard all non-lung labels."""
    import nibabel as nib
    ct=nib.load(str(ct_path))
    if tuple(seg.shape)!=tuple(ct.shape) or not np.allclose(seg.affine,ct.affine,rtol=0,atol=1e-4):
        raise ValueError("Provider output not on source grid")
    a,code=ct.get_sform(coded=True)
    if code<=0 or ct.header.get_xyzt_units()[0]!="mm" or not np.allclose(a,ct.affine,atol=1e-4,rtol=0):
        raise ValueError("Source requires coded mm sform")
    grid(ct.dataobj,a)
    save_native(extract_labels(seg.dataobj,ct.shape),a,out)

def centroid_x(mask,a):
    count=int(np.count_nonzero(mask))
    if not count:return None
    center=[]
    for ax in range(3):
        sums=mask.sum(axis=tuple(i for i in range(3) if i!=ax),dtype=np.int64)
        center.append(float(np.dot(sums,np.arange(len(sums),dtype=np.float64))/count))
    return float((a@np.array([*center,1.]))[0])

def native_profile(data, labels, affine, axis, ml):
    """Exact label occupancy and source HU inventory by native plane.

    Bins are descriptive, not disease classification. No interpolation.
    """
    if axis not in (0,1,2) or labels.shape!=data.shape:
        raise ValueError("Invalid profile grid")
    counts=np.zeros((labels.shape[axis],6),dtype=np.int64)
    hu_count=np.zeros((6,4),dtype=np.int64)
    hu_sum=np.zeros(6,dtype=np.float64)
    area=ml*1000/np.linalg.norm(np.asarray(affine)[:3,axis])
    for k in range(labels.shape[axis]):
        sl=[slice(None)]*3;sl[axis]=k;sl=tuple(sl)
        lab=np.asarray(labels[sl]);mask=lab>0
        if not mask.any():continue
        values=np.asarray(data[sl],dtype=np.float32)[mask]
        ids=lab[mask]
        if not np.isfinite(values).all():raise ValueError("Nonfinite profile intensities")
        counts[k]=np.bincount(ids,minlength=6)
        hu_sum+=np.bincount(ids,weights=values,minlength=6)
        bins=np.searchsorted([-950,-700,-400],values,side="right")
        hu_count+=np.bincount(ids.astype(np.int64)*4+bins,minlength=24).reshape(6,4)
    totals=counts.sum(axis=0)
    return {"schema":"pulmo.native-lobar-profile/1","axis":axis,
            "slice_spacing_mm":float(np.linalg.norm(np.asarray(affine)[:3,axis])),
            "voxel_face_area_mm2":float(area),"hu_bin_edges":[-950,-700,-400],
            "label_order":list(LOBES.values()),"slice_voxels":counts[:,1:].tolist(),
            "lobes":{name:{"hu_bin_voxels":hu_count[i].tolist(),
                           "mean_hu":float(hu_sum[i]/totals[i]) if totals[i] else None}
                     for i,name in LOBES.items()}}

def assess(data,affine,labels,candidate=None):
    axial,ml=grid(data,affine)
    if labels.shape!=data.shape or not np.all(np.isin(labels,[0,1,2,3,4,5])):
        raise ValueError("Invalid lung-only labels")
    left=(labels==1)|(labels==2);right=labels>=3;whole=labels>0
    if candidate is not None and (candidate.shape!=labels.shape or not np.all((candidate==0)|(candidate==1))):
        raise ValueError("Invalid candidate")
    sides={}
    for name,m in (("left",left),("right",right),("whole",whole)):
        s=mask_stats(m,data,affine,ml)
        s["centroid_ras_x_mm"]=centroid_x(m,np.asarray(affine))
        sides[name]=s
    flags=["MODEL_3MM_RESOLUTION","ANATOMICAL_REVIEW_REQUIRED"]
    for name in ("left","right","whole"):
        if sides[name]["boundary_faces"]:flags.append(name.upper()+"_MASK_TOUCHES_VOLUME_BOUNDARY")
    lobe_counts={name:int(np.count_nonzero(labels==i)) for i,name in LOBES.items()}
    for name,n in lobe_counts.items():
        if not n:flags.append("EMPTY_"+name)
    lx=sides["left"]["centroid_ras_x_mm"];rx=sides["right"]["centroid_ras_x_mm"]
    if lx is None or rx is None:flags.append("BILATERAL_LABELS_INCOMPLETE")
    elif lx>=rx:flags.append("LATERALITY_CENTROID_ORDER_REVIEW")
    compare={"state":"CANDIDATE_UNAVAILABLE"}
    if candidate is not None:
        c=int(np.count_nonzero(candidate));m=sides["whole"]["foreground_voxels"]
        overlap=int(np.count_nonzero(whole & candidate.astype(bool,copy=False)))
        compare={"state":"DESCRIPTIVE_AGREEMENT","candidate_voxels":c,"model_voxels":m,"intersection_voxels":overlap,
                 "model_only_voxels":m-overlap,"candidate_only_voxels":c-overlap,
                 "dice_agreement":2*overlap/(m+c) if m+c else None,
                 "candidate_covered_fraction":overlap/c if c else None,
                 "model_covered_fraction":overlap/m if m else None}
    state="NO_MODEL_LABELS" if not sides["whole"]["foreground_voxels"] else "INCOMPLETE_LABELS_REVIEW" if not all(lobe_counts.values()) else "MODEL_LABELS_REVIEW_PENDING"
    report={"schema":SCHEMA,"model":MODEL,"state":state,"review":"PENDING","clinical_validation":False,"clinical_navigation_allowed":False,
            "source_shape":list(labels.shape),"voxel_to_ras_mm":np.asarray(affine).tolist(),"voxel_volume_ml":ml,
            "provider_restored_to_source_grid":True,"publication_resampling":False,
            "sides":sides,"lobes":{name:{"voxels":n,"volume_ml":n*ml} for name,n in lobe_counts.items()},
            "comparison":compare,"review_flags":flags,
            "native_profile":native_profile(data,labels,affine,axial,ml)}
    return (left,right,whole),report,axial

def overlay(data,labels,axis,ct_sha,label_sha):
    """At most five bounded native-plane previews; nearest index display sampling only."""
    occupied=np.flatnonzero(np.any(labels,axis=tuple(i for i in range(3) if i!=axis)))
    if not occupied.size:occupied=np.arange(labels.shape[axis])
    indices=np.unique(np.rint(np.linspace(0,len(occupied)-1,min(5,len(occupied)))).astype(int))
    frames=[]
    remaining=[i for i in range(3) if i!=axis]
    rows=np.linspace(0,labels.shape[remaining[0]]-1,min(256,labels.shape[remaining[0]])).round().astype(int)
    cols=np.linspace(0,labels.shape[remaining[1]]-1,min(256,labels.shape[remaining[1]])).round().astype(int)
    for k in occupied[indices]:
        sl=[slice(None)]*3;sl[axis]=int(k);sl=tuple(sl)
        v=np.asarray(data[sl],dtype=np.float32)
        if not np.isfinite(v).all():raise ValueError("Nonfinite preview")
        gray=np.rint(np.clip((v[np.ix_(rows,cols)]+1000)/1400,0,1)*255).astype(np.uint8)
        lab=np.asarray(labels[sl][np.ix_(rows,cols)],dtype=np.uint8)
        frames.append({"index":int(k),"gray":base64.b64encode(gray.tobytes()).decode(),"labels":base64.b64encode(lab.tobytes()).decode()})
    return {"schema":"pulmo.lung-model-overlay/1","ct_sha256":ct_sha,"label_sha256":label_sha,
            "axis":axis,"plane_axes":remaining,"shape":[len(rows),len(cols)],"source_plane_shape":[labels.shape[i] for i in remaining],
            "window_hu":[-1000,400],"display_only":True,"frames":frames}

def publish(ct_path,labels_path,candidate_path,output,manifest_sha):
    import nibabel as nib
    from study_worker import validate_ct
    from segmentation_pipeline import load_source
    ct_path,labels_path,output=map(Path,(ct_path,labels_path,output))
    if len(manifest_sha)!=64 or any(c not in "0123456789abcdef" for c in manifest_sha):raise ValueError("Missing manifest identity")
    ct=validate_ct(ct_path);a=ct.affine
    grid(ct.dataobj,a)
    before=digest(ct_path);lab_hash=digest(labels_path)
    im=nib.load(str(labels_path));s,sc=im.get_sform(coded=True);q,qc=im.get_qform(coded=True)
    if im.shape!=ct.shape or sc<=0 or im.header.get_xyzt_units()[0]!="mm" or not np.allclose(a,s,rtol=0,atol=1e-4) or (qc and not np.allclose(q,s,atol=1e-4,rtol=0)):
        raise ValueError("Model labels not aligned")
    labels=np.asarray(im.dataobj)
    if labels.dtype!=np.uint8:raise ValueError("Expected uint8 label map")
    candidate=None;c_hash=None
    if candidate_path is not None:
        c_hash=digest(candidate_path);candidate,ca=load_source(ct_path,candidate_path)
        if not np.allclose(ca,a,rtol=0,atol=1e-4):raise ValueError("Candidate frame mismatch")
    masks,report,axis=assess(ct.dataobj,a,labels,candidate)
    output.mkdir()
    shutil.copyfile(labels_path,output/FILES[0])
    for name,m in zip(FILES[1:4],masks):save_native(m,a,output/name)
    (output/FILES[4]).write_text(json.dumps(overlay(ct.dataobj,labels,axis,before,lab_hash),allow_nan=False,separators=(",",":")))
    report.update(ct_sha256=before,model_manifest_sha256=manifest_sha,model_label_sha256=lab_hash,
                  candidate_sha256=c_hash,assets={n:{"sha256":digest(output/n),"bytes":(output/n).stat().st_size} for n in FILES})
    if digest(ct_path)!=before or digest(labels_path)!=lab_hash or (candidate_path is not None and digest(candidate_path)!=c_hash):
        raise ValueError("Lung evidence source changed")
    (output/"quality.json").write_text(json.dumps(report,allow_nan=False,indent=2)+"\n")
    return report

def main():
    import resource,sys,os
    resource.setrlimit(resource.RLIMIT_AS,(4*1024**3,4*1024**3))
    resource.setrlimit(resource.RLIMIT_FSIZE,(128*1024**2,128*1024**2))
    resource.setrlimit(resource.RLIMIT_CPU,(240,245));resource.setrlimit(resource.RLIMIT_CORE,(0,0));os.umask(0o077)
    ct,labels,candidate,out,manifest=sys.argv[1:]
    publish(ct,labels,None if candidate=="-" else candidate,out,manifest)

if __name__=="__main__":main()

