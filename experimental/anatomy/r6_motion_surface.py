"""Bounded five-lobe display derivation from immutable native labels.

Motion and all numerical mechanics remain defined on native voxel centers.
The GLB is an independently extracted, smoothed display candidate, not an
anatomical measurement, a registration, or a replacement for atlas surfaces.
"""
import json
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from atlas_territories import grid,validate_labels,LOBES
from atlas_mesh import frame,glb
from regional_twin import sha

MAX_FACES=300_000
MAX_VOLUME_ERROR=.20

def extract(mask,a,s):
    from skimage.measure import marching_cubes
    box=ndi.find_objects(mask.astype(np.uint8),max_label=1)[0]
    if box is None:raise ValueError("Missing source lobe")
    pad=np.ceil(4*2.2/s).astype(int)+2
    start=np.array([v.start for v in box],dtype=float)-pad
    field=np.pad(mask[box].astype(np.float32),[(int(n),int(n)) for n in pad])
    source_mm3=float(mask.sum()*abs(np.linalg.det(a[:3,:3])))
    # Candidate physical grids; prefer finely sampled, mild anti-aliasing.
    # Preserve the source array and never inflate a missing label.
    for spacing,sigma in [(1.15,1.8),(1.5,1.8),(2.,2.2),(2.8,2.2),(1.4,.85),(2.,1.),(0.,0.)]:
        work=ndi.gaussian_filter(field,sigma/s,mode="constant") if sigma else field
        if spacing:
            shape=np.maximum(3,np.ceil((np.array(field.shape)-1)*s/spacing).astype(int)+1)
            if np.prod(shape)>60_000_000:continue
            work=ndi.zoom(work,shape/np.array(field.shape),order=3,mode="constant",prefilter=True)
        if work.max()<=.5:continue
        try:p,f,_,_=marching_cubes(work,.5,allow_degenerate=False,method="lewiner")
        except (ValueError,RuntimeError):continue
        if not 0<len(f)<=MAX_FACES:continue
        # The padding remains outside the original source crop; no unbounded
        # extrapolation. scipy zoom (grid_mode=False) matches endpoint centers.
        step=(np.array(field.shape)-1)/(np.array(work.shape)-1)
        p=p.astype(float)*step+start
        p=p@a[:3,:3].T+a[:3,3];f=f.astype(np.int32)
        tri=p[f]-p.mean(axis=0);volume=float(np.einsum("ij,ij->i",tri[:,0],np.cross(tri[:,1],tri[:,2])).sum()/6)
        if volume<0: f=f[:,[0,2,1]];volume=-volume
        err=(volume-source_mm3)/source_mm3
        if not np.isfinite(volume) or volume<=0 or abs(err)>MAX_VOLUME_ERROR:continue
        # No open or non-manifold edge accepted, even for display.
        edges=np.sort(np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1)
        _,multiplicity=np.unique(edges,axis=0,return_counts=True)
        if not np.all(multiplicity==2):continue
        return p,f,{"source_voxels":int(mask.sum()),"source_volume_mm3":source_mm3,"display_volume_mm3":volume,
                    "volume_difference_fraction":err,"display_triangles":len(f),"display_vertices":len(p),
                    "filter_sigma_mm":sigma,"interpolation":"CUBIC" if spacing else "NATIVE","sampling_spacing_mm":(s*step).tolist(),"closed_edges":True,
                    "source_boundary_contact":any(v.start==0 or v.stop==mask.shape[i] for i,v in enumerate(box)),
                    "self_intersections_assessed":False}
    raise ValueError("Bounded five-lobe display derivation failed volume or topology guard")

def build(labels,affine,out,ct,mask_sha):
    a,s=grid(labels.shape,affine);validate_labels(labels)
    out=Path(out);transform=frame(labels.shape,a);layers=[];quality={}
    for i,name in LOBES.items():
        p,f,q=extract(labels==i,a,s);layers.append((name,p,f));quality[name]=q
    mesh=out/"motion-display.glb";mesh.write_bytes(glb(layers,transform))
    report={"schema":"pulmo.motion-display/1","ct_sha256":ct,"lobes_mask_sha256":mask_sha,
            "display_sha256":sha(mesh),"display_only":True,"clinical_navigation_allowed":False,"review":"PENDING",
            "model_from_ras_mm":transform.tolist(),"ras_from_model":np.linalg.inv(transform).tolist(),
            "layers":quality,"triangles":sum(q["display_triangles"] for q in quality.values()),
            "limitations":["Independent physically smoothed, cubic-resampled (or native fallback) 0.5 iso-surfaces of verified lobar masks; volume difference and closed-edge checks are technical display guards only.",
                           "Gaps or intersections at lobar interfaces, acquisition caps, and segmentation errors may remain. No actual breathing scan or tissue mechanics."]}
    path=out/"motion-display-quality.json";path.write_text(json.dumps(report,allow_nan=False,separators=(",",":"))+"\n")
    return {f.name:{"sha256":sha(f),"bytes":f.stat().st_size} for f in (mesh,path)}
