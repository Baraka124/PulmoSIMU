"""Bounded five-lobe display derivation from immutable native labels.

Motion and all numerical mechanics remain defined on native voxel centers.
The GLB is a shared-partition or explicitly audited fallback display candidate, not an
anatomical measurement, a registration, or a replacement for atlas surfaces.
"""
import json
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from atlas_territories import grid,validate_labels,LOBES
from atlas_mesh import frame,glb
from regional_twin import sha

MAX_FACES=300_000
MAX_VOLUME_ERROR=.20
MAX_SHARED_POINTS=9_000_000
MAX_NATIVE_CROP=60_000_000
MAX_FAIR_SHIFT_MM=.85
PROFILE="AR07/1"
FIDELITY_SAMPLES=24000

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

def native_contacts(labels,s):
    """Count source/display-grid shared voxel faces. Not observed fissures."""
    counts=np.zeros((36,3),dtype=np.int64)
    for axis in range(3):
        left=[slice(None)]*3;right=left.copy();left[axis]=slice(None,-1);right[axis]=slice(1,None)
        u,v=labels[tuple(left)],labels[tuple(right)]
        valid=(u!=v)&(u!=0)&(v!=0)
        x,y=u[valid],v[valid]
        counts[:,axis]=np.bincount(np.minimum(x,y)*6+np.maximum(x,y),minlength=36)
    return {f"{LOBES[i]}:{LOBES[j]}":{"faces":counts[i*6+j].tolist(),"area_mm2":float(counts[i*6+j]@(np.prod(s)/s))}
            for i in LOBES for j in LOBES if i<j}

def source_audit(labels,a,s):
    boxes=ndi.find_objects(labels,max_label=5);quality={};samples={}
    for i,name in LOBES.items():
        box=boxes[i-1]
        if box is None:raise ValueError("Missing source lobe")
        mask=labels[box]==i;origin=np.array([v.start for v in box]);n=int(mask.sum())
        cc,nc=ndi.label(mask);sizes=np.bincount(cc.ravel())[1:];del cc
        faces={}
        for axis,v in enumerate(box):
            for side,index in (("min",0),("max",-1)):
                if (v.start==0 if side=="min" else v.stop==labels.shape[axis]):
                    faces[f"{axis}:{side}"]=int(np.count_nonzero(np.take(mask,index,axis=axis)))
        # Changes in occupied cross-section along each acquired index axis.
        deltas=[]
        for axis in range(3):
            area=mask.sum(axis=tuple(k for k in range(3) if k!=axis),dtype=np.int64)*np.prod(s)/s[axis]
            deltas.append(float(np.percentile(np.abs(np.diff(area)),95)) if len(area)>1 else 0.)
        boundary=mask&~ndi.binary_erosion(mask,border_value=0)
        ids=np.flatnonzero(boundary.ravel());ids=ids[::max(1,int(np.ceil(len(ids)/12000)))]
        points=np.column_stack(np.unravel_index(ids,mask.shape))+origin
        samples[name]=points@a[:3,:3].T+a[:3,3]
        quality[name]={"source_voxels":n,"component_count_6":int(nc),
            "largest_component_fraction":float(sizes.max()/n),"acquisition_face_voxels":faces,
            "source_boundary_contact":bool(faces),"slice_area_step_p95_mm2":deltas,
            "source_boundary_sample_count":int(len(ids))}
    return quality,samples

def native_face_samples(labels,a,s):
    """Deterministic physical-area samples on exposed native voxel faces.
    Includes inter-lobe interfaces and truncated acquisition faces, not CT intensity boundaries.
    """
    boxes=ndi.find_objects(labels,max_label=5);out={}
    for i,name in LOBES.items():
        box=boxes[i-1];mask=np.pad(labels[box]==i,1)
        origin=np.array([v.start for v in box])-1
        face_area=[];counts=[];directions=[]
        for axis in range(3):
            for side in (-1,1):
                other=np.roll(mask,-side,axis=axis)
                directions.append((axis,side));counts.append(int(np.count_nonzero(mask&~other)))
                face_area.append(float(np.prod(s)/s[axis]))
        area=np.array(counts)*face_area;total=float(area.sum())
        rng=np.random.default_rng(202607+i);slots=np.searchsorted(np.cumsum(area),(np.arange(FIDELITY_SAMPLES)+.5)*total/FIDELITY_SAMPLES)
        parts=[]
        for j,(axis,side) in enumerate(directions):
            n=int(np.sum(slots==j))
            if not n:continue
            ids=np.flatnonzero(mask&~np.roll(mask,-side,axis=axis))
            # Uniform within each sampled face; replacement makes small masks auditable too.
            ix=ids[np.minimum(len(ids)-1,((np.arange(n)+rng.random(n))*len(ids)/n).astype(int))]
            p=np.column_stack(np.unravel_index(ix,mask.shape)).astype(float)+origin
            jitter=rng.random((n,3))-.5;jitter[:,axis]=side*.5
            parts.append((p+jitter)@a[:3,:3].T+a[:3,3])
        out[name]=(np.concatenate(parts),total)
    return out

def surface_fidelity(p,f,reference,s):
    """Bidirectional nearest-sample distances with physical area sampling.
    The metric is a proxy for mask-to-mesh agreement, not exact Hausdorff or CT accuracy.
    """
    points,source_area=reference;tri=p[f];areas=.5*np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)
    area=float(areas.sum())
    if not np.isfinite(area) or area<=0:raise ValueError("Invalid sampled mesh area")
    rng=np.random.default_rng(202607);n=FIDELITY_SAMPLES
    ids=np.searchsorted(np.cumsum(areas),(np.arange(n)+.5)*area/n)
    ids=np.minimum(ids,len(tri)-1);t=tri[ids];u=np.sqrt(rng.random(n));v=rng.random(n)
    sample=t[:,0]*(1-u[:,None])+t[:,1]*(u*(1-v))[:,None]+t[:,2]*(u*v)[:,None]
    threshold=float(np.linalg.norm(s))
    def stats(x):
        return {"rms_mm":float(np.sqrt(np.mean(x*x))),"median_mm":float(np.median(x)),"p95_mm":float(np.percentile(x,95)),
                "sample_max_mm":float(x.max()),"within_voxel_diagonal_fraction":float(np.mean(x<=threshold))}
    forward=stats(cKDTree(points).query(sample)[0]);reverse=stats(cKDTree(sample).query(points)[0])
    limit=max(4.,2*threshold)
    return {"method":"BIDIRECTIONAL_AREA_SAMPLED_NEAREST_POINT/1","samples_per_direction":n,"source_face_area_mm2":source_area,"display_area_mm2":area,
            "voxel_diagonal_mm":threshold,"candidate_p95_limit_mm":limit,"display_to_source":forward,"source_to_display":reverse,
            "state":"WITHIN_DESCRIPTIVE_GUARD" if max(forward["p95_mm"],reverse["p95_mm"])<=limit else "REVIEW_REQUIRED"}

def fidelity_allows_fairing(before,after):
    # Bound degradation from the unfaired common-grid candidate in both directions.
    return all(after[k][m]<=before[k][m]+.15 for k in ("display_to_source","source_to_display") for m in ("p95_mm","rms_mm"))

def closed_edges(f):
    edges=np.sort(np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1)
    _,multiplicity=np.unique(edges,axis=0,return_counts=True)
    return bool(np.all(multiplicity==2))

def volume(p,f):
    tri=p[f]-p.mean(axis=0)
    return float(np.einsum("ij,ij->i",tri[:,0],np.cross(tri[:,1],tri[:,2])).sum()/6)

def fair_surface(p,f,pinned,source_mm3):
    """Feature-aware bounded Taubin pass on exterior vertices only.
    Ownership seams and acquisition caps are pinned; no connectivity changes.
    Reject triangle inversions, excessive drift, or non-improvement.
    """
    pairs=np.unique(np.sort(np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1),axis=0)
    rows=np.r_[pairs[:,0],pairs[:,1]];cols=np.r_[pairs[:,1],pairs[:,0]]
    deg=np.bincount(rows,minlength=len(p))
    if np.any(deg==0):raise ValueError("Unconnected display vertex")
    adj=csr_matrix((1./deg[rows],(rows,cols)),shape=(len(p),len(p)))
    tri=p[f];original_cross=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);norm=np.zeros_like(p)
    for i in range(3):np.add.at(norm,f[:,i],original_cross)
    length=np.linalg.norm(norm,axis=1)
    if np.any(length<=1e-12):raise ValueError("Undefined surface normal")
    norm/=length[:,None]
    curvature=np.clip(1.-np.sum(norm*(adj@norm),axis=1),0.,2.)
    weights=np.clip((.30-curvature)/.25,0.,1.);weights[pinned]=0.
    free=weights>0
    def rough(q):
        return float(np.sqrt(np.mean(np.sum(((adj@q)-q)[free]**2,axis=1)))) if np.any(free) else 0.
    before=rough(p);q=p.copy()
    for _ in range(3):
        for factor in (.36,-.37):
            q+=factor*weights[:,None]*((adj@q)-q)
            displacement=q-p;distance=np.linalg.norm(displacement,axis=1)
            q=p+displacement*np.minimum(1,MAX_FAIR_SHIFT_MM/np.maximum(distance,1e-12))[:,None]
    t=q[f];cross=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])
    shift=float(np.max(np.linalg.norm(q-p,axis=1)));after=rough(q)
    valid=np.all(np.linalg.norm(cross,axis=1)>1e-10) and np.all(np.sum(cross*original_cross,axis=1)>0) and abs(volume(q,f)/source_mm3-1)<=MAX_VOLUME_ERROR and after<=before+1e-10
    if not valid:q=p;after=before;shift=0.
    return q,{"state":"APPLIED" if valid and shift>1e-8 else "UNCHANGED_GUARD",
              "pinned_vertices":int(pinned.sum()),"feature_protected_vertices":int((~pinned&~free).sum()),
              "max_shift_mm":shift,"displacement_limit_mm":MAX_FAIR_SHIFT_MM,
              "free_vertex_laplacian_rms_before_mm":before,"free_vertex_laplacian_rms_after_mm":after,
              "triangle_orientation_guard_passed":bool(valid or np.array_equal(q,p))}

def shared_candidate(labels,a,s,source,samples,source_interfaces,spacing,sigma,references):
    """Common physical grid, common envelope, disjoint continuous ownership.
    Five score fields share one zero-level interface wherever two labels meet.
    This checks sample occupancy, not exact continuous triangle intersections.
    """
    from skimage.measure import marching_cubes
    boxes=ndi.find_objects(labels,max_label=5)
    lo=np.min([[v.start for v in box] for box in boxes],axis=0);hi=np.max([[v.stop for v in box] for box in boxes],axis=0)
    pad=np.ceil(4*sigma/s).astype(int)+2
    shape=hi-lo+2*pad
    if np.prod(shape)>MAX_NATIVE_CROP:raise ValueError("Native crop budget")
    start=lo-pad
    native=np.pad(labels[tuple(slice(int(x),int(y)) for x,y in zip(lo,hi))],[(int(n),int(n)) for n in pad])
    dims=np.maximum(3,np.ceil((shape-1)*s/spacing).astype(int)+1)
    if np.prod(dims)>MAX_SHARED_POINTS:raise ValueError("Shared grid budget")
    step=(shape-1)/(dims-1);resampled_s=s*step
    scores=[];envelope=np.full(tuple(dims),-.5,dtype=np.float32)
    top=np.full(tuple(dims),-np.inf,dtype=np.float32);second=top.copy();owner=np.zeros(tuple(dims),dtype=np.uint8)
    for i in LOBES:
        f=ndi.gaussian_filter((native==i).astype(np.float32),sigma/s,mode="constant")
        f=ndi.zoom(f,dims/shape,order=1,mode="constant",prefilter=False)
        envelope+=f
        # Deterministic sub-precision preference breaks exact ownership ties.
        f+=np.float32(i*1e-6);scores.append(f)
        above=f>top;second=np.where(above,top,np.maximum(second,f));top=np.maximum(top,f);owner[above]=i
    del native
    # Never create a display surface outside the native acquisition voxel extent.
    for axis in range(3):
        ix=start[axis]+step[axis]*np.arange(dims[axis]);bound=np.minimum(ix+.5,labels.shape[axis]-.5-ix)*s[axis]/max(sigma,1.)
        broadcast=[1,1,1];broadcast[axis]=len(ix)
        np.minimum(envelope,bound.reshape(broadcast),out=envelope)
    inside=envelope>0;partition=np.where(inside,owner,0).astype(np.uint8)
    interfaces=native_contacts(partition,resampled_s)
    new=[k for k,q in interfaces.items() if q["area_mm2"]>0 and source_interfaces[k]["area_mm2"]==0]
    if new:raise ValueError("New lobar contacts on shared grid")
    occupancy=np.zeros(tuple(dims),dtype=np.uint8);layers=[];quality={}
    for i,name in LOBES.items():
        score=scores[i-1];competitor=np.where(owner==i,second,top)
        margin=score-competitor;field=np.minimum(envelope,margin)
        occupancy+=(field>0)
        try:ijk,f,_,_=marching_cubes(field,0.,allow_degenerate=False,method="lewiner")
        except (ValueError,RuntimeError) as e:raise ValueError("Empty shared surface") from e
        if not 0<len(f)<=MAX_FACES:raise ValueError("Shared face budget")
        native_ijk=ijk*step+start;p=native_ijk@a[:3,:3].T+a[:3,3];f=f.astype(np.int32)
        vol=volume(p,f)
        if vol<0:f=f[:,[0,2,1]];vol=-vol
        source_mm3=source[name]["source_voxels"]*abs(np.linalg.det(a[:3,:3]))
        if vol<=0 or abs(vol/source_mm3-1)>MAX_VOLUME_ERROR or not closed_edges(f):raise ValueError("Shared geometry volume or edge guard")
        # Ownership seam and its transition band stay fixed under exterior fairing.
        seam=ndi.map_coordinates(margin,ijk.T,order=1,mode="nearest")<.22
        cap=np.any((native_ijk+.5)*s<1.5,axis=1)|np.any((np.asarray(labels.shape)-.5-native_ijk)*s<1.5,axis=1)
        original=p;p,smooth=fair_surface(p,f,seam|cap,source_mm3);audit=None
        if references is not None:
            before=surface_fidelity(original,f,references[name],s);audit=surface_fidelity(p,f,references[name],s)
            if not fidelity_allows_fairing(before,audit):
                p=original;audit=dict(before);smooth.update(state="UNCHANGED_FIDELITY_GUARD",max_shift_mm=0.,free_vertex_laplacian_rms_after_mm=smooth["free_vertex_laplacian_rms_before_mm"])
            if audit["state"]!="WITHIN_DESCRIPTIVE_GUARD":raise ValueError("AR07 area-sampled fidelity guard")
            audit["unfaired_candidate"]=before
        vol=volume(p,f);err=vol/source_mm3-1
        # Sampled point-to-boundary-center distances; not triangle Hausdorff distances.
        p_sample=p[::max(1,int(np.ceil(len(p)/12000)))]
        d=cKDTree(samples[name]).query(p_sample,k=1)[0];reverse=cKDTree(p_sample).query(samples[name],k=1)[0]
        p95=float(np.percentile(d,95));reverse95=float(np.percentile(reverse,95))
        # AR07 uses area-uniform physical samples rather than index-strided
        # boundary centers/vertices (sparse on large volumes and biased by ordering).
        # Keep the older proxy for comparison, but do not double-gate new profiles.
        if references is None and (p95>max(4.,1.8*np.linalg.norm(s)) or reverse95>max(5.,2.2*np.linalg.norm(s))):raise ValueError("Source boundary-center fidelity guard")
        layers.append((name,p,f));quality[name]={"source_voxels":source[name]["source_voxels"],"source_volume_mm3":source_mm3,"display_volume_mm3":vol,
          "volume_difference_fraction":err,"display_triangles":len(f),"display_vertices":len(p),"filter_sigma_mm":sigma,
          "interpolation":"LINEAR_COMMON_GRID","sampling_spacing_mm":resampled_s.tolist(),"closed_edges":True,
          "source_boundary_contact":source[name]["source_boundary_contact"],"self_intersections_assessed":False,
          **({"fidelity":audit} if audit is not None else {}),"seam_pinned_vertices":int(seam.sum()),"acquisition_pinned_vertices":int(cap.sum()),"fairing":smooth,
          "display_to_source_boundary_center_p95_mm":p95,"source_boundary_center_to_display_vertex_p95_mm":reverse95}
    overlaps=int(np.count_nonzero(occupancy>1));unassigned=int(np.count_nonzero(inside&(occupancy==0)));outside=int(np.count_nonzero((~inside)&(occupancy>0)))
    if overlaps or unassigned or outside:raise ValueError("Shared sample occupancy guard")
    return layers,quality,{"state":"SHARED_PARTITION","sample_grid_shape":dims.tolist(),"sample_spacing_mm":resampled_s.tolist(),
        "envelope_sigma_mm":sigma,"overlap_samples":overlaps,"unassigned_inside_samples":unassigned,"outside_samples":outside,
        "new_contact_pairs":new,"source_interfaces":source_interfaces,"display_grid_interfaces":interfaces,
        "lost_source_contact_pairs":[k for k,q in source_interfaces.items() if q["area_mm2"]>0 and interfaces[k]["area_mm2"]==0],
        "triangle_intersections_assessed":False}

def build(labels,affine,out,ct,mask_sha,profile=PROFILE):
    if profile not in {PROFILE,"AR01-03/1"}:raise ValueError("Invalid display profile")
    a,s=grid(labels.shape,affine);validate_labels(labels)
    out=Path(out);transform=frame(labels.shape,a)
    source,samples=source_audit(labels,a,s);contacts=native_contacts(labels,s);references=native_face_samples(labels,a,s) if profile==PROFILE else None
    sigma=float(np.clip(.8*max(s),2.3,3.2))
    failures=[];layers=quality=partition=None
    # Prefer gentle physical low-pass filtering, then reduce the strength if
    # source fidelity or contact guards fail. No source label is relabeled.
    for spacing,strength in [(1.15,sigma),(1.5,sigma),(1.8,1.8),(2.2,1.25),(2.6,.8)]:
        try:
            layers,quality,partition=shared_candidate(labels,a,s,source,samples,contacts,spacing,strength,references);break
        except (ValueError,RuntimeError,MemoryError) as e:
            failures.append({"nominal_spacing_mm":spacing,"sigma_mm":strength,"reason":str(e)[:100]})
    if layers is None:
        # Keep prior bounded display behavior available for difficult cases.
        # Explicit fallback — never claim the newer partition guarantees.
        layers=[];quality={}
        for i,name in LOBES.items():
            p,f,q=extract(labels==i,a,s)
            if references is not None:q["fidelity"]=surface_fidelity(p,f,references[name],s)
            layers.append((name,p,f));quality[name]=q
        partition={"state":"LEGACY_FALLBACK","source_interfaces":contacts,"triangle_intersections_assessed":False}
    partition["candidate_failures"]=failures
    mesh=out/"motion-display.glb";mesh.write_bytes(glb(layers,transform))
    report={"schema":"pulmo.motion-display/1","ct_sha256":ct,"lobes_mask_sha256":mask_sha,
            "display_sha256":sha(mesh),"display_only":True,"clinical_navigation_allowed":False,"review":"PENDING",
            "model_from_ras_mm":transform.tolist(),"ras_from_model":np.linalg.inv(transform).tolist(),
            "layers":quality,"triangles":sum(q["display_triangles"] for q in quality.values()),
            "refinement":{"profile":profile,"native_spacing_mm":s.tolist(),"acquisition_anisotropy_ratio":float(max(s)/min(s)),
              "source_shape":list(labels.shape),"source_lobes":source,"partition":partition},
            "limitations":[profile+" common-grid display candidates use physical low-pass smoothing, continuous label ownership and bounded exterior fairing. Legacy fallback is explicitly recorded. Native source and numerical physiology are unchanged.",
                           *(["AR07 uses bidirectional area-weighted nearest-sample distances to the CT-derived label faces, not raw CT intensities or exact triangle distances. Fairing is rejected if P95 or RMS worsens by more than 0.15 mm in either direction. A fallback is audited but not a shared-partition success."] if references is not None else []),
                           "Sample occupancy and shared voxel faces are not exact triangle intersection or observed fissure tests. Boundary-center distances are sampled proxies, not Hausdorff distances. Acquisition caps, contacts, and segmentation errors may remain. No actual breathing scan or tissue mechanics."]}
    path=out/"motion-display-quality.json";path.write_text(json.dumps(report,allow_nan=False,separators=(",",":"))+"\n")
    return {f.name:{"sha256":sha(f),"bytes":f.stat().st_size} for f in (mesh,path)}
