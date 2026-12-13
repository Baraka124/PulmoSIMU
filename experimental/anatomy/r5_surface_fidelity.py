"""R5 research-only display refinement. Never overwrite source masks or solver meshes."""
import numpy as np
from scipy.sparse import coo_matrix, diags

def refine(vertices, faces, spacing_mm, *, iterations=12, thin_structure=False, pinned=None, vascular=False, feature_guard=False):
    """Bounded Taubin relaxation in physical mm; original topology retained.
    Returns a candidate plus audit. Rejected candidates return identical native vertices.
    Displacement limits are engineering guards, not clinical accuracy claims.
    """
    p=np.asarray(vertices,dtype=np.float64)
    f=np.asarray(faces)
    s=np.asarray(spacing_mm,dtype=float)
    if p.ndim!=2 or p.shape[1]!=3 or not len(p) or not np.isfinite(p).all() or f.ndim!=2 or f.shape[1]!=3 or not 1<=len(f)<=600000 or not np.issubdtype(f.dtype,np.integer) or f.min()<0 or f.max()>=len(p) or s.shape!=(3,) or not np.isfinite(s).all() or np.any(s<=0) or type(iterations)!=int or not 1<=iterations<=30:
        raise ValueError("Invalid bounded geometry or spacing")
    e=f[:,[0,1,1,2,2,0]].reshape(-1,2)
    edges,counts=np.unique(np.sort(e,axis=1),axis=0,return_counts=True)
    fixed=np.zeros(len(p),bool)
    fixed[edges[counts!=2].ravel()]=True
    a,b=edges.T
    adj=coo_matrix((np.ones(2*len(a)),(np.r_[a,b],np.r_[b,a])),shape=(len(p),len(p))).tocsr()
    degree=np.asarray(adj.sum(axis=1)).ravel()
    fixed |= degree==0
    if pinned is not None:
        pin=np.asarray(pinned,dtype=bool)
        if pin.shape!=(len(p),):raise ValueError("Invalid pinned vertices")
        fixed |= pin
    avg=diags(1/np.maximum(degree,1))@adj
    # Guard displacement by both acquisition resolution and local edge length.
    local=np.full(len(p),np.inf)
    lengths=np.linalg.norm(p[a]-p[b],axis=1)
    np.minimum.at(local,a,lengths);np.minimum.at(local,b,lengths)
    cap=np.minimum(.5*float(s.max()),.75*local)
    if thin_structure:cap=np.minimum(cap,.35*float(s.min()))
    if vascular:cap=np.minimum(cap,.25*float(s.min()))
    coherence=np.ones(len(p))
    if feature_guard:
        t=p[f];cross=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);weights=np.linalg.norm(cross,axis=1)
        nsum=np.zeros_like(p);wsum=np.zeros(len(p))
        for k in range(3):
            np.add.at(nsum,f[:,k],cross);np.add.at(wsum,f[:,k],weights)
        coherence=np.linalg.norm(nsum,axis=1)/np.maximum(wsum,1e-15)
        cap*=np.clip(coherence,.35,1.)
    cap[fixed]=0
    q=p.copy()
    for _ in range(iterations):
        for factor in (.45,-.47):
            q+=factor*(avg@q-q)
            d=q-p
            n=np.linalg.norm(d,axis=1)
            q=p+d*np.minimum(1,cap/np.maximum(n,1e-15))[:,None]
    def metrics(x):
        t=x[f]-p.mean(axis=0)
        c=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])
        vol=float(np.einsum("ij,ij->i",t[:,0],np.cross(t[:,1],t[:,2])).sum()/6)
        return c,vol
    c0,v0=metrics(p);c1,v1=metrics(q)
    displacement=np.linalg.norm(q-p,axis=1)
    drift=abs(v1-v0)/max(abs(v0),1e-15)
    flipped=int(np.count_nonzero(np.einsum("ij,ij->i",c0,c1)<=0))
    degenerate=int(np.count_nonzero(np.linalg.norm(c1,axis=1)<=1e-12))
    from r5_integrity import component_audit
    components=component_audit(p,q,f)
    candidate_lengths=np.linalg.norm(q[a]-q[b],axis=1)
    edge_ratio=candidate_lengths/np.maximum(lengths,1e-15)
    vascular_guard=bool(not vascular or np.all((edge_ratio>=.65)&(edge_ratio<=1.35)))
    accepted=bool(vascular_guard and components["component_guard_pass"] and np.all(counts==2) and v0>0 and drift<=.02 and flipped==0 and degenerate==0 and np.isfinite(q).all())
    audit={"feature_guard":bool(feature_guard),"low_normal_coherence_vertices":int(np.count_nonzero(coherence<.7)),"state":"DISPLAY_CANDIDATE" if accepted else "NATIVE_FALLBACK","method":"bounded metric Taubin relaxation","spacing_mm":s.tolist(),"iterations":iterations,"max_candidate_displacement_mm":float(displacement.max()),"p95_candidate_displacement_mm":float(np.percentile(displacement,95)),"candidate_volume_drift_fraction":float(drift),"flipped_or_orthogonal_faces":flipped,"degenerate_faces":degenerate,"non_two_incidence_edges":int(np.count_nonzero(counts!=2)),"connectivity_unchanged":True,"self_intersections_assessed":False,"clinical_validation":False,"scientific_geometry_replaced":False,"thin_structure_guard":bool(thin_structure),"pinned_vertices":int(fixed.sum()),"component_audit":components,"vascular_guard":bool(vascular),"vascular_edge_guard_pass":vascular_guard,"edge_length_ratio_min":float(edge_ratio.min()),"edge_length_ratio_max":float(edge_ratio.max())}
    return (q if accepted else p.copy()),audit
