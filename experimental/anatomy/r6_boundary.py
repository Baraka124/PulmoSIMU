"""Display-only interface protection and sampled triangle-distance indicators."""
import numpy as np
from scipy.spatial import cKDTree

LOBES=("LUL","LLL","RUL","RML","RLL")

def interface_pins(vertices,affine,other_masks):
    """Pin vertices within a one-voxel Chebyshev neighborhood of another lobe.
    Native voxel coordinates, including anisotropic spacing; conservative guard.
    """
    p=np.asarray(vertices,float);a=np.asarray(affine,float)
    ijk=(p-a[:3,3])@np.linalg.inv(a[:3,:3]).T
    center=np.floor(ijk+.5).astype(np.int64)
    pins=np.zeros(len(p),bool)
    for mask in other_masks:
        m=np.asarray(mask)
        for dx in (-1,0,1):
            for dy in (-1,0,1):
                for dz in (-1,0,1):
                    ids=np.flatnonzero(~pins)
                    if not len(ids):return pins
                    q=center[ids]+[dx,dy,dz]
                    valid=np.all((q>=0)&(q<np.asarray(m.shape)),axis=1)
                    ids=ids[valid];q=q[valid]
                    pins[ids]=m[tuple(q.T)]!=0
    return pins

def _point_triangle_squared(p,t):
    """Exact point-to-given-triangle distance, including edges and degenerate cases."""
    a,b,c=np.moveaxis(t,-2,0)
    ab=b-a;ac=c-a;ap=p-a
    dot=lambda x,y:np.sum(x*y,axis=-1)
    n=np.cross(ab,ac);nn=dot(n,n)
    signed=dot(ap,n)
    proj=ap-n*(signed/np.maximum(nn,1e-30))[...,None]
    u=dot(ab,ab);v=dot(ab,ac);w=dot(ac,ac)
    d=dot(proj,ab);e=dot(proj,ac);den=u*w-v*v
    x=(w*d-v*e)/np.maximum(den,1e-30);y=(u*e-v*d)/np.maximum(den,1e-30)
    inside=(den>1e-30)&(x>=0)&(y>=0)&(x+y<=1)
    best=np.where(inside,signed*signed/np.maximum(nn,1e-30),np.inf)
    for start,end in ((a,b),(b,c),(c,a)):
        edge=end-start;delta=p-start
        param=np.clip(dot(delta,edge)/np.maximum(dot(edge,edge),1e-30),0,1)
        r=delta-edge*param[...,None]
        best=np.minimum(best,dot(r,r))
    return best

def sampled_triangle_distance(samples,vertices,faces,k=16):
    """Exact distances to a bounded centroid-neighbor subset; upper bounds only."""
    t=np.asarray(vertices,float)[np.asarray(faces)]
    tree=cKDTree(t.mean(axis=1));k=min(k,len(t))
    if k<1:raise ValueError("No triangles")
    out=[]
    for start in range(0,len(samples),512):
        q=np.asarray(samples[start:start+512],float)
        ids=tree.query(q,k=k)[1].reshape(len(q),k)
        out.extend(np.sqrt(_point_triangle_squared(q[:,None,:],t[ids]).min(axis=1)))
    return np.asarray(out)

def comparison(native_p,native_f,display_p,display_f):
    from r6_geometry_qa import _samples
    a=_samples(native_p,native_f,4096);b=_samples(display_p,display_f,4096)
    d=sampled_triangle_distance(a,display_p,display_f)
    e=sampled_triangle_distance(b,native_p,native_f)
    def area(p,f):
        t=p[f];return float(np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1).sum()/2)
    na=area(native_p,native_f);da=area(display_p,display_f)
    return {"state":"SAMPLED_TRIANGLE_INDICATOR","p95_native_to_display_upper_mm":float(np.percentile(d,95)),
            "p95_display_to_native_upper_mm":float(np.percentile(e,95)),
            "max_sampled_upper_mm":float(max(d.max(),e.max())),
            "native_area_mm2":na,"display_area_mm2":da,"area_change_fraction":(da-na)/na,
            "sample_map":{"frame":"RAS_MM","direction":"native_to_display","points":[{"ras_mm":a[i].tolist(),"upper_mm":float(d[i])} for i in np.linspace(0,len(a)-1,min(128,len(a)),dtype=int)]},
            "exact_hausdorff":False,"clinical_validation":False}
