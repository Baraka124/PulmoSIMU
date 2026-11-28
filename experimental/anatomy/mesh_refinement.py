"""Nested voxel-cell domain mesh family. Uniform refinement, not boundary fitting.
The physical boundary is unchanged; mesh-resolution convergence is separable
from imaging resolution and geometric modelling errors.
"""
import numpy as np
from tetrahedral_domain import build,MAX_FOREGROUND,MAX_GRID

def family(mask,affine,*,factors=(1,2)):
    m=np.asarray(mask);a=np.asarray(affine,dtype=float)
    if m.ndim!=3 or min(m.shape)<3 or m.size>MAX_GRID or not np.all((m==0)|(m==1)) or not m.any():
        raise ValueError("Bounded nonempty binary mask required")
    if a.shape!=(4,4) or not np.isfinite(a).all() or not np.allclose(a[3],[0,0,0,1]):
        raise ValueError("Invalid affine")
    if not isinstance(factors,(list,tuple)) or not 1<=len(factors)<=3 or any(type(f) is not int or f not in (1,2,4) for f in factors) or list(factors)!=sorted(set(factors)) or factors[0]!=1:
        raise ValueError("Increasing nested factors from 1,2,4 required")
    n=int(m.sum());largest=factors[-1]
    if n*largest**3>MAX_FOREGROUND or m.size*largest**3>MAX_GRID:
        raise ValueError("Refined domain exceeds mesh budget")
    spacing=np.linalg.norm(a[:3,:3],axis=0)
    if np.any(spacing/largest<.1):raise ValueError("Refined spacing below supported numerical limit")
    base_volume=n*abs(float(np.linalg.det(a[:3,:3])))
    meshes=[]
    for factor in factors:
        refined=m
        if factor>1:
            for axis in range(3):refined=np.repeat(refined,factor,axis=axis)
        b=a.copy();b[:3,:3]=a[:3,:3]/factor
        # Original voxel spans [i-.5,i+.5]. Align fine cell corners exactly.
        b[:3,3]=a[:3,3]+a[:3,:3]@np.full(3,.5/factor-.5)
        nodes,tets,boundary,quality,report=build(refined,b)
        if not np.isclose(report["volume_mm3"],base_volume,rtol=1e-9,atol=1e-8):
            raise ValueError("Refinement changed physical volume")
        if meshes:
            prior=meshes[0]["quality"]
            if report["face_connected_components"]!=prior["face_connected_components"] or report["boundary_topology"]["euler_characteristic"]!=prior["boundary_topology"]["euler_characteristic"] or report["candidate_domain_topology_ok"]!=prior["candidate_domain_topology_ok"]:
                raise ValueError("Refinement changed audited domain topology")
        h=float(np.linalg.norm(spacing)/factor)
        meshes.append({"factor":factor,"spacing_mm":(spacing/factor).tolist(),"maximum_element_edge_mm":h,
          "voxel_to_ras_mm":b.tolist(),"nodes":nodes,"tetrahedra":tets,"boundary":boundary,
          "element_quality":quality,"quality":report})
    return meshes
