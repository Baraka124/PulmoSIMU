"""Face-mean Newtonian stresses from a MINI P1+bubble/P1 velocity field.
Outward normal points from fluid into wall/exterior. sigma*n is traction on fluid.
"""
import numpy as np

def evaluate(nodes_mm,tets,boundary,velocity,pressure,bubble,tags,*,viscosity_Pa_s):
    x=np.asarray(nodes_mm,dtype=float)*1e-3;t=np.asarray(tets);f=np.asarray(boundary)
    u=np.asarray(velocity,dtype=float);p=np.asarray(pressure,dtype=float);b=np.asarray(bubble,dtype=float);tags=np.asarray(tags)
    if x.ndim!=2 or x.shape[1]!=3 or not 4<=len(x)<=20000 or t.ndim!=2 or t.shape[1]!=4 or not 1<=len(t)<=12000 or f.ndim!=2 or f.shape[1]!=3 or not len(f):
        raise ValueError("Bounded physical tetrahedral mesh required")
    if any(not np.issubdtype(v.dtype,np.integer) or np.any(v<0) or np.any(v>=len(x)) for v in (t,f)):
        raise ValueError("Invalid connectivity")
    if u.shape!=x.shape or p.shape!=(len(x),) or b.shape!=(len(t),3) or tags.shape!=(len(f),) or not np.issubdtype(tags.dtype,np.integer) or np.any(tags<0) or not all(np.isfinite(v).all() for v in (x,u,p,b)):
        raise ValueError("Aligned finite MINI field required")
    if not np.isfinite(viscosity_Pa_s) or not 1e-6<=viscosity_Pa_s<=1:raise ValueError("Explicit viscosity required")
    v=x[t];D=v[:,1:]-v[:,:1]
    if np.any(np.linalg.det(D)<=1e-21):raise ValueError("Nonpositive tetrahedral orientation")
    G=np.empty((len(t),4,3));G[:,1:]=np.swapaxes(np.linalg.inv(D),1,2);G[:,0]=-G[:,1:].sum(axis=1)
    # Locate each boundary face and its opposite tetrahedral vertex.
    all_faces=t[:,[[1,2,3],[0,3,2],[0,1,3],[0,2,1]]].reshape(-1,3)
    keys,first,counts=np.unique(np.sort(all_faces,axis=1),axis=0,return_index=True,return_counts=True)
    if np.any(counts>2) or len(f)!=int(np.sum(counts==1)):raise ValueError("Incomplete or nonmanifold exterior")
    owners={tuple(k):int(i) for k,i in zip(keys[counts==1],first[counts==1])}
    try:indices=np.array([owners.pop(tuple(k)) for k in np.sort(f,axis=1)])
    except KeyError as exc:raise ValueError("Boundary identity mismatch") from exc
    e=indices//4;opposite=indices%4
    def parity(a):return ((a[:,0]>a[:,1]).astype(int)+(a[:,0]>a[:,2])+(a[:,1]>a[:,2]))%2
    if np.any(parity(f)!=parity(all_faces[indices])):raise ValueError("Boundary orientation mismatch")
    tri=x[f];av=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])/2
    area=np.linalg.norm(av,axis=1)
    if np.any(area<=0):raise ValueError("Degenerate boundary face")
    normal=av/area[:,None]
    # On a face, grad(bubble)=256 product(three face barycentric coordinates)
    # times grad(opposite lambda); exact triangle mean of product is 1/60.
    grad=np.einsum("fia,fib->fab",u[t[e]],G[e])+(256./60)*b[e,:,None]*G[e,opposite,None,:]
    pf=p[f].mean(axis=1)
    visc=viscosity_Pa_s*(grad+np.swapaxes(grad,1,2))
    stress=visc-pf[:,None,None]*np.eye(3)
    traction=np.einsum("fab,fb->fa",stress,normal)
    normal_component=np.einsum("fa,fa->f",traction,normal)
    shear=traction-normal_component[:,None]*normal
    wall=tags==0
    wall_shear=np.where(wall[:,None],shear,0.)
    magnitude=np.linalg.norm(wall_shear,axis=1)
    total_area=float(area[wall].sum())
    if not total_area:raise ValueError("No wall faces")
    # Integrate signed fluid-on-wall force, opposite of traction on fluid.
    force=-traction[wall]*area[wall,None]
    fields={"boundary_face_area_m2":area,"boundary_outward_normal_RAS":normal,
        "boundary_face_mean_pressure_Pa":pf,"boundary_face_mean_velocity_gradient_per_s":grad,
        "boundary_face_mean_cauchy_stress_Pa":stress,"boundary_traction_on_fluid_RAS_Pa":traction,
        "boundary_normal_traction_on_fluid_Pa":normal_component,"wall_shear_on_wall_RAS_Pa":-wall_shear,
        "wall_shear_magnitude_Pa":magnitude,"wall_valid_mask":wall.astype(np.uint8)}
    if not all(np.isfinite(v).all() for v in fields.values()):raise ValueError("Nonfinite stress output")
    report={"wall_area_m2":total_area,"wall_face_count":int(wall.sum()),
        "area_weighted_face_mean_shear_magnitude_Pa":float(np.dot(magnitude[wall],area[wall])/total_area),
        "max_face_mean_shear_magnitude_Pa":float(magnitude[wall].max()),
        "integrated_fluid_on_wall_force_RAS_N":force.sum(axis=0).tolist(),
        "convention":"traction sigma*n on fluid, opposite on wall; wall shear is tangential fluid-on-wall traction",
        "limitations":["Magnitude of face-mean shear vector, not mean pointwise magnitude","Unrecovered element stress; staircase wall and mesh resolution affect estimates","No clinical interpretation or moving-wall coupling"]}
    return fields,report
