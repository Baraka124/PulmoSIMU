"""Small-deformation equilibrium FSI, not transient ALE or dynamic wall mechanics."""
import numpy as np
from stokes_fem import solve as fluid_solve
from linear_solid_fem import solve as solid_solve
from fluid_boundary_conditions import prepare
from fsi_interface import match,transfer,extend

def solve(fluid,solid,pairs,*,patches,viscosity_Pa_s,density_kg_m3,young_modulus_Pa,poisson_ratio,constraints,relaxation=.5,tolerance_mm=1e-5,max_iterations=40):
    x,t,f=map(np.asarray,fluid);y,s,g=map(np.asarray,solid)
    if len(t)>2000 or len(s)>3000:raise ValueError("Coupled mesh budget exceeded")
    if not np.isfinite([relaxation,tolerance_mm]).all() or not .05<=relaxation<=1 or not 1e-8<=tolerance_mm<=.01 or type(max_iterations) is not int or not 2<=max_iterations<=100:
        raise ValueError("Invalid coupling controls")
    interface=match(fluid,solid,pairs);fn=interface["fluid_nodes"];sn=interface["solid_nodes"]
    tags,wall,_=prepare(x,t,f,patches)
    if np.any(tags[interface["fluid_faces"]]!=0):raise ValueError("Only no-slip wall faces can be coupled")
    seam=np.intersect1d(fn,np.unique(f[np.setdiff1d(np.arange(len(f)),interface["fluid_faces"])]))
    fixed={(c["node_id"],c["component"]):c["displacement_mm"] for c in constraints}
    if any(fixed.get((int(sn[np.searchsorted(fn,i)]),k))!=0 for i in seam for k in range(3)):
        raise ValueError("Explicitly clamp solid nodes at rigid interface seam")
    if any(c["displacement_mm"]!=0 for c in constraints):raise ValueError("Only zero solid supports in initial coupled solver")
    u=np.zeros_like(y,dtype=float);history=[]
    for iteration in range(max_iterations):
        motion,j=extend(x,t,f,interface,u)
        moved=x+motion
        af,qf=fluid_solve(moved,t,f,patches,viscosity_Pa_s=viscosity_Pa_s,density_kg_m3=density_kg_m3)
        loads,force_residual=transfer(interface,f,af["boundary_traction_on_fluid_RAS_Pa"],af["boundary_face_area_m2"],len(y))
        ss,qs=solid_solve(y,s,g,young_modulus_Pa=young_modulus_Pa,poisson_ratio=poisson_ratio,constraints=constraints,tractions=[],nodal_forces_N=loads)
        if qs["small_strain_review_required"]:raise ValueError("Coupled linear solid exceeds small-strain budget")
        target=ss["node_displacement_RAS_mm"];gap=target[sn]-u[sn]
        err=float(np.max(np.linalg.norm(gap,axis=1)))
        history.append({"iteration":iteration,"interface_displacement_residual_mm":err,
          "minimum_fluid_element_volume_ratio":j,"transferred_force_RAS_N":loads.sum(axis=0).tolist(),
          "force_transfer_residual_RAS_N":force_residual.tolist(),
          "patch_fluxes_m3_s":{p["name"]:p["outward_flux_m3_s"] for p in qf["patches"]}})
        if err<=tolerance_mm:break
        u+=relaxation*(target-u)
    else:raise ValueError("Partitioned FSI did not converge within iteration budget")
    # Retain both actual solved fluid configuration and solid equilibrium;
    # interface mismatch is bounded by tolerance, not silently set to zero.
    return {"fluid_nodes_reference_RAS_mm":x,"fluid_nodes_deformed_RAS_mm":moved,
        "fluid_tetrahedra":t,"fluid_boundary_triangles":f,"solid_nodes_reference_RAS_mm":y,
        "solid_nodes_deformed_RAS_mm":y+target,"solid_tetrahedra":s,"solid_boundary_triangles":g,
        "interface_fluid_node_ids":fn,"interface_solid_node_ids":sn,"interface_fluid_face_ids":interface["fluid_faces"],
        "interface_solid_face_ids":interface["solid_faces"],"interface_solid_nodal_force_RAS_N":loads,
        **{"fluid_"+k:v for k,v in af.items()},**{"solid_"+k:v for k,v in ss.items()}},{
        "model":"partitioned quasi-static Stokes / small-strain linear elasticity",
        "coupling_converged":True,"interface_tolerance_mm":tolerance_mm,"iterations":history,
        "fluid_quality":qf,"solid_quality":qs,
        "limitations":["Conforming explicitly paired interface only; fixed rigid seam","Quasi-static equilibrium on successive geometries; no moving-wall velocity, ALE transient terms or solid inertia",
          "Face-mean traction distributed as constant per face; no pointwise traction equilibrium",
          "No self-contact or global intersection certification","No inferred tissue properties or physiological calibration"]}
