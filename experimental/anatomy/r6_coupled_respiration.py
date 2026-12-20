"""R6.F37–39: nonlinear reduced-order respiratory coupling with a shared 3D map.

The motion field is kinematic, not an elastic tissue or CFD solution.
"""
import json, math, os
from pathlib import Path
import numpy as np
from scipy.optimize import lsq_linear
from regional_twin import LOBES,exact,number,sha
from r6_dynamic_respiration import validate as validate_base,geometry,BINS,MAX_AXIAL_STRAIN,FIT_TOL

SCHEMA="pulmo.coupled-respiration-experiment/1"
MAX_ITER=32
MAP_TOL=1e-8
PERIODIC_VOLUME_TOL_ML=.1
PERIODIC_FLOW_TOL_L_S=.0001

def validate(p):
    display=p.get("surface_representation")
    exact(p,("mechanics","boundary","feedback")+tuple(k for k in ("surface_representation","inspiration_fraction") if k in p))
    number(p.get("inspiration_fraction",.5),.2,.8)
    if display is not None and display!="MASK_DERIVED_DISPLAY":raise ValueError("Unsupported surface representation")
    validate_base(p["mechanics"])
    if p["mechanics"]["cycles"]*p["mechanics"]["steps_per_cycle"]>1000:raise ValueError("Coupled step budget")
    b=p["boundary"];keys=("max_radial_wall_displacement_mm","max_diaphragm_displacement_mm","lateral_share","anterior_share")
    if "constraint_profile" in b:
        exact(b,keys+("constraint_profile","max_lateral_displacement_mm","max_AP_displacement_mm","apical_strain_fraction"))
        if b["constraint_profile"]!="APEX_TO_BASE/1":raise ValueError("Unsupported boundary profile")
        for key in ("max_lateral_displacement_mm","max_AP_displacement_mm"):number(b[key],0,100)
        number(b["apical_strain_fraction"],0,1)
    else:exact(b,keys)
    number(b["max_radial_wall_displacement_mm"],0,100);number(b["max_diaphragm_displacement_mm"],0,100)
    number(b["lateral_share"],0,1);number(b["anterior_share"],0,1)
    if b["lateral_share"]+b["anterior_share"]>1:raise ValueError("Transverse expansion shares exceed one")
    f=p["feedback"];exact(f,("radius_exponent","length_exponent"))
    number(f["radius_exponent"],0,1);number(f["length_exponent"],0,1)

def geometry3(labels,a):
    k,w,s,n=geometry(labels,a)
    a=np.asarray(a,dtype=float);span=k[-1]-k[0]
    # Conservative acquisition box, including half voxels: covers native mesh vertices.
    corners=np.array([[i,j,z] for i in (-.5,labels.shape[0]-.5) for j in (-.5,labels.shape[1]-.5) for z in (-.5,labels.shape[2]-.5)])
    xyz=corners@a[:3,:3].T+a[:3,3]
    lo=xyz.min(axis=0);hi=xyz.max(axis=0)
    pivot=(lo[:2]+hi[:2])/2;half=(hi[:2]-lo[:2])/2
    # t is a continuous superior-to-inferior taper. Exact voxel-center moments
    # give mean transverse Jacobian in each lobe/slab without per-step volume scan.
    moments=np.zeros((2,5,BINS))
    for j in range(labels.shape[2]):
        x,y=np.nonzero(labels[:,:,j])
        if not len(x):continue
        z=a[2,0]*x+a[2,1]*y+a[2,2]*j+a[2,3]
        t=np.clip((k[-1]-z)/span,0,1)
        slab=np.clip(np.searchsorted(k,z,side="right")-1,0,BINS-1)
        ids=(labels[x,y,j].astype(int)-1)*BINS+slab
        for i in range(2):moments[i]+=np.bincount(ids,weights=t**(i+1),minlength=5*BINS).reshape(5,BINS)
    moments/=n[None,:,None]
    return {"knots":k,"weights":w,"moments":moments,"samples":s,"counts":n,"pivot":pivot,"half":half}

def strain_envelope(k,b):
    # Explicit, assumed apex-to-base mobility. Integrate the slab limits so
    # every cumulative axial displacement remains inside the inferior cap.
    if b.get("constraint_profile")!="APEX_TO_BASE/1":
        return np.full(BINS,min(MAX_AXIAL_STRAIN,b["max_diaphragm_displacement_mm"]/(k[-1]-k[0])))
    taper=np.linspace(1.,b["apical_strain_fraction"],BINS)
    return taper*min(MAX_AXIAL_STRAIN,b["max_diaphragm_displacement_mm"]/float(taper@np.diff(k)))

def fit3(g,target,b):
    target=np.asarray(target,dtype=float)
    if target.shape!=(5,) or not np.isfinite(target).all():raise ValueError("Invalid target")
    k,w,m=g["knots"],g["weights"],g["moments"]
    # The transverse amplitude is derived from the requested mean expansion,
    # split into explicit independent R/A shares and tapered to zero at apex.
    avg=float(np.dot(target,g["counts"])/g["counts"].sum())
    a=avg*b["lateral_share"];c=avg*b["anterior_share"]
    if b.get("constraint_profile")=="APEX_TO_BASE/1":
        # Independent directional caps precede the shared radial cap; a pinned
        # axis does not disable orthogonal wall mobility.
        a=float(np.clip(a,-b["max_lateral_displacement_mm"]/g["half"][0],b["max_lateral_displacement_mm"]/g["half"][0]))
        c=float(np.clip(c,-b["max_AP_displacement_mm"]/g["half"][1],b["max_AP_displacement_mm"]/g["half"][1]))
    # Conservative joint radial excursion bound over entire CT acquisition box.
    radial=math.hypot(a*g["half"][0],c*g["half"][1])
    factor=min(1.,b["max_radial_wall_displacement_mm"]/radial if radial else 1.,
               .35/max(abs(a),abs(c)) if max(abs(a),abs(c)) else 1.)
    a*=factor;c*=factor
    transverse=w+(a+c)*m[0]+a*c*m[1]
    # Bound every axial strain uniformly so all cumulative displacements
    # (including inferior excursion) are within the requested envelope.
    limit=strain_envelope(k,b)
    rhs=target+1-transverse.sum(axis=1)
    if not np.any(limit>0):strain=np.zeros(BINS)
    else:
        d=np.diff(np.eye(BINS),axis=0)
        design=np.vstack((transverse,.06*d,.005*np.eye(BINS)))
        active=limit>0
        # A zero apical mobility setting pins that slab exactly; no epsilon leakage.
        result=lsq_linear(design[:,active],np.r_[rhs,np.zeros(2*BINS-1)],bounds=(-limit[active],limit[active]),tol=1e-10)
        if not result.success or not np.isfinite(result.x).all():raise ValueError("3D fit failed")
        strain=np.zeros(BINS);strain[active]=result.x
    u=np.zeros(BINS+1);u[:-1]=-np.cumsum((strain*np.diff(k))[::-1])[::-1]
    achieved=transverse@(1+strain)-1;error=achieved-target
    # Product of positive stretch factors; conservative global lower/upper Jacobian bounds.
    low=min(1.,1+a)*min(1.,1+c)*float((1+strain).min())
    high=max(1.,1+a)*max(1.,1+c)*float((1+strain).max())
    if low<=0 or np.max(np.abs(u))>b["max_diaphragm_displacement_mm"]+1e-8:raise ValueError("Motion boundary violation")
    if b.get("constraint_profile")=="APEX_TO_BASE/1" and (abs(a*g["half"][0])>b["max_lateral_displacement_mm"]+1e-8 or abs(c*g["half"][1])>b["max_AP_displacement_mm"]+1e-8 or np.any(np.abs(strain)>limit+1e-8)):raise ValueError("Directional boundary violation")
    return {"axial_displacement_mm":u.tolist(),"axial_strain":strain.tolist(),"transverse_R_amplitude":a,"transverse_A_amplitude":c,
            "jacobian_min":low,"jacobian_max":high,"target_volume_fraction":target.tolist(),"achieved_voxel_center_volume_fraction":achieved.tolist(),
            "residual_fraction":error.tolist(),"max_abs_residual_fraction":float(np.max(np.abs(error))),"fit_state":"LIMITED" if np.max(np.abs(error))>FIT_TOL else "WITHIN_DESCRIPTIVE_TOLERANCE",
            "radial_wall_bound_mm":math.hypot(a*g["half"][0],c*g["half"][1]),"inferior_displacement_mm":float(u[0]),"max_axial_displacement_mm":float(np.max(np.abs(u)))}

def map_points(points,g,m):
    points=np.asarray(points,dtype=float);k=g["knots"];out=points.copy()
    t=np.clip((k[-1]-points[:,2])/(k[-1]-k[0]),0,1)
    out[:,:2]=g["pivot"]+(points[:,:2]-g["pivot"])*(1+t[:,None]*np.array([m["transverse_R_amplitude"],m["transverse_A_amplitude"]]))
    out[:,2]+=np.interp(points[:,2],k,m["axial_displacement_mm"])
    return out

def resistance(base,fit,f):
    j=1+np.asarray(fit["achieved_voxel_center_volume_fraction"])
    if np.any(j<=0):raise ValueError("Nonpositive regional volume ratio")
    # Effective, assumed isotropic length and radius responses to regional volume
    # ratio. Not source airway cross-section or measured local airway deformation.
    factor=j**(f["length_exponent"]-4*f["radius_exponent"])
    r=base*factor
    if not np.isfinite(r).all() or np.any(r<=0):raise ValueError("Invalid coupled resistance")
    return r

def mechanics(p,g):
    validate(p);b=p["mechanics"];boundary=p["boundary"];feedback=p["feedback"]
    rows=[b["lobes"][l] for l in LOBES]
    ref=np.array([r["reference_gas_volume_ml"] for r in rows])*1e-6
    c=np.array([r["compliance_ml_Pa"] for r in rows])*1e-6
    base=np.array([r["resistance_Pa_s_m3"] for r in rows])
    effort=np.array([r["regional_effort_factor"] for r in rows]);central=b["central_resistance_Pa_s_m3"];opening=b["airway_opening_pressure_Pa"]
    steps=b["steps_per_cycle"];dt=b["period_s"]/steps;v=np.zeros(5);frames=[]
    def flow(r,free,step):
        conductance=1/(r+(dt/c if step else 0))
        return conductance*(free-central*np.dot(conductance,free)/(1+central*conductance.sum()))
    fraction=p.get("inspiration_fraction",.5)
    for i in range(b["cycles"]*steps+1):
        phase=(i%steps)/steps
        # Smooth pressure effort, with independently configurable rise and fall durations.
        angle=math.pi*(phase/fraction if phase<=fraction else 1+(phase-fraction)/(1-fraction))
        pleural=-b["pleural_pressure_swing_Pa"]*(1-math.cos(angle))/2*effort
        prev=v.copy();guess=v.copy();free=opening-pleural-prev/c
        iterations=0
        if i:
            for iterations in range(1,MAX_ITER+1):
                m=fit3(g,guess/ref,boundary);r=resistance(base,m,feedback)
                q=flow(r,free,True);candidate=prev+dt*q
                if not np.isfinite(candidate).all():raise ValueError("Nonfinite coupled state")
                if np.max(np.abs(candidate-guess)/ref)<=MAP_TOL:
                    v=candidate;break
                guess=.5*(guess+candidate)
            else:raise ValueError("Coupled iteration did not converge")
        m=fit3(g,v/ref,boundary);r=resistance(base,m,feedback)
        # Use the converged volume change for exact discrete mass balance, then
        # verify the pressure residual with resistance evaluated at that state.
        q=(v-prev)/dt if i else flow(r,free,False)
        alv=pleural+v/c;trachea=opening-central*q.sum()
        pres=float(np.max(np.abs(trachea-alv-r*q)));volres=float(np.max(np.abs(v-prev-dt*q))) if i else 0.
        pscale=max(1.,abs(opening),float(np.max(np.abs(alv))),float(np.max(np.abs(r*q))))
        if not np.isfinite(v).all() or np.any(ref+v<=0) or np.any(ref+v>2*ref) or pres>2e-5*pscale or volres>1e-12:raise ValueError("Coupled pressure/volume bounds exceeded")
        if i>=(b["cycles"]-1)*steps:
            frames.append({"time_s":(i-(b["cycles"]-1)*steps)*dt,"pressure_trachea_Pa":float(trachea),"total_flow_L_s":float(q.sum()*1000),
                "pleural_pressure_Pa":pleural.tolist(),"alveolar_pressure_Pa":alv.tolist(),"volume_ml":((ref+v)*1e6).tolist(),"volume_change_fraction":(v/ref).tolist(),
                "flow_L_s":(q*1000).tolist(),"pressure_balance_residual_Pa":pres,"volume_balance_residual_m3":volres,
                "coupling_iterations":iterations,"effective_resistance_Pa_s_m3":r.tolist(),"resistance_ratio":(r/base).tolist(),"deformation":m})
    flows=np.array([f["flow_L_s"] for f in frames[1:]])
    inspired=np.maximum(flows,0).sum(axis=0)*dt*1000;expired=np.maximum(-flows,0).sum(axis=0)*dt*1000
    volumes=np.asarray([f["volume_ml"] for f in frames]);drift=volumes[-1]-volumes[0]
    if not np.allclose(inspired-expired,drift,atol=1e-8,rtol=1e-8):raise ValueError("Cycle volume balance failure")
    rr=np.array([f["resistance_ratio"] for f in frames])
    summary={l:{"inspired_ml":float(inspired[i]),"expired_ml":float(expired[i]),"net_volume_drift_ml":float(drift[i]),"volume_excursion_ml":float(np.ptp(volumes[:,i])),
                "resistance_ratio_min":float(rr[:,i].min()),"resistance_ratio_max":float(rr[:,i].max())} for i,l in enumerate(LOBES)}
    return frames,summary

def cycle_evidence(frames,p):
    first,last=frames[0],frames[-1]
    volume=float(np.max(np.abs(np.asarray(last["volume_ml"])-first["volume_ml"])))
    flow=float(np.max(np.abs(np.asarray(last["flow_L_s"])-first["flow_L_s"])))
    b=p["mechanics"]
    return {"state":"PERIODIC_WITHIN_TOLERANCE" if volume<=PERIODIC_VOLUME_TOL_ML and flow<=PERIODIC_FLOW_TOL_L_S else "TRANSIENT",
            "max_lobar_volume_drift_ml":volume,"max_lobar_flow_difference_L_s":flow,
            "volume_tolerance_ml":PERIODIC_VOLUME_TOL_ML,"flow_tolerance_L_s":PERIODIC_FLOW_TOL_L_S,
            "simulated_cycles":b["cycles"],"simulated_duration_s":b["cycles"]*b["period_s"],
            "displayed_cycle":b["cycles"],"effort_inspiration_fraction":p.get("inspiration_fraction",.5)}

def verify_boundary_evidence(report):
    """Independently recompute published bounds from exact numerical frames."""
    validate(report["parameters"]);b=report["parameters"]["boundary"];g=report["source_geometry"]
    k=np.asarray(g["knots_superior_mm"]);half=np.asarray(g["acquisition_half_extent_RA_mm"]);lim=strain_envelope(k,b)
    d=[f["deformation"] for f in report["last_cycle"]["frames"]];strains=np.asarray([m["axial_strain"] for m in d]);u=np.asarray([m["axial_displacement_mm"] for m in d])
    r=np.asarray([m["transverse_R_amplitude"] for m in d])*half[0];a=np.asarray([m["transverse_A_amplitude"] for m in d])*half[1]
    expected={"axial_strain_limits_by_slab":lim,"observed_max_lateral_displacement_bound_mm":np.max(np.abs(r)),
      "observed_max_AP_displacement_bound_mm":np.max(np.abs(a)),"observed_max_abs_inferior_displacement_mm":np.max(np.abs(u[:,0])),
      "observed_max_abs_strain_by_slab":np.max(np.abs(strains),axis=0)}
    e=report.get("boundary_evidence",{})
    if e.get("profile")!="APEX_TO_BASE/1" or e.get("state")!="WITHIN_ASSUMED_ENVELOPE" or e.get("measured_boundary") is not False:raise ValueError("Missing assumed boundary evidence")
    for key,v in expected.items():
        actual=np.asarray(e.get(key),dtype=float)
        if actual.shape!=np.shape(v) or not np.allclose(actual,v,rtol=0,atol=1e-8):raise ValueError("Boundary evidence mismatch")
    if np.any(np.abs(strains)>lim+1e-8) or np.any(np.abs(r)>b["max_lateral_displacement_mm"]+1e-8) or np.any(np.abs(a)>b["max_AP_displacement_mm"]+1e-8) or np.any(np.hypot(r,a)>b["max_radial_wall_displacement_mm"]+1e-8) or np.any(np.abs(u)>b["max_diaphragm_displacement_mm"]+1e-8) or not np.allclose(u[:,-1],0,rtol=0,atol=1e-8) or not np.allclose(np.diff(u,axis=1),strains*np.diff(k),rtol=0,atol=1e-8):raise ValueError("Boundary evidence exceeded assumed constraints")
    return True

def run(parent,out,p):
    validate(p);parent=Path(parent);out=Path(out)
    display=p.get("surface_representation")=="MASK_DERIVED_DISPLAY"
    paths={"territories_sha256":parent/"territories.json","atlas_quality_sha256":parent/"quality.json","lobes_mask_sha256":parent.parent/"lung-model/lobes.nii.gz"}
    if not display:paths.update(native_surface_sha256=parent/"surfaces/atlas.glb",surface_quality_sha256=parent/"surfaces/quality.json")
    hashes={k:sha(v) for k,v in paths.items()}
    t=json.loads(paths["territories_sha256"].read_text());q=json.loads(paths["atlas_quality_sha256"].read_text())
    if t.get("schema")!="pulmo.atlas-territories/1" or q.get("schema")!="pulmo.computational-atlas/1" or q.get("ct_sha256")!=t.get("ct_sha256") or q.get("clinical_navigation_allowed") is not False or t.get("source_lobes_sha256")!=hashes["lobes_mask_sha256"] or q.get("sources",{}).get("lobes",{}).get("sha256")!=hashes["lobes_mask_sha256"]:
        raise ValueError("Atlas source mismatch")
    if q.get("assets",{}).get("atlas/territories.json",{}).get("sha256")!=hashes["territories_sha256"]:raise ValueError("Territory inventory mismatch")
    from atlas_pipeline import load_mask
    from atlas_mesh import frame
    a=np.asarray(q["voxel_to_ras_mm"],dtype=float);shape=tuple(q["source_shape"]);transform=frame(shape,a)
    if not display:
        sq=json.loads(paths["surface_quality_sha256"].read_text())
        if sq.get("schema")!="pulmo.atlas-surfaces/1" or sq.get("ct_sha256")!=q["ct_sha256"]:raise ValueError("Surface source mismatch")
        for key,rel in (("native_surface_sha256","atlas/surfaces/atlas.glb"),("surface_quality_sha256","atlas/surfaces/quality.json")):
            if q.get("assets",{}).get(rel,{}).get("sha256")!=hashes[key]:raise ValueError("Atlas inventory mismatch")
        if sq.get("glb")!="atlas.glb" or sq.get("glb_units")!="m" or any(sq.get("layers",{}).get(l,{}).get("state")!="SURFACE_REVIEW_PENDING" or sq["layers"][l].get("source_mask_sha256")!=hashes["lobes_mask_sha256"] for l in LOBES):raise ValueError("Five source native surface layers required")
        if not np.allclose(sq["model_from_ras_mm"],transform,atol=1e-8,rtol=0) or not np.allclose(sq["ras_from_model"],np.linalg.inv(transform),atol=1e-6,rtol=0):raise ValueError("Surface coordinate mismatch")
    labels=load_mask(paths["lobes_mask_sha256"],shape,a,True);g=geometry3(labels,a)
    for i,l in enumerate(LOBES):
        if t["lobar_geometry"]["lobes"][l]["voxels"]!=int(g["counts"][i]):raise ValueError("Lobar occupancy mismatch")
    frames,summary=mechanics(p,g)
    if any(sha(v)!=hashes[k] for k,v in paths.items()):raise ValueError("Source changed during experiment")
    out.mkdir()
    def write(name,obj):
        path=out/name;path.write_text(json.dumps(obj,allow_nan=False,separators=(",",":"))+"\n");return {"sha256":sha(path),"bytes":path.stat().st_size}
    assets={"experiment.json":write("experiment.json",p)}
    if display:
        from r6_motion_surface import build,PROFILE
        assets.update(build(labels,a,out,q["ct_sha256"],hashes["lobes_mask_sha256"],profile=os.environ.get("PULMO_MOTION_DISPLAY_PROFILE",PROFILE)))
        hashes.update(display_surface_sha256=assets["motion-display.glb"]["sha256"],display_quality_sha256=assets["motion-display-quality.json"]["sha256"],surface_representation="MASK_DERIVED_DISPLAY")
    if any(sha(v)!=hashes[k] for k,v in paths.items()):raise ValueError("Source changed during surface derivation")
    report={"schema":SCHEMA,**hashes,"ct_sha256":q["ct_sha256"],"review":"PENDING","clinical_navigation_allowed":False,"lobes":list(LOBES),"parameters":p,
            "model":"Implicit nonlinear reduced-order resistance/volume feedback with continuous 3D kinematic map",
            "source_geometry":{"frame":"RAS_MM","knots_superior_mm":g["knots"].tolist(),"voxel_center_slab_weights":g["weights"].tolist(),"transverse_pivot_RA_mm":g["pivot"].tolist(),
            "acquisition_half_extent_RA_mm":g["half"].tolist(),"model_from_ras_mm":transform.tolist(),"ras_from_model":np.linalg.inv(transform).tolist(),
            "source_mask_samples_ras_mm":dict(zip(LOBES,g["samples"])),"voxel_counts":dict(zip(LOBES,map(int,g["counts"])))},
            "cycle_evidence":cycle_evidence(frames,p),
            "last_cycle":{"frames":frames,"summary":summary,"total_inspired_ml":sum(x["inspired_ml"] for x in summary.values()),"total_expired_ml":sum(x["expired_ml"] for x in summary.values()),"net_volume_drift_ml":sum(x["net_volume_drift_ml"] for x in summary.values()),"limited_frame_count":sum(f["deformation"]["fit_state"]=="LIMITED" for f in frames)},
            "assets":assets,"limitations":[("Source-linked shared-partition or audited legacy fallback display surfaces follow the native-voxel-derived continuous motion map. Display geometry does not feed the solver or replace original masks." if display else "Source-native triangle geometry is rendered through a continuous 3D kinematic map; original meshes are unchanged. Linear interpolation of deformed triangle vertices approximates the analytic field."),
            "Superior-anchored axial displacement and tapered transverse scaling use explicit conservative acquisition-box motion envelopes, not measured chest wall contact or diaphragm mechanics.",
            "Jacobian bounds describe the analytic map; mesh self-intersections, sliding interfaces, stress and tissue properties are not clinically validated.",
            "The mapped voxel-center lobe volume fractions feed an explicitly assumed isotropic effective airway radius/length power law; this is not airway-specific CFD or calibrated mechanics.",
            "Pressure driven five-compartment linear compliance, implicit time integration with bounded nonlinear iteration. Unconverged nonlinear steps are rejected. Final-cycle endpoint volume and flow are independently assessed for descriptive periodicity; transient results are retained and cannot be looped.",
            "Gas reference volume differs from anatomical mask volume; no perfusion dynamics, dead space, gas exchange, or clinical prediction."]}
    if p["boundary"].get("constraint_profile")=="APEX_TO_BASE/1":
        b=p["boundary"];limit=strain_envelope(g["knots"],b)
        d=[f["deformation"] for f in frames]
        report["boundary_evidence"]={"profile":b["constraint_profile"],"axial_strain_limits_by_slab":limit.tolist(),
            "observed_max_lateral_displacement_bound_mm":float(max(abs(m["transverse_R_amplitude"])*g["half"][0] for m in d)),
            "observed_max_AP_displacement_bound_mm":float(max(abs(m["transverse_A_amplitude"])*g["half"][1] for m in d)),
            "observed_max_abs_inferior_displacement_mm":float(max(abs(m["inferior_displacement_mm"]) for m in d)),
            "observed_max_abs_strain_by_slab":np.max(np.abs([m["axial_strain"] for m in d]),axis=0).tolist(),
            "state":"WITHIN_ASSUMED_ENVELOPE","measured_boundary":False}
        verify_boundary_evidence(report)
        report["limitations"].append("AR08 directional transverse caps and apex-to-base axial strain envelope are explicitly assumed, not a segmented thorax, diaphragm, lung sliding, or measured contact. The source acquisition box conservatively bounds transverse excursion. No chest-wall collision test.")
    from r6_network_motion import PROFILE as NETWORK_PROFILE, derive as derive_network_motion, validate_evidence
    profile=os.environ.get("PULMO_NETWORK_MOTION_PROFILE",NETWORK_PROFILE)
    if profile==NETWORK_PROFILE:
        evidence=derive_network_motion(parent,q,labels,a,g,frames)
        validate_evidence(evidence,frames,q.get("assets",{}).get("atlas/network-graph.json",{}).get("sha256"))
        report["network_motion"]=evidence
        report["limitations"].append("AR09–10: network geometry follows the same lung kinematic map; graph metrics are descriptive and not used for airway or vascular resistance feedback.")
    elif profile!="LEGACY":raise ValueError("Unknown network motion profile")
    if any(sha(v)!=hashes[k] for k,v in paths.items()):raise ValueError("Source changed during network motion")
    from r6_interface_motion import PROFILE as INTERFACE_PROFILE, derive as derive_interfaces, validate_evidence as verify_interfaces
    interface_profile=os.environ.get("PULMO_INTERFACE_MOTION_PROFILE",INTERFACE_PROFILE)
    if interface_profile==INTERFACE_PROFILE:
        evidence=derive_interfaces(labels,a,g,frames,hashes["lobes_mask_sha256"])
        verify_interfaces(evidence,report);report["interface_motion"]=evidence
        report["limitations"].append("AR11–12: native label contact areas and prescribed local tangential marker sensitivity, not physical sliding or a mesh contact solve; independent numerical map probes and nested voxel-center sample checks.")
    elif interface_profile!="LEGACY":raise ValueError("Unknown interface motion profile")
    if any(sha(v)!=hashes[k] for k,v in paths.items()):raise ValueError("Source changed during interface motion")
    from r6_temporal_audit import PROFILE as TEMPORAL_PROFILE, derive as derive_temporal, validate_evidence as verify_temporal
    temporal_profile=os.environ.get("PULMO_TEMPORAL_AUDIT_PROFILE",TEMPORAL_PROFILE)
    if temporal_profile==TEMPORAL_PROFILE:
        evidence=derive_temporal(report,g);verify_temporal(evidence,report);report["temporal_audit"]=evidence
        report["limitations"].append("AR13–14: independently reconstructed discrete conservation and two-grid temporal sensitivity; the published primary solution is unchanged. Not an asymptotic convergence proof or clinical validation.")
    elif temporal_profile!="LEGACY":raise ValueError("Unknown temporal audit profile")
    if any(sha(v)!=hashes[k] for k,v in paths.items()):raise ValueError("Source changed during temporal audit")
    write("coupled-respiration-experiment.json",report);return report
