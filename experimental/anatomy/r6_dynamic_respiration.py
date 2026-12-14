"""R6.F34–36: source-linked, reduced-order pressure/volume dynamics and continuous axial kinematics.

No patient calibration, material stress, measured ventilation or paired-CT registration.
"""
import json
import math
from pathlib import Path
import numpy as np
from scipy.optimize import lsq_linear
from regional_twin import LOBES,exact,number,sha
from atlas_territories import grid,validate_labels

SCHEMA="pulmo.dynamic-respiration-experiment/1"
BINS=12
SAMPLES=600
MAX_AXIAL_STRAIN=.35
FIT_TOL=.02  # descriptive residual threshold, never a clinical threshold

def validate(p):
    exact(p,("operator_parameters_attested","parameter_source","period_s","cycles","steps_per_cycle","airway_opening_pressure_Pa","pleural_pressure_swing_Pa","central_resistance_Pa_s_m3","lobes"))
    if p["operator_parameters_attested"] is not True or p["parameter_source"] not in ("ASSUMED_RESEARCH","OPERATOR_REPORTED"):raise ValueError("Explicit research provenance required")
    number(p["period_s"],.5,30);number(p["airway_opening_pressure_Pa"],-3000,3000)
    number(p["pleural_pressure_swing_Pa"],0,3000);number(p["central_resistance_Pa_s_m3"],0,1e10)
    if type(p["cycles"]) is not int or not 1<=p["cycles"]<=8 or type(p["steps_per_cycle"]) is not int or not 40<=p["steps_per_cycle"]<=200:raise ValueError("Time-grid budget")
    exact(p["lobes"],LOBES)
    for r in p["lobes"].values():
        exact(r,("reference_gas_volume_ml","compliance_ml_Pa","resistance_Pa_s_m3","regional_effort_factor"))
        number(r["reference_gas_volume_ml"],10,6000);number(r["compliance_ml_Pa"],.001,20)
        number(r["resistance_Pa_s_m3"],1e3,1e11);number(r["regional_effort_factor"],0,3)

def mechanics(p):
    """Implicit Euler shared central airway + five parallel linear R-C compartments."""
    validate(p)
    rows=[p["lobes"][l] for l in LOBES]
    ref=np.array([r["reference_gas_volume_ml"] for r in rows])*1e-6
    c=np.array([r["compliance_ml_Pa"] for r in rows])*1e-6
    r=np.array([x["resistance_Pa_s_m3"] for x in rows])
    effort=np.array([x["regional_effort_factor"] for x in rows])
    central=p["central_resistance_Pa_s_m3"];opening=p["airway_opening_pressure_Pa"]
    steps=p["steps_per_cycle"];dt=p["period_s"]/steps
    v=np.zeros(5);frames=[]
    for i in range(p["cycles"]*steps+1):
        phase=(i%steps)/steps;pleural=-p["pleural_pressure_swing_Pa"]*(1-math.cos(2*math.pi*phase))/2*effort
        if i:
            prev=v.copy()
            conductance=1/(r+dt/c)
            free=opening-pleural-prev/c
            total=float(np.dot(conductance,free)/(1+central*conductance.sum()))
            q=conductance*(free-central*total)
            v=prev+dt*q
            volume_residual=float(np.max(np.abs(v-prev-dt*q)))
        else:
            conductance=1/r
            total=float(np.dot(conductance,opening-pleural-v/c)/(1+central*conductance.sum()))
            q=conductance*(opening-pleural-v/c-central*total)
            volume_residual=0.
        alv=pleural+v/c;trachea=opening-central*q.sum()
        pressure_residual=float(np.max(np.abs(trachea-alv-r*q)))
        if not np.isfinite(v).all() or not np.isfinite(q).all() or np.any(ref+v<=0) or np.any(ref+v>2*ref) or pressure_residual>1e-7*max(1.,abs(opening),float(np.max(np.abs(alv)))) or volume_residual>1e-12:raise ValueError("Model exceeded positive-volume or conservation bounds")
        if i>=(p["cycles"]-1)*steps:
            frames.append({"time_s":(i-(p["cycles"]-1)*steps)*dt,"pressure_trachea_Pa":float(trachea),"total_flow_L_s":float(q.sum()*1000),
                "pleural_pressure_Pa":pleural.tolist(),"alveolar_pressure_Pa":alv.tolist(),
                "volume_ml":((ref+v)*1e6).tolist(),"volume_change_fraction":(v/ref).tolist(),
                "flow_L_s":(q*1000).tolist(),"pressure_balance_residual_Pa":pressure_residual,"volume_balance_residual_m3":volume_residual})
    # Backward Euler flow integrals use end-of-step values; exclude first frame.
    flows=np.array([f["flow_L_s"] for f in frames[1:]])
    inspired=np.maximum(flows,0).sum(axis=0)*dt*1000
    expired=np.maximum(-flows,0).sum(axis=0)*dt*1000
    volumes=np.array([f["volume_ml"] for f in frames]);drift=volumes[-1]-volumes[0]
    if not np.allclose(inspired-expired,drift,atol=1e-8,rtol=1e-8):raise ValueError("Cycle volume balance failure")
    summary={l:{"inspired_ml":float(inspired[i]),"expired_ml":float(expired[i]),"net_volume_drift_ml":float(drift[i]),
                "volume_excursion_ml":float(np.ptp(volumes[:,i])),
                "inspired_share":float(inspired[i]/inspired.sum()) if inspired.sum()>0 else None,
                "time_constant_s":float(r[i]*c[i])} for i,l in enumerate(LOBES)}
    return frames,summary

def geometry(labels,affine):
    """Native voxel-center occupancy in common RAS-S slabs and bounded source samples."""
    a,_=grid(labels.shape,affine);validate_labels(labels)
    counts=np.bincount(labels.ravel(),minlength=6)[1:]
    if (counts<=0).any():raise ValueError("Five nonempty lobar masks required")
    # Bounding box of all labeled voxels in RAS superior coordinate, including voxel half extent.
    low=math.inf;high=-math.inf
    for k in range(labels.shape[2]):
        x,y=np.nonzero(labels[:,:,k])
        if len(x):
            z=a[2,0]*x+a[2,1]*y+a[2,2]*k+a[2,3]
            low=min(low,float(z.min()));high=max(high,float(z.max()))
    half=float(np.abs(a[2,:3]).sum()/2)
    knots=np.linspace(low-half,high+half,BINS+1)
    if np.any(np.diff(knots)<=0):raise ValueError("Invalid superior span")
    hist=np.zeros((5,BINS),dtype=np.int64);seen=np.zeros(5,dtype=np.int64)
    targets=[np.linspace(0,n-1,min(SAMPLES,int(n)),dtype=np.int64) for n in counts]
    samples=[[] for _ in LOBES]
    for k in range(labels.shape[2]):
        x,y=np.nonzero(labels[:,:,k])
        if not len(x):continue
        lab=labels[x,y,k]
        z=a[2,0]*x+a[2,1]*y+a[2,2]*k+a[2,3]
        slab=np.clip(np.searchsorted(knots,z,side="right")-1,0,BINS-1)
        hist+=np.bincount((lab.astype(int)-1)*BINS+slab,minlength=5*BINS).reshape(5,BINS)
        for i in range(5):
            loc=np.flatnonzero(lab==i+1);n=len(loc)
            ranks=targets[i][(targets[i]>=seen[i])&(targets[i]<seen[i]+n)]-seen[i]
            if len(ranks):
                idx=loc[ranks];ijk=np.column_stack((x[idx],y[idx],np.full(len(idx),k)))
                samples[i].extend((ijk@a[:3,:3].T+a[:3,3]).tolist())
            seen[i]+=n
    if not np.array_equal(hist.sum(axis=1),counts):raise ValueError("Lobar occupancy mismatch")
    return knots,hist/counts[:,None],samples,counts

def fit(knots,weights,target):
    """One continuous, monotone RAS-S map shared by all lobes, superior boundary fixed."""
    target=np.asarray(target,dtype=float)
    if target.shape!=(5,) or not np.isfinite(target).all():raise ValueError("Invalid target deformation")
    # regularized bounded fit; equal lobe weights and fixed regularization, no geometric calibration claim
    d=np.diff(np.eye(BINS),axis=0)
    design=np.vstack((weights,.06*d,.005*np.eye(BINS)))
    result=lsq_linear(design,np.r_[target,np.zeros(BINS-1+BINS)],bounds=(-MAX_AXIAL_STRAIN,MAX_AXIAL_STRAIN),tol=1e-10)
    if not result.success or not np.isfinite(result.x).all():raise ValueError("Deformation fit failed")
    strain=result.x;delta=weights@strain;u=np.zeros(BINS+1)
    u[:-1]=-np.cumsum((strain*np.diff(knots))[::-1])[::-1]
    error=delta-target
    return {"axial_displacement_mm":u.tolist(),"axial_strain":strain.tolist(),"jacobian_min":float((1+strain).min()),"jacobian_max":float((1+strain).max()),
            "target_volume_fraction":target.tolist(),"achieved_voxel_center_volume_fraction":delta.tolist(),"residual_fraction":error.tolist(),
            "max_abs_residual_fraction":float(np.max(np.abs(error))),"fit_state":"LIMITED" if np.max(np.abs(error))>FIT_TOL else "WITHIN_DESCRIPTIVE_TOLERANCE"}

def run(parent,out,p):
    validate(p)
    parent=Path(parent);out=Path(out)
    territory_path=parent/"territories.json";territory_sha=sha(territory_path);territory=json.loads(territory_path.read_text())
    quality_path=parent/"quality.json";quality_sha=sha(quality_path);quality=json.loads(quality_path.read_text())
    mask=parent.parent/"lung-model"/"lobes.nii.gz";mask_sha=sha(mask)
    if territory.get("schema")!="pulmo.atlas-territories/1" or quality.get("schema")!="pulmo.computational-atlas/1" or territory.get("ct_sha256")!=quality.get("ct_sha256") or territory.get("source_lobes_sha256")!=mask_sha or quality.get("sources",{}).get("lobes",{}).get("sha256")!=mask_sha or quality.get("assets",{}).get("atlas/territories.json",{}).get("sha256")!=territory_sha or quality.get("clinical_navigation_allowed") is not False:
        raise ValueError("Atlas source mismatch")
    from atlas_pipeline import load_mask
    a=np.asarray(quality["voxel_to_ras_mm"],dtype=float)
    labels=load_mask(mask,tuple(quality["source_shape"]),a,True)
    knots,weights,samples,counts=geometry(labels,a)
    for i,l in enumerate(LOBES):
        if territory["lobar_geometry"]["lobes"][l]["voxels"]!=int(counts[i]):raise ValueError("Lobar occupancy source mismatch")
    frames,summary=mechanics(p)
    for f in frames:f["deformation"]=fit(knots,weights,f["volume_change_fraction"])
    if sha(mask)!=mask_sha or sha(territory_path)!=territory_sha or sha(quality_path)!=quality_sha:raise ValueError("Source changed during experiment")
    out.mkdir()
    def write(name,obj):
        path=out/name;path.write_text(json.dumps(obj,allow_nan=False,separators=(",",":"))+"\n");return {"sha256":sha(path),"bytes":path.stat().st_size}
    assets={"experiment.json":write("experiment.json",p)}
    report={"schema":SCHEMA,"territories_sha256":territory_sha,"atlas_quality_sha256":quality_sha,"lobes_mask_sha256":mask_sha,"ct_sha256":quality["ct_sha256"],
            "review":"PENDING","clinical_navigation_allowed":False,"parameter_source":p["parameter_source"],"lobes":list(LOBES),"parameters":p,
            "model":"Shared central resistance and five linear pressure-volume compartments; continuous bounded axial kinematic candidate",
            "source_geometry":{"frame":"RAS_MM","knots_superior_mm":knots.tolist(),"voxel_center_slab_weights":weights.tolist(),
            "source_mask_samples_ras_mm":dict(zip(LOBES,samples)),"voxel_counts":dict(zip(LOBES,map(int,counts))),"axial_strain_limit":MAX_AXIAL_STRAIN,"descriptive_residual_tolerance":FIT_TOL},
            "last_cycle":{"frames":frames,"summary":summary,"total_inspired_ml":sum(x["inspired_ml"] for x in summary.values()),"total_expired_ml":sum(x["expired_ml"] for x in summary.values()),"net_volume_drift_ml":sum(x["net_volume_drift_ml"] for x in summary.values()),"limited_frame_count":sum(f["deformation"]["fit_state"]=="LIMITED" for f in frames)},
            "assets":assets,"limitations":["Reference gas volumes, compliances, airway resistances and effort are explicit assumptions; no CT calibration.",
            "All pressures are deviations from a chosen reference. Linear compliance, sinusoidal prescribed effort and implicit Euler; initial volume offset is zero, final cycle may not be periodic.",
            "Kinematic target is modeled gas-volume change fraction applied as a hypothesis to mask volume; mask volume is not gas volume.",
            "Shared continuous RAS-S map fixes the superior extent, does not move R/A, and uses voxel-center slab occupancy; no measured diaphragm displacement, sliding interfaces or tissue constitutive stress.",
            "Limited fitting is explicit; mapped geometry never feeds back into the fixed-resistance circuit. Samples are mask voxels, not a deformed surface mesh.",
            "Inspired volume is bulk airway flow, not alveolar fresh ventilation. No dead space, perfusion dynamics, gas exchange, or clinical prediction."]}
    write("dynamic-respiration-experiment.json",report);return report
