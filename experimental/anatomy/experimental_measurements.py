"""Offline physical measurement processing; no hardware driver or inferred calibration.
Clock relation is affine, fitted to explicitly paired synchronization events.
"""
import numpy as np

UNITS={"pressure":"Pa","flow":"m3/s","force":"N","displacement":"mm","acceleration":"m/s2","volume":"m3"}

def calibrate(raw_time_s,raw_values,*,quantity,raw_unit,gain_SI_per_raw_unit,offset_SI,
              calibration_id,valid_raw_range,clock_anchors,max_clock_residual_s,max_clock_drift_ppm):
    t=np.asarray(raw_time_s,dtype=float);v=np.asarray(raw_values,dtype=float)
    if t.ndim!=1 or not 3<=len(t)<=200000 or v.shape!=t.shape or not np.isfinite(t).all() or not np.isfinite(v).all() or np.any(np.diff(t)<=0):
        raise ValueError("Finite strictly increasing sensor samples required")
    if quantity not in UNITS or any(not isinstance(s,str) or not s.strip() or len(s)>128 for s in (raw_unit,calibration_id)):
        raise ValueError("Explicit quantity, raw unit and calibration identity required")
    limits=np.asarray(valid_raw_range,dtype=float)
    if limits.shape!=(2,) or not np.isfinite(limits).all() or limits[0]>=limits[1] or not np.isfinite([gain_SI_per_raw_unit,offset_SI]).all() or gain_SI_per_raw_unit==0:
        raise ValueError("Explicit valid calibration range and conversion required")
    if not np.isfinite([max_clock_residual_s,max_clock_drift_ppm]).all() or not 1e-7<=max_clock_residual_s<=1 or not 0<max_clock_drift_ppm<=10000:
        raise ValueError("Explicit clock tolerances required")
    anchors=np.asarray(clock_anchors,dtype=float)
    if anchors.ndim!=2 or anchors.shape[1]!=2 or not 3<=len(anchors)<=100 or not np.isfinite(anchors).all() or np.any(np.diff(anchors,axis=0)<=0) or anchors[0,0]<t[0] or anchors[-1,0]>t[-1]:
        raise ValueError("At least three ordered paired clock anchors inside recording required")
    # Center both clocks to avoid absolute timestamp cancellation in regression.
    x=anchors[:,0]-anchors[0,0];y=anchors[:,1]-anchors[0,1]
    xc=x-x.mean();yc=y-y.mean()
    rate=float(xc@yc/(xc@xc));offset=float(y.mean()-rate*x.mean())
    residual=rate*x+offset-y;drift=(rate-1)*1e6
    if rate<=0 or abs(drift)>max_clock_drift_ppm or np.max(np.abs(residual))>max_clock_residual_s:
        raise ValueError("Clock alignment exceeds explicit tolerance")
    aligned=anchors[0,1]+offset+rate*(t-anchors[0,0])
    calibrated=v*gain_SI_per_raw_unit+offset_SI
    valid=(t>=anchors[0,0])&(t<=anchors[-1,0])&(v>=limits[0])&(v<=limits[1])
    if not np.isfinite(aligned).all() or not np.isfinite(calibrated).all() or np.any(np.diff(aligned)<=0) or valid.sum()<3:
        raise ValueError("Insufficient valid calibrated and synchronized samples")
    return {"raw_time_s":t,"raw_values":v,"aligned_time_s":aligned,"calibrated_values":calibrated,
            "valid_mask":valid.astype(np.uint8)},{"quantity":quantity,"unit":UNITS[quantity],"raw_unit":raw_unit,
        "calibration_id":calibration_id,"samples":len(t),"valid_samples":int(valid.sum()),
        "clock_rate":rate,"clock_drift_ppm":drift,"clock_anchor_max_residual_s":float(np.max(np.abs(residual))),
        "clock_anchor_rms_residual_s":float(np.sqrt(np.mean(residual**2))),
        "outside_anchor_support":int(np.count_nonzero((t<anchors[0,0])|(t>anchors[-1,0]))),
        "outside_calibration_range":int(np.count_nonzero((v<limits[0])|(v>limits[1]))),
        "max_raw_sample_gap_s":float(np.diff(t).max()),"calibration_verified_independently":False}

def compare(measurements,simulation_time_s,simulation_values,*,max_model_gap_s,measurement_sigma):
    t=np.asarray(measurements["aligned_time_s"],dtype=float);v=np.asarray(measurements["calibrated_values"],dtype=float)
    valid=np.asarray(measurements["valid_mask"])
    s=np.asarray(simulation_time_s,dtype=float);p=np.asarray(simulation_values,dtype=float)
    if s.ndim!=1 or not 2<=len(s)<=200000 or p.shape!=s.shape or not np.isfinite(s).all() or not np.isfinite(p).all() or np.any(np.diff(s)<=0):
        raise ValueError("Valid model time series required")
    if t.ndim!=1 or v.shape!=t.shape or valid.shape!=t.shape or not np.isfinite(t).all() or not np.isfinite(v).all() or np.any(np.diff(t)<=0) or not np.all((valid==0)|(valid==1)):
        raise ValueError("Invalid measurement record")
    if not np.isfinite([max_model_gap_s,measurement_sigma]).all() or max_model_gap_s<=0 or measurement_sigma<=0:
        raise ValueError("Explicit gap and measurement uncertainty scales required")
    right=np.searchsorted(s,t,side="left");r=np.clip(right,1,len(s)-1);l=r-1
    exact=(right<len(s))&(s[np.minimum(right,len(s)-1)]==t)
    keep=valid.astype(bool)&(t>=s[0])&(t<=s[-1])&(exact|((s[r]-s[l])<=max_model_gap_s))
    if keep.sum()<3:raise ValueError("Insufficient overlapping valid measurement samples")
    pred=np.interp(t[keep],s,p);obs=v[keep];error=pred-obs
    return {"comparison_time_s":t[keep],"observed":obs,"predicted":pred,"residual":error,
       "comparison_valid_mask":keep.astype(np.uint8)},{"compared_samples":int(keep.sum()),
       "measurement_samples_excluded":int(len(t)-keep.sum()),"bias_model_minus_measurement":float(error.mean()),
       "RMSE":float(np.sqrt(np.mean(error**2))),"MAE":float(np.mean(np.abs(error))),
       "max_absolute_error":float(np.max(np.abs(error))),"weighted_RMSE":float(np.sqrt(np.mean((error/measurement_sigma)**2))),
       "measurement_sigma":float(measurement_sigma),"sample_weighting":"equal weights per retained sample",
       "limitations":["No extrapolation or interpolation across oversized model gaps","Clock fit uses independent operator-supplied anchor pairs, not model-error minimization",
         "Calibration coefficients and uncertainty are operator supplied","Comparison is not independent clinical validation"]}
