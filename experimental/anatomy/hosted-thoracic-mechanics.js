/* LL.2.1 — independent, deterministic, reduced-order thoracic mechanics.
 * All parameters are explicit ASSUMED_RESEARCH values. No CT, diagnosis, ECG or clinical calibration.
 * Respiration: L, cm, cmH2O, s. Circulation: mL, mmHg, s. Virtual forces: cmH2O L/cm.
 */
(function(root,factory){const api=factory();if(typeof module==="object"&&module.exports)module.exports=api;else root.PulmoThoracicMechanics=api;})(globalThis,function(){
"use strict";
const SCHEMA="pulmo.thoracic-mechanics/1",CMH2O_PER_MMHG=1.35951,NAMES=["RV","PA","PV","LV","SA","SV"],SIDES=["left","right"],SAMPLES=120, WARMUP=4, DISPLAY=2;
const sum=v=>v.reduce((a,b)=>a+b,0),absmax=v=>Math.max(...v.map(Math.abs)),clamp=(x,a,b)=>Math.max(a,Math.min(b,x));
const defaults=()=>({
 parameter_source:"ASSUMED_RESEARCH",period_s:4,inspiration_fraction:.4,heart_rate_bpm:72,cardiac_coupling:1,central_airway_resistance:1.0,
 left:{reference_gas_L:2,lung_elastance:7,airway_resistance:3,packing_elastance:22,contact_elastance:40,clearance_L:.035,diaphragm_area_L_cm:.24,wall_area_L_cm:.32,diaphragm_stiffness:1.6,diaphragm_damping:.45,wall_stiffness:3.1,wall_damping:.6,diaphragm_drive:4.2,wall_drive:1.6,diaphragm_min_cm:-.45,diaphragm_max_cm:2.1,wall_min_cm:-.25,wall_max_cm:.9},
 right:{reference_gas_L:2,lung_elastance:7.5,airway_resistance:3,packing_elastance:22,contact_elastance:40,clearance_L:.035,diaphragm_area_L_cm:.24,wall_area_L_cm:.32,diaphragm_stiffness:1.6,diaphragm_damping:.45,wall_stiffness:3.1,wall_damping:.6,diaphragm_drive:4.2,wall_drive:1.6,diaphragm_min_cm:-.45,diaphragm_max_cm:2.1,wall_min_cm:-.25,wall_max_cm:.9},
 circulation:{initial_volume_ml:[115,450,500,120,820,3100],unstressed_volume_ml:[15,100,200,10,700,2000],passive_elastance_mmHg_ml:[.03,.04,.026,.06,.8,.009],RV_peak_elastance: .65,LV_peak_elastance:2.2,systolic_fraction:.34,resistance_mmHg_s_ml:[.035,.10,.035,.025,1.1,.035]},
});
function number(v,lo,hi,k){if(typeof v!=="number"||!Number.isFinite(v)||v<lo||v>hi)throw Error("Invalid parameter: "+k+" ("+lo+"–"+hi+")");return v;}
function exact(x,keys,label){if(!x||typeof x!=="object"||Array.isArray(x)||Object.keys(x).length!==keys.length||keys.some(k=>!Object.hasOwn(x,k)))throw Error("Invalid "+label+" parameters");}
function validate(p){const def=defaults();exact(p,Object.keys(def),"model");if(p.parameter_source!=="ASSUMED_RESEARCH")throw Error("Only assumed research parameters are supported");
 for(const [k,lo,hi] of [["period_s",2,8],["inspiration_fraction",.2,.7],["heart_rate_bpm",45,150],["cardiac_coupling",0,1],["central_airway_resistance",.1,5]])number(p[k],lo,hi,k);
 for(const side of SIDES){const s=p[side];exact(s,Object.keys(def[side]),side);
 for(const [k,lo,hi] of [["reference_gas_L",.8,4],["lung_elastance",3,25],["airway_resistance",1,15],["packing_elastance",8,45],["contact_elastance",0,80],["clearance_L",0,.2],["diaphragm_area_L_cm",.1,.5],["wall_area_L_cm",.1,.6],["diaphragm_stiffness",.5,8],["diaphragm_damping",.2,2],["wall_stiffness",.8,10],["wall_damping",.2,3],["diaphragm_drive",0,8],["wall_drive",0,5],["diaphragm_min_cm",-1,0],["diaphragm_max_cm",.2,3],["wall_min_cm",-.7,0],["wall_max_cm",.1,1.5]])number(s[k],lo,hi,side+"."+k);}
 const c=p.circulation;exact(c,Object.keys(def.circulation),"circulation");for(const [k,lo,hi] of [["initial_volume_ml",20,5000],["unstressed_volume_ml",0,4500],["passive_elastance_mmHg_ml",.003,2],["resistance_mmHg_s_ml",.015,3]]){if(!Array.isArray(c[k])||c[k].length!==6)throw Error("Invalid "+k);c[k].forEach((v,i)=>number(v,lo,hi,k+"."+i));}
 for(let i=0;i<6;i++)if(c.initial_volume_ml[i]<=c.unstressed_volume_ml[i])throw Error("Initial stressed volume must be positive");
 number(c.RV_peak_elastance,c.passive_elastance_mmHg_ml[0],1.2,"RV peak elastance");number(c.LV_peak_elastance,c.passive_elastance_mmHg_ml[3],3.5,"LV peak elastance");number(c.systolic_fraction,.2,.55,"systolic fraction");
 return true;}
function phase(t,period){return ((t%period)+period)%period/period;}
function respiratoryActivation(t,p){const ph=phase(t,p.period_s);return .5*(1-Math.cos(Math.PI*(ph<=p.inspiration_fraction?ph/p.inspiration_fraction:1+(ph-p.inspiration_fraction)/(1-p.inspiration_fraction))));}
function ventricularActivation(t,p){const ph=phase(t,60/p.heart_rate_bpm);return ph<p.circulation.systolic_fraction?Math.sin(Math.PI*ph/p.circulation.systolic_fraction)**2:0;}
function init(p){return {gas:SIDES.map(s=>p[s].reference_gas_L),d:[0,0],w:[0,0],blood:p.circulation.initial_volume_ml.slice()};}
function instant(t,x,p){
 const drive=respiratoryActivation(t,p),heart=ventricularActivation(t,p),c=p.circulation;
 // The entire heart/pulmonary vascular volume perturbation occupies effective thoracic space.
 // Equal allocation is an explicit assumption, not right/left vascular localization.
 const actualThoracicBloodChange_L=(sum(x.blood.slice(0,4))-sum(c.initial_volume_ml.slice(0,4)))/1000,thoracicBloodChange_L=actualThoracicBloodChange_L*p.cardiac_coupling;
 const sides=SIDES.map((name,i)=>{const s=p[name],gas=x.gas[i]-s.reference_gas_L,cavity=s.diaphragm_area_L_cm*x.d[i]+s.wall_area_L_cm*x.w[i],mismatch=gas+.5*thoracicBloodChange_L-cavity,gap=s.clearance_L-mismatch,compression=Math.max(0,-gap),contact=s.contact_elastance*compression,pleural=s.packing_elastance*mismatch+contact,alv=pleural+s.lung_elastance*gas;
  const diaphragmForce=s.diaphragm_drive*drive+s.diaphragm_area_L_cm*pleural-s.diaphragm_stiffness*x.d[i],wallForce=s.wall_drive*drive+s.wall_area_L_cm*pleural-s.wall_stiffness*x.w[i];
  return {gas_L:x.gas[i],gas_change_L:gas,cavity_change_L:cavity,blood_share_L:.5*thoracicBloodChange_L,pleural_cmH2O:pleural,alv_cmH2O:alv,gap_L:gap,compression_L:compression,contact_cmH2O:contact,diaphragm_cm:x.d[i],wall_cm:x.w[i],diaphragm_F:diaphragmForce,wall_F:wallForce};});
 const conductance=SIDES.map(s=>1/p[s].airway_resistance),tracheal=-p.central_airway_resistance*sum(sides.map((s,i)=>-s.alv_cmH2O*conductance[i]))/(1+p.central_airway_resistance*sum(conductance));
 for(let i=0;i<2;i++)sides[i].flow_L_s=(tracheal-sides[i].alv_cmH2O)*conductance[i];
 const intrathoracicExternalPressure=p.cardiac_coupling===0?0:p.cardiac_coupling*sum(sides.map(s=>s.pleural_cmH2O))/2/CMH2O_PER_MMHG;
 const E=c.passive_elastance_mmHg_ml.slice();E[0]+=heart*(c.RV_peak_elastance-E[0]);E[3]+=heart*(c.LV_peak_elastance-E[3]);
 const pressures=x.blood.map((v,i)=>E[i]*(v-c.unstressed_volume_ml[i])+(i<4?intrathoracicExternalPressure:0));
 // Directed topology: RV->PA->PV->LV->SA->SV->RV. Ideal one-way valves at ventricular ports.
 const flows=pressures.map((v,i)=>{const q=(v-pressures[(i+1)%6])/c.resistance_mmHg_s_ml[i];return [0,2,3,5].includes(i)?Math.max(0,q):q;});
 return {time_s:t,drive,heart_activation:heart,respiratory_phase:phase(t,p.period_s),cardiac_phase:phase(t,60/p.heart_rate_bpm),thoracic_blood_change_L:actualThoracicBloodChange_L,effective_coupled_blood_change_L:thoracicBloodChange_L,tracheal_cmH2O:tracheal,bulk_airflow_L_s:sum(sides.map(s=>s.flow_L_s)),gas_L:sum(x.gas),sides,cardiac:{external_mmHg:intrathoracicExternalPressure,volume_ml:x.blood.slice(),pressure_mmHg:pressures,elastance_mmHg_ml:E,flow_ml_s:flows,pulmonary_flow_ml_s:flows[1],aortic_flow_ml_s:flows[3],venous_return_ml_s:flows[5]}};
}
function constrainedStep(pos,F,B,lo,hi,dt){const trial=pos+dt*F/B,next=clamp(trial,lo,hi),reaction=B*(next-trial)/dt;return {next,reaction,violation:Math.max(0,lo-next,next-hi),balance:Math.abs(B*(next-pos)/dt-F-reaction)};}
function atStop(pos,F,lo,hi){return pos<=lo+1e-10&&F<0?-F:pos>=hi-1e-10&&F>0?-F:0;}
function auditFrame(o,p){for(const [i,s] of o.sides.entries()){const q=p[SIDES[i]];s.diaphragm_reaction=atStop(s.diaphragm_cm,s.diaphragm_F,q.diaphragm_min_cm,q.diaphragm_max_cm);s.wall_reaction=atStop(s.wall_cm,s.wall_F,q.wall_min_cm,q.wall_max_cm);}return o;}
function solve(p,{refinement=1}={}){
 validate(p);if(![1,2].includes(refinement))throw Error("Invalid refinement");const substeps=Math.ceil(p.period_s/SAMPLES/.002)*refinement,dt=p.period_s/(SAMPLES*substeps),steps=(WARMUP+DISPLAY)*SAMPLES*substeps,first=WARMUP*SAMPLES*substeps;
 const x=init(p),initialBlood=sum(x.blood),initialGas=x.gas.slice(),integrated=[0,0],frames=[];
 const a={dt_s:dt,steps,integrated_net_air_L:0,max_air_balance_L:0,max_blood_drift_ml:0,max_tracheal_pressure_residual_cmH2O:0,max_airway_pressure_residual_cmH2O:0,min_valve_flow_ml_s:Infinity,min_contact_pressure_cmH2O:Infinity,max_hard_stop_violation_cm:0,max_stop_force_balance:0,max_stop_sign_violation:0,max_packing_compression_L:0,min_gas_L:Infinity,min_blood_ml:Infinity,contact_steps:0,stop_steps:0};
 for(let k=0;k<=steps;k++){
  const t=k*dt,o=instant(t,x,p);
  if(![...x.gas,...x.d,...x.w,...x.blood,...o.cardiac.pressure_mmHg,...o.cardiac.flow_ml_s,...o.sides.flatMap(s=>Object.values(s))].every(Number.isFinite))throw Error("Nonfinite state; scenario rejected");
  if(Math.min(...x.gas)<=0||Math.min(...x.blood)<=0||Math.max(...x.blood)>initialBlood||Math.max(...x.gas)>12||absmax(o.cardiac.pressure_mmHg)>500||absmax(o.sides.map(s=>s.pleural_cmH2O))>100)throw Error("State outside numerical domain; scenario rejected");
  a.max_tracheal_pressure_residual_cmH2O=Math.max(a.max_tracheal_pressure_residual_cmH2O,Math.abs(o.tracheal_cmH2O+p.central_airway_resistance*o.bulk_airflow_L_s));a.max_airway_pressure_residual_cmH2O=Math.max(a.max_airway_pressure_residual_cmH2O,...o.sides.map((s,i)=>Math.abs(o.tracheal_cmH2O-s.alv_cmH2O-p[SIDES[i]].airway_resistance*s.flow_L_s)));a.min_valve_flow_ml_s=Math.min(a.min_valve_flow_ml_s,...[0,2,3,5].map(i=>o.cardiac.flow_ml_s[i]));a.min_contact_pressure_cmH2O=Math.min(a.min_contact_pressure_cmH2O,...o.sides.map(s=>s.contact_cmH2O));a.min_gas_L=Math.min(a.min_gas_L,...x.gas);a.min_blood_ml=Math.min(a.min_blood_ml,...x.blood);a.max_blood_drift_ml=Math.max(a.max_blood_drift_ml,Math.abs(sum(x.blood)-initialBlood));a.max_air_balance_L=Math.max(a.max_air_balance_L,...x.gas.map((v,i)=>Math.abs(v-initialGas[i]-integrated[i])));a.max_packing_compression_L=Math.max(a.max_packing_compression_L,...o.sides.map(s=>s.compression_L));
  if(k>=first&&k%substeps===0){const f=auditFrame(o,p);f.elapsed_s=(k-first)*dt;frames.push(f);}
  if(k===steps)break;
  let hit=false,contact=false;
  for(let i=0;i<2;i++){const q=p[SIDES[i]],s=o.sides[i];contact||=s.compression_L>0;const dd=constrainedStep(x.d[i],s.diaphragm_F,q.diaphragm_damping,q.diaphragm_min_cm,q.diaphragm_max_cm,dt),ww=constrainedStep(x.w[i],s.wall_F,q.wall_damping,q.wall_min_cm,q.wall_max_cm,dt);
   for(const [v,lo,hi] of [[dd,q.diaphragm_min_cm,q.diaphragm_max_cm],[ww,q.wall_min_cm,q.wall_max_cm]]){a.max_hard_stop_violation_cm=Math.max(a.max_hard_stop_violation_cm,v.violation);a.max_stop_force_balance=Math.max(a.max_stop_force_balance,v.balance);const invalid=v.reaction>1e-10&&Math.abs(v.next-lo)>1e-10||v.reaction< -1e-10&&Math.abs(v.next-hi)>1e-10;a.max_stop_sign_violation=Math.max(a.max_stop_sign_violation,invalid?Math.abs(v.reaction):0);hit||=Math.abs(v.reaction)>1e-10;}
   x.d[i]=dd.next;x.w[i]=ww.next;const delta=dt*s.flow_L_s;x.gas[i]+=delta;integrated[i]+=delta;}
  if(hit)a.stop_steps++;if(contact)a.contact_steps++;
  const flow=o.cardiac.flow_ml_s;for(let i=0;i<6;i++)x.blood[i]+=dt*(flow[(i+5)%6]-flow[i]);
 }
 a.integrated_net_air_L=sum(integrated);a.initial_total_blood_ml=initialBlood;a.final_total_blood_ml=sum(x.blood);
 a.state=a.max_air_balance_L<1e-8&&a.max_blood_drift_ml<1e-6&&a.max_hard_stop_violation_cm<=1e-10&&a.max_stop_force_balance<1e-8&&a.max_stop_sign_violation<1e-9&&a.max_tracheal_pressure_residual_cmH2O<1e-9&&a.max_airway_pressure_residual_cmH2O<1e-9&&a.min_valve_flow_ml_s>=0&&a.min_contact_pressure_cmH2O>=0?"PASS":"FAIL";
 if(a.state!=="PASS")throw Error("Conservation or mechanical-stop audit failed");return {frames,audit:a};
}
function refine(coarse,fine){if(coarse.frames.length!==fine.frames.length)throw Error("Time grids do not match");const err={gas_L:0,diaphragm_cm:0,wall_cm:0,pleural_cmH2O:0,cardiac_pressure_mmHg:0,blood_ml:0};for(let i=0;i<fine.frames.length;i++){const a=coarse.frames[i],b=fine.frames[i];if(Math.abs(a.elapsed_s-b.elapsed_s)>1e-9)throw Error("Time grids do not match");err.gas_L=Math.max(err.gas_L,Math.abs(a.gas_L-b.gas_L));for(let j=0;j<2;j++)for(const k of ["diaphragm_cm","wall_cm","pleural_cmH2O"])err[k]=Math.max(err[k],Math.abs(a.sides[j][k]-b.sides[j][k]));for(let j=0;j<6;j++){err.cardiac_pressure_mmHg=Math.max(err.cardiac_pressure_mmHg,Math.abs(a.cardiac.pressure_mmHg[j]-b.cardiac.pressure_mmHg[j]));err.blood_ml=Math.max(err.blood_ml,Math.abs(a.cardiac.volume_ml[j]-b.cardiac.volume_ml[j]));}}
 const tolerance={gas_L:.015,diaphragm_cm:.04,wall_cm:.04,pleural_cmH2O:.25,cardiac_pressure_mmHg:2,blood_ml:3};return {state:Object.keys(err).every(k=>err[k]<=tolerance[k])?"WITHIN_NUMERICAL_GUARD":"REFINEMENT_REVIEW_REQUIRED",max_abs_difference:err,technical_tolerance:tolerance,coarse_dt_s:coarse.audit.dt_s,fine_dt_s:fine.audit.dt_s};}
function stats(r,p){const f=r.frames,range=fn=>{const a=f.map(fn);return {min:Math.min(...a),max:Math.max(...a)};},avg=fn=>{let s=0;for(let i=1;i<f.length;i++)s+=(fn(f[i])+fn(f[i-1]))*.5*(f[i].elapsed_s-f[i-1].elapsed_s);return s/f.at(-1).elapsed_s;};return {gas_range_L:range(x=>x.gas_L),pulmonary_flow_mean_L_min:avg(x=>x.cardiac.pulmonary_flow_ml_s)*.06,aortic_flow_mean_L_min:avg(x=>x.cardiac.aortic_flow_ml_s)*.06,venous_return_mean_L_min:avg(x=>x.cardiac.venous_return_ml_s)*.06,pleural_range_cmH2O:range(x=>sum(x.sides.map(s=>s.pleural_cmH2O))/2),thoracic_blood_range_L:range(x=>x.thoracic_blood_change_L),sides:SIDES.map((s,i)=>({name:s,diaphragm_range_cm:range(x=>x.sides[i].diaphragm_cm),wall_range_cm:range(x=>x.sides[i].wall_cm),peak_contact_cmH2O:range(x=>x.sides[i].contact_cmH2O).max}))};}
function experiment(params){validate(params);const p=JSON.parse(JSON.stringify(params));const coarse=solve(p),fine=solve(p,{refinement:2}),uncoupled={...p,cardiac_coupling:0},control=p.cardiac_coupling===0?fine:solve(uncoupled,{refinement:2}),controlCoarse=p.cardiac_coupling===0?coarse:solve(uncoupled);
 const metrics=stats(fine,p),controlMetrics=stats(control,uncoupled);
 return {schema:SCHEMA,classification:"MODELED_ASSUMED_RESEARCH",clinical_validation:false,clinical_navigation_allowed:false,source_geometry:null,parameters:p,control_parameters:uncoupled,warmup_breaths:WARMUP,displayed_breaths:DISPLAY,primary:fine,control,coarse_audit:coarse.audit,control_coarse_audit:controlCoarse.audit,refinement:refine(coarse,fine),control_refinement:refine(controlCoarse,control),summary:metrics,control_summary:controlMetrics,limitations:["Independent bilateral lumped model. No patient measurements, segmented diaphragm, ribs, pleura, heart or contact geometry.","Pleural pressure is a baseline-relative effective packing pressure plus a unilateral compression penalty. Compression is not a measured pleural gap or an exact collision test.","Hemidiaphragm and wall degrees of freedom are overdamped force-balance coordinates with projected hard travel stops, not finite-element tissue mechanics.","Six closed-loop blood compartments, ideal valves and time-varying ventricular elastance. Intrathoracic pressure affects blood pressures; thoracic blood-volume change affects respiratory packing; no electrophysiology, regional vascular geometry, gas exchange, or in-vivo calibration.","Two displayed breaths after four warm-up breaths; no assumption of periodic cardiac/respiratory endpoints. Two-grid checks are numerical only."]};}
return {SCHEMA,defaults,validate,respiratoryActivation,ventricularActivation,instant,constrainedStep,solve,refine,experiment,NAMES,SIDES};
});
