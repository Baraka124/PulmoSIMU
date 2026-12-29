import {makeBed} from './dt06-coupled.mjs';
import {referenceNetwork,PROFILE,LOBES} from './dt08-coupled-network.mjs';
const A=globalThis.PulmoDTAnatomy,P=globalThis.PulmoDTPhysiology;
const check=(x,m)=>{if(!x)throw Error(m)};
export const SCENARIOS=['airway','vascular'];
export const DEFAULTS=Object.freeze({scenario:'airway',lobe:'RLL',factor:3});
const keys=['tidal_volume_L','mean_PA_mmHg','mean_PaO2_mmHg','mean_PaCO2_mmHg','mean_cardiac_output_L_min'];
const limit={tidal_volume_L:.005,mean_PA_mmHg:.15,mean_PaO2_mmHg:.4,mean_PaCO2_mmHg:.3,mean_cardiac_output_L_min:.04};
const driftLimit={tidal_volume_L:.02,mean_PA_mmHg:.5,mean_PaO2_mmHg:1.5,mean_PaCO2_mmHg:1.5,mean_cardiac_output_L_min:.15};
function validate(c){check(c&&Object.keys(c).length===3&&SCENARIOS.includes(c.scenario)&&LOBES.includes(c.lobe)&&typeof c.factor==='number'&&Number.isFinite(c.factor)&&c.factor>=1.5&&c.factor<=4,'Reference scenario outside engineering bounds');return {...c};}
let bed,anatomy;
export function runReference(config=DEFAULTS,progress=()=>{}){
 const c=validate(config);if(!bed){anatomy=A.build(A.defaults());bed=makeBed(anatomy.parameters.seed,anatomy.parameters.grid,1);}
 const params={...P.defaults(),target:c.lobe,warmup_breaths:18};
 function run(mode,step){
  const tree=referenceNetwork(),p=mode==='perturbation'?{...params,...(c.scenario==='airway'?{regional_airway_factor:c.factor}:{regional_vascular_factor:c.factor})}:params;
  progress(mode+' · '+step+' s');const r=P.simulate(p,anatomy,{step_s:step,pressureBed:bed,referenceTree:tree});
  check(r.reference_network_profile===PROFILE&&r.audit.max_blood_volume_residual_ml<1e-6&&Math.max(...r.audit.max_species_residual_ml)<1e-6&&r.audit.min_blood_volume_ml>0&&r.audit.min_air_species_ml>0&&Object.values(r.reference_network_audit).every(v=>Number.isFinite(v)&&v<1e-5),'Conservation/positivity gate failed');
  return {summary:r.summary,audit:r.audit,network_audit:r.reference_network_audit,step_s:r.time_step_s,cycle_drift:r.cycle_drift,...(step===.001?{frames:r.frames,display_duration_s:r.display_duration_s}:{})};
 }
 function pair(name){const coarse=run(name,.002),fine=run(name,.001);const delta=Object.fromEntries(keys.map(k=>[k,fine.summary[k]-coarse.summary[k]]));const stable=keys.every(k=>Math.abs(delta[k])<=limit[k]),cycle_stable=keys.every(k=>Math.abs(fine.cycle_drift[k])<=driftLimit[k]);return {coarse,fine,delta,step_converged:stable,cycle_stable};}
 const baseline=pair('baseline'),perturbation=pair('perturbation'),d=Object.fromEntries([...keys,'regional_inspired_L_min','regional_perfusion_L_min'].map(k=>[k,Array.isArray(baseline.fine.summary[k])?baseline.fine.summary[k].map((v,i)=>perturbation.fine.summary[k][i]-v):perturbation.fine.summary[k]-baseline.fine.summary[k]]));
 return {schema:'pulmo.dt08.5-coupled-reference/1',profile:PROFILE,origin:'MANUFACTURED_REFERENCE_ONLY',config:c,baseline,perturbation,delta:d,numerical_acceptance:baseline.step_converged&&perturbation.step_converged&&baseline.cycle_stable&&perturbation.cycle_stable,clinical_validated:false,source_graph_used:false,assumptions:['Manufactured common-trunk trees; zero-storage junction mixing','Assumed five-compartment compliance, blood storage, pressure-dependent generated capillary bed and membrane gas exchange','Airway/vascular resistance perturbation, not calibrated pathology','No patient anatomy, CT lung volume, measured flows or regional calibration','No resolved gas residence time or 3D computational fluid dynamics']};
}
