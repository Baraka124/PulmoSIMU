/* Conditional model allocation, deliberately not a clinical or calibrated profile. */
import {example,mapProfile,profileRunner} from './dt07-profile.mjs';
import {LABELS,SCHEMA} from './dt08-anatomy.mjs';
const schema='pulmo.dt08-volume-scenario/1',sum=a=>a.reduce((s,x)=>s+x,0),hex=x=>typeof x==='string'&&/^[a-f0-9]{64}$/.test(x);
function check(ok,msg){if(!ok)throw Error(msg)}
export function volumeScenario(report,assumption){
 check(report?.schema===SCHEMA&&report.state==='NATIVE_LOBES_REVIEW_PENDING'&&report.clinical_validated===false&&report.anatomical_review==='PENDING'&&hex(report.ct_sha256)&&hex(report.lobes_sha256),'Source-bound five-lobe report required');
 const m=report.lobar,voxel=report.grid?.voxel_volume_ml;
 check(m&&Array.isArray(m.flags)&&!m.flags.length&&m.cross_bilateral_face_contacts===0&&Number.isFinite(voxel)&&voxel>0,'Anatomical QA blocks allocation');
 check(Array.isArray(m.lobes)&&m.lobes.length===5&&m.lobes.every(r=>LABELS[r.label]===r.lobe&&Number.isSafeInteger(r.voxel_count)&&r.voxel_count>0&&Array.isArray(r.boundary_faces)&&!r.boundary_faces.length),'Invalid lobar data');
 const counts=sum(m.lobes.map(r=>r.voxel_count));
 check(Number.isSafeInteger(counts)&&counts===m.labeled_voxels&&counts<=60_000_000&&Math.abs(m.total_labeled_volume_ml-counts*voxel)<1e-7,'Lobar volume accounting mismatch');
 check(m.lobes.every(r=>Math.abs(r.fraction-r.voxel_count/counts)<1e-12&&Math.abs(r.volume_ml-r.voxel_count*voxel)<1e-7)&&new Set(m.lobes.map(r=>r.lobe)).size===5,'Lobe fractions or identifiers invalid');
 check(assumption?.unit==='mL'&&Number.isFinite(assumption.value)&&assumption.value>0&&assumption.basis==='INDEPENDENT_ASSUMED_TOTAL_RESTING_GAS_VOLUME','Explicit independently chosen total resting gas-volume assumption required');
 const profile=example(); // solver-format synthetic parameters, not a patient profile.
 for(const row of profile.lobes)row.rest.value=assumption.value*m.lobes.find(r=>r.lobe===row.lobe).voxel_count/counts;
 const mapping=mapProfile(profile); // existing bounds and profile contract remain unchanged.
 return {schema,state:'CONDITIONAL_RESEARCH_SCENARIO',clinical_validated:false,
  provenance:{ct_sha256:report.ct_sha256,lobes_sha256:report.lobes_sha256,acquisition_phase:report.acquisition_phase,anatomical_review:'PENDING'},
  assumption:{...assumption,allocation:'CT_MASK_FRACTION_SURROGATE_NOT_MEASURED_FUNCTION'},
  lobes:profile.lobes.map(r=>({lobe:r.lobe,ct_mask_volume_ml:m.lobes.find(s=>s.lobe===r.lobe).volume_ml,assumed_resting_gas_ml:r.rest.value})),
  assumptions:['CT fractions are used only as a surrogate allocation.','Heart rate, respiratory rate, oxygen, haemoglobin, compliance and network geometry remain synthetic defaults.','No CT-derived airway or vascular resistance. No clinical calibration.'],
  solver_input:profile,mapping};
}
export function runVolumeScenario(report,assumption){
 const scenario=volumeScenario(report,assumption),prediction=profileRunner()(scenario.solver_input);
 const {lobes,summary,audit,coarseAudit}=prediction;
 return {...scenario,prediction:{lobes,summary,audit,coarseAudit,clinical_validated:false}};
}
