(function(root){
'use strict';
const assert=(v,m)=>{if(!v)throw Error(m)},sha=/^[a-f0-9]{64}$/,finite=v=>typeof v==='number'&&Number.isFinite(v),vec=v=>Array.isArray(v)&&v.length===3&&v.every(finite);
function validate(view,manifest,caseReport,viewHash,viewBytes){
 assert(view?.schema==='pulmo.case-physiology-view/1'&&manifest?.schema==='pulmo.case-physiology-experiment/1'&&['haemodynamics','linear','hyperelastic','fsi'].includes(view.mode)&&view.mode===manifest.mode,'Unsupported physiology result');
 assert(caseReport?.source_sha256===view.source_sha256&&view.source_sha256===manifest.source_sha256&&caseReport.assets['integrated-case.json'].sha256===view.registry_sha256&&view.registry_sha256===manifest.registry_sha256,'Result belongs to a different computational case');
 assert(view.clinical_navigation_allowed===false&&manifest.clinical_navigation_allowed===false&&view.review==='PENDING'&&manifest.review==='PENDING','Research result required');
 const asset=view.mode==='fsi'?'airway-candidate.raw':view.mode==='haemodynamics'?'vascular-labels.raw':'airspace-labels.raw',field=view.mode==='fsi'?'coupled-fields.npz':view.mode==='haemodynamics'?'haemodynamic-fields.npz':view.mode==='linear'?'elastic-fields.npz':'hyperelastic-fields.npz';
 const result=view.mode==='fsi'?'fsi-experiment.json':view.mode==='haemodynamics'?'haemodynamic-experiment.json':view.mode==='linear'?'elastic-experiment.json':'hyperelastic-experiment.json';
 assert(view.candidate_asset===asset&&view.candidate_sha256===caseReport.assets[asset].sha256&&sha.test(view.geometry_manifest_sha256)&&view.geometry_manifest_sha256===manifest.geometry_manifest_sha256&&sha.test(view.fields_sha256)&&view.fields_sha256===manifest.assets?.[field]?.sha256&&view.result_manifest_sha256===manifest.assets?.[result]?.sha256&&sha.test(view.result_manifest_sha256),'Candidate or result identity mismatch');
 assert(sha.test(viewHash)&&manifest.assets?.['case-physiology-view.json']?.sha256===viewHash&&manifest.assets['case-physiology-view.json'].bytes===viewBytes,'Result view digest mismatch');
 const f=view.fields;
 if(view.mode==='haemodynamics'){
  assert(f?.kind==='waveform'&&Array.isArray(f.times_s)&&f.times_s.length>=2&&f.times_s.length<=1001&&f.times_s.every((t,i)=>finite(t)&&(i?t>f.times_s[i-1]:t===0)),'Invalid waveform grid');
  for(const k of ['inlet_pressure_Pa','inlet_flow_m3_s','distal_total_flow_m3_s','storage_volume_m3'])assert(Array.isArray(f[k])&&f[k].length===f.times_s.length&&f[k].every(finite),'Invalid waveform field');
  assert(finite(view.quality?.max_step_global_volume_residual_m3)&&finite(view.quality?.mean_inlet_pressure_Pa)&&finite(view.quality?.mean_inlet_flow_m3_s),'Invalid conservation summary');
 }else{
  assert(['solid_surface','solid_summary'].includes(f?.kind)&&['peak_displacement_mm','peak_von_mises_Pa','minimum_J','maximum_J'].every(k=>finite(f.summary?.[k])),'Invalid solid summary');
  if(view.mode==='fsi')assert(finite(f.summary.interface_residual_mm)&&f.summary.interface_residual_mm>=0&&finite(f.summary.minimum_fluid_element_volume_ratio)&&f.summary.minimum_fluid_element_volume_ratio>.2&&f.summary.patch_fluxes_m3_s&&Object.values(f.summary.patch_fluxes_m3_s).every(finite),'Invalid coupled summary');
  if(f.kind==='solid_surface'){
   const n=f.nodes_RAS_mm?.length,m=f.triangles?.length;
   assert(n>0&&n<=90000&&m>0&&m<=30000&&f.nodes_RAS_mm.every(vec)&&Array.isArray(f.displacement_RAS_mm)&&f.displacement_RAS_mm.length===n&&f.displacement_RAS_mm.every(vec),'Invalid solid coordinates');
   assert(f.triangles.every(t=>Array.isArray(t)&&t.length===3&&new Set(t).size===3&&t.every(i=>Number.isInteger(i)&&i>=0&&i<n)),'Invalid boundary connectivity');
   assert(f.face_von_mises_Pa?.length===m&&f.face_J?.length===m&&f.face_von_mises_Pa.every(v=>finite(v)&&v>=0)&&f.face_J.every(finite),'Invalid solid scalar field');
  }
 }
 return view;
}
root.PulmoPhysiologyView=Object.freeze({validate});
})(typeof self!=='undefined'?self:globalThis);
