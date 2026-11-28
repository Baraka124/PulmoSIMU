/* Integrated computational anatomy registry. No inference of solver readiness. */
(function(root){
'use strict';
const assert=(v,m)=>{if(!v)throw Error(m)};
const SHA=/^[a-f0-9]{64}$/;
const spec={
 'source.nii':[],
 'mask.raw':['source.nii'],
 'mask.json':['source.nii','mask.raw'],
 'airspace-labels.raw':['mask.raw'],
 'airspace-labels.json':['source.nii','mask.raw','airspace-labels.raw'],
 'fissure-score.raw':['source.nii','airspace-labels.raw'],
 'fissure-regions.raw':['fissure-score.raw','airspace-labels.raw'],
 'fissure-evidence.json':['fissure-score.raw','fissure-regions.raw','airspace-labels.raw'],
 'airway-candidate.raw':['source.nii'],
 'airway-candidate.json':['source.nii','airway-candidate.raw'],
 'vascular-score.raw':['source.nii','airspace-labels.raw','airway-candidate.raw'],
 'vascular-labels.raw':['vascular-score.raw'],
 'vascular-scale.raw':['vascular-score.raw','source.nii'],
 'vascular-evidence.json':['vascular-score.raw','vascular-labels.raw','vascular-scale.raw','airway-candidate.raw','airspace-labels.raw'],
 'quantitative-fields.f32':['source.nii','airspace-labels.raw','airway-candidate.raw'],
 'quantitative-ct.json':['quantitative-fields.f32','airspace-labels.raw','airway-candidate.raw'],
 'airspace-candidate.glb':['airspace-labels.raw','airway-candidate.raw','vascular-labels.raw'],
 'reconstruction.json':['source.nii','airspace-candidate.glb','mask.raw']
};
function build(report,volume,transform){
 const assets=report.assets,q=report.quality,ct=report.source_sha256;
 assert(SHA.test(ct)&&report.case_id==='ct-'+ct,'Invalid case identity');
 assert(Object.keys(assets).filter(n=>n!=='integrated-case.json').length===Object.keys(spec).length,'Unexpected registry inventory');
 for(const name of Object.keys(spec))assert(assets[name]&&SHA.test(assets[name].sha256)&&Number.isSafeInteger(assets[name].bytes)&&assets[name].bytes>0,'Invalid asset: '+name);
 assert(assets['source.nii'].sha256===ct,'Source mismatch');
 const objects=[],add=(id,kind,status,files,detail={})=>{assert(!objects.some(o=>o.id===id)&&files.every(f=>assets[f]),'Invalid object reference');objects.push({id,kind,status,assets:files,...detail,review:'PENDING',solver_ready:false,clinical_navigation_allowed:false});};
 add('ct','source_volume','AVAILABLE',['source.nii'],{frame:'native'});
 for(const m of q.component_metrics){
  const regional=q.quantitative_ct.regions.find(r=>r.label===m.label)||null;
  add(m.name,'airspace_candidate',m.triangles?'CANDIDATE':'MASK_ONLY',['airspace-labels.raw','airspace-labels.json','airspace-candidate.glb','quantitative-ct.json'],{frame:'native',label:m.label,mesh:m.triangles?m.name:null,metrics:m,quantitative:regional});
 }
 add('fissure_evidence','sheet_response',q.fissure_evidence.status,['fissure-score.raw','fissure-regions.raw','fissure-evidence.json'],{frame:'analysis',metrics:q.fissure_evidence.sides});
 add('proximal_airway_candidate','airway_candidate',q.airway_candidate.status,['airway-candidate.raw','airway-candidate.json','airspace-candidate.glb'],{frame:'native',mesh:q.airway_candidate.status==='CANDIDATE'?'proximal_airway_candidate':null,metrics:q.airway_candidate});
 for(const s of [1,2]){
  const name=s===1?'left':'right',parts=q.vascular_candidate.surface_components||[],mesh=parts.find(p=>p.name===name+'_vascular_candidate'),regions=q.vascular_candidate.components.filter(c=>c.side===name);
  add(name+'_vascular_candidate','vascular_candidate',mesh?'CANDIDATE':regions.length?'MASK_ONLY':q.vascular_candidate.status==='NOT_ASSESSED'?'NOT_ASSESSED':'UNRESOLVED',['vascular-labels.raw','vascular-score.raw','vascular-scale.raw','vascular-evidence.json','airspace-candidate.glb'],{frame:'analysis',label:s,mesh:mesh?.name||null,metrics:{connected_regions:regions.length,cells:regions.reduce((n,c)=>n+c.cells,0)},arterial_venous_identity:'UNRESOLVED'});
 }
 add('quantitative_ct','quantitative_field',q.quantitative_ct.status,['quantitative-fields.f32','quantitative-ct.json'],{frame:'analysis',metrics:q.quantitative_ct.global});
 const provenance=Object.entries(spec).map(([name,parents])=>({asset:name,sha256:assets[name].sha256,parents:parents.map(p=>({asset:p,sha256:assets[p].sha256}))}));
 return {schema:'pulmo.integrated-case/1',case_id:report.case_id,source_sha256:ct,processing_profile:'GEO-C08',review:'PENDING',clinical_navigation_allowed:false,solver_ready:false,
  frames:{native:{shape:volume.dims,voxel_to_ras_mm:volume.affine,encoding:'x-fast'},analysis:{shape:q.analysis_grid,stride_vox:q.stride_vox||q.quantitative_ct.stride_vox,sampling:'block centres with partial last block'},model:{model_from_ras_mm:transform,units:'m'}},
  objects,provenance,
  handoff:{status:'PREPARATION_REQUIRED',source_asset:'source.nii',native_masks:['mask.raw','airway-candidate.raw'],native_labelmap:'airspace-labels.raw',
   required:['Verify exported assets and native source frame','Select and review candidate structure','Prepare bounded numerical domain or branch geometry','Specify physical parameters and boundary conditions','Approve downstream execution stage'],
   blocked:['Automatic solver execution','Artery/vein inference','Clinical navigation','Whole-lung physiological inference']},
  limitations:['Candidate objects share coordinate frame, not a validated complete anatomy','Coarse fields are not native voxel geometry','Registry is a content-bound research handoff, not a solver domain']};
}
function validate(reg,report,volume,transform){
 const expected=build(report,volume,transform);
 assert(JSON.stringify(reg)===JSON.stringify(expected),'Integrated case registry does not match verified assets and frame');
 return expected;
}
// POSIX ustar, uncompressed, Blob-backed: no extra contiguous copy of CT.
function tar(entries){
 const chunks=[],encoder=new TextEncoder(),seen=new Set();
 for(const [name,value] of entries){
  assert(/^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,95}$/.test(name)&&!seen.has(name),'Invalid archive entry');seen.add(name);
  const blob=value instanceof Blob?value:new Blob([value]);assert(blob.size<2**32,'Archive entry exceeds budget');
  const h=new Uint8Array(512),put=(s,offset)=>h.set(encoder.encode(s),offset),oct=(n,w)=>n.toString(8).padStart(w-1,'0')+'\0';
  put(name,0);put('0000600\0',100);put('0000000\0',108);put('0000000\0',116);put(oct(blob.size,12),124);put(oct(0,12),136);
  h.fill(32,148,156);h[156]=48;put('ustar\0',257);put('00',263);
  put(h.reduce((a,b)=>a+b,0).toString(8).padStart(6,'0')+'\0 ',148);
  chunks.push(h,blob);const pad=(512-blob.size%512)%512;if(pad)chunks.push(new Uint8Array(pad));
 }
 chunks.push(new Uint8Array(1024));return new Blob(chunks,{type:'application/x-tar'});
}
root.PulmoIntegratedCase=Object.freeze({build,validate,tar});
})(typeof self!=='undefined'?self:globalThis);
