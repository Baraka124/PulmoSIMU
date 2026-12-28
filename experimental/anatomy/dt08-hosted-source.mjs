/* DT.08 provider evidence bridge: verified owner-scoped publications only.
   Does not access auth tokens, create cases, upload CT, or infer missing masks. */
import {inspectPublishedLabel} from './dt08-anatomy.mjs';
const hash=x=>typeof x==='string'&&/^[a-f0-9]{64}$/.test(x);
const names=Object.freeze({
 receipt:'anatomy-receipt.json',atlas:'atlas/quality.json',lobes:'lung-model/lobes.nii.gz',
 territories:'atlas/territories.json',morphometry:'atlas/morphometry-quality.json',
 graph:'atlas/network-graph.json',airway:'airway.nii.gz',artery:'atlas/artery-mask.nii.gz',vein:'atlas/vein-mask.nii.gz'
});
function check(ok,msg){if(!ok)throw Error(msg)}
const finite=Number.isFinite,close=(a,b,tol=1e-7)=>finite(a)&&finite(b)&&Math.abs(a-b)<=tol;
function one(inventory,name,required=true){
 const matches=inventory.filter(x=>x.group==='anatomy'&&x.name===name);
 check(matches.length<=1,'Ambiguous provider artifact: '+name);
 if(!matches.length){check(!required,'Missing provider artifact: '+name);return null}
 const a=matches[0];check(hash(a.sha256)&&hash(a.asset_id)&&Number.isSafeInteger(a.bytes)&&a.bytes>0&&a.bytes<=128*1024*1024,'Invalid provider artifact metadata: '+name);
 return {group:a.group,name:a.name,asset_id:a.asset_id,sha256:a.sha256,bytes:a.bytes};
}
function match(document,meta){
 const m=document?.assets?.[meta.name];
 return m?.sha256===meta.sha256&&m.bytes===meta.bytes;
}
function geometrySource(atlas,meta,key){
 const source=atlas.sources?.[key];
 return meta&&source?.state==='AVAILABLE'&&source.path===meta.name&&source.sha256===meta.sha256;
}
function verifyReview(d,schema,ct){
 check(d?.schema===schema&&d.ct_sha256===ct&&d.review==='PENDING'&&d.clinical_navigation_allowed===false,
 'Source report schema or review identity mismatch');
}
export function selectProviderArtifacts(inventory,ct){
 check(Array.isArray(inventory)&&inventory.length<=5000&&hash(ct),'Authorized normalized CT inventory required');
 const m={};
 for(const [k,path] of Object.entries(names))m[k]=one(inventory,path,['receipt','atlas','lobes','territories','morphometry'].includes(k));
 return m;
}
export function prepareProviderEvidence({inventory,ct,receipt,atlas,territories,morphometry}){
 const m=selectProviderArtifacts(inventory,ct);
 check(receipt?.schema==='pulmo.hosted-anatomy/1'&&receipt.request?.normalized_sha256===ct&&hash(receipt.request.model_manifest_sha256),'Immutable anatomy publication receipt mismatch');
 for(const k of ['atlas','lobes','territories','morphometry'])check(match(receipt,m[k]),'Artifact not bound to anatomy receipt: '+k);
 verifyReview(atlas,'pulmo.computational-atlas/1',ct);
 verifyReview(territories,'pulmo.atlas-territories/1',ct);
 verifyReview(morphometry,'pulmo.atlas-morphometry/1',ct);
 check(atlas.clinical_validation===false&&morphometry.clinical_validation===false&&
  atlas.model_manifest_sha256===receipt.request.model_manifest_sha256&&['REVIEW_PENDING','PARTIAL_REVIEW_PENDING'].includes(atlas.state),
  'Provider atlas not ready for research measurement');
 check(geometrySource(atlas,m.lobes,'lobes')&&territories.source_lobes_sha256===m.lobes.sha256&&
  morphometry.source_hashes?.lobes===m.lobes.sha256&&match(atlas,m.territories)&&match(atlas,m.morphometry),
  'Five-lobe source lineage mismatch');
 check(territories.lobar_geometry?.state==='REVIEW_PENDING'&&morphometry.lobar?.state==='REVIEW_PENDING',
  'Provider has no native five-lobe measurement');
 const required=[m.receipt,m.atlas,m.lobes,m.territories,m.morphometry],network_sources={};
 for(const k of ['airway','artery','vein']){
  const s=atlas.sources?.[k];
  if(s?.state==='AVAILABLE'){
   check(geometrySource(atlas,m[k],k)&&match(receipt,m[k])&&morphometry.source_hashes?.[k]===m[k].sha256,
    'Network mask receipt mismatch: '+k);
   network_sources[k]={state:'PUBLISHED_SOURCE_AVAILABLE',sha256:m[k].sha256,artifact:m[k].name};
   required.push(m[k]);
  }else{
   check(!m[k]||s?.state==='BLOCKED','Unexpected network mask state: '+k);
   network_sources[k]={state:'SOURCE_UNAVAILABLE',sha256:null,artifact:null};
  }
 }
 let graph=null;
 if(m.graph){
  check(match(atlas,m.graph)&&match(receipt,m.graph),'Graph publication receipt mismatch');
  graph={state:'PUBLISHED_GRAPH_REVIEW_PENDING',sha256:m.graph.sha256,artifact:m.graph.name};required.push(m.graph);
 }else check(!atlas.assets?.[names.graph]&&!receipt.assets?.[names.graph],'Published graph missing from current inventory');
 return {required,meta:m,network_sources,graph,
  manifest:{schema:'pulmo.dt08-input/1',ct_sha256:ct,lobes_sha256:m.lobes.sha256,acquisition_phase:'UNKNOWN',
   label_convention:'PULMO_ATLAS_1_LUL_2_LLL_3_RUL_4_RML_5_RLL',same_source_attested:true},
  sourceFrame:{ct_sha256:ct,shape:atlas.source_shape,affine_ras_mm:atlas.voxel_to_ras_mm},
  morphometry,territories,
  publication:{anatomy_receipt_sha256:m.receipt.sha256,atlas_quality_sha256:m.atlas.sha256,
   model_manifest_sha256:atlas.model_manifest_sha256,morphometry_sha256:m.morphometry.sha256,territories_sha256:m.territories.sha256}
 };
}
function equalArray(a,b,tol=1e-7){
 return Array.isArray(a)&&Array.isArray(b)&&a.length===b.length&&a.every((x,j)=>Array.isArray(x)?equalArray(x,b[j],tol):close(x,b[j],tol));
}
function sameStrings(a,b){
 return Array.isArray(a)&&Array.isArray(b)&&a.length===b.length&&[...a].sort().every((v,i)=>v===[...b].sort()[i]);
}
export async function verifyProviderLabels(prepared,bytes){
 const r=await inspectPublishedLabel({labels:bytes,manifest:prepared.manifest,sourceFrame:prepared.sourceFrame});
 const t=prepared.territories.lobar_geometry,m=prepared.morphometry.lobar;
 check(close(r.grid.voxel_volume_ml,t.voxel_volume_ml)&&close(r.lobar.total_labeled_volume_ml,m.total_labeled_volume_ml)&&
  Number.isSafeInteger(t.cross_bilateral_contacts)&&t.cross_bilateral_contacts>=0&&
  (t.cross_bilateral_contacts>0)===(r.lobar.cross_bilateral_face_contacts>0),'Published aggregate morphology does not replay');
 for(const row of r.lobar.lobes){
  const u=t.lobes?.[row.lobe],v=m.lobes?.[row.lobe];
  check(u&&v&&row.voxel_count===u.voxels&&row.voxel_count===v.voxel_count&&close(row.volume_ml,u.volume_ml)&&close(row.volume_ml,v.volume_ml)&&
   (row.fraction===null?v.fraction_of_labeled_lung===null:close(row.fraction,v.fraction_of_labeled_lung,1e-12))&&
   (row.centroid_ras_mm===null?u.centroid_ras_mm===null&&v.centroid_ras_mm===null:equalArray(row.centroid_ras_mm,u.centroid_ras_mm)&&equalArray(row.centroid_ras_mm,v.centroid_ras_mm))&&
   (row.bounds_ijk===null?u.bounds_ijk===null&&v.bounds_ijk===null:equalArray(row.bounds_ijk,u.bounds_ijk)&&equalArray(row.bounds_ijk,v.bounds_ijk))&&
   sameStrings(row.boundary_faces,u.boundary_faces)&&sameStrings(row.boundary_faces,v.boundary_faces),
   'Published lobe morphology does not replay: '+row.lobe);
  check(Number.isSafeInteger(v.components_6)&&v.components_6>=0&&
   (row.voxel_count===0?v.components_6===0&&v.largest_component_fraction===null:
    v.components_6>=1&&v.components_6<=row.voxel_count&&finite(v.largest_component_fraction)&&v.largest_component_fraction>0&&v.largest_component_fraction<=1),
   'Invalid published connected-component evidence');
 }
 return {...r,publication:prepared.publication,network_sources:prepared.network_sources,network_graph:prepared.graph,
  published_lobar_geometry_replayed:true,source_label_bytes_verified:true,
  limitations:[...r.limitations,'Connected-component values remain provider-reported; network mask identities are listed receipt evidence, not re-counted or reviewed here.']};
}
