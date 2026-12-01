/* INT07C: portable research evidence report; not a signed publication or clinical report. */
(function(root){"use strict";
const check=(v,m)=>{if(!v)throw Error(m);},hash=x=>typeof x==="string"&&/^[a-f0-9]{64}$/.test(x);
const canonical=v=>root.PulmoHostedEvidence.canonical(v);
const MAX=32*1024*1024;
const copy=v=>JSON.parse(canonical(v));
const identity=a=>{check(a&&hash(a.sha256)&&Number.isSafeInteger(a.bytes)&&a.bytes>0&&typeof a.name==="string"&&typeof a.group==="string","Invalid report artifact");return {group:a.group,name:a.name,sha256:a.sha256,bytes:a.bytes};};
const manifests=Object.freeze({steady_airway:"flow-experiment.json",transient_airway:"transient-experiment.json",fluid_fem:"stokes-experiment.json",transient_fem:"transient-fem-experiment.json",arterial_haemodynamics:"haemodynamic-experiment.json",venous_haemodynamics:"haemodynamic-experiment.json",prepare_wall_domains:"coupled-preparation.json",linear_solid:"elastic-experiment.json",hyperelastic_solid:"hyperelastic-experiment.json",coupled_fsi:"fsi-experiment.json",fsi_sensitivity:"sensitivity.json"});
const localMetrics=Object.freeze({passage:["status","lengthMM","requiredRadiusMM","minimumBoundMM","maximumDiscreteTurnDeg"],bending:["peakCurvaturePerM","peakMomentNm","energyJ","exceedCount"],contact:["localSupportMM","channelRadiusMM","normalReactionSumN","minimumSampledGapMM","residual"],friction:["peakAbsoluteDriveForceN","totalDissipationJ","peakResidualN"],rod:["status","initialEnergyJ","totalEnergyJ","projectedResidual","maximumDisplacementMM","minimumRemainingBoundMM"]});
function localSummary(record){const p=record.payload;return Object.fromEntries((localMetrics[p.kind]||[]).filter(k=>Object.hasOwn(p.result,k)).map(k=>[k,p.result[k]]));}
function validateAnatomy(source,receipt,geometry,geometryAsset){
 check(receipt?.schema==="pulmo.hosted-anatomy/1"&&receipt.request?.normalized_sha256===source.sourceSha&&geometry?.schema==="pulmo.hosted-geometry/1"&&geometry.ct_sha256===source.sourceSha&&geometry.review==="PENDING"&&geometry.clinical_navigation_allowed===false,"Anatomical report lineage mismatch");
 const a=identity(geometryAsset);check(a.group==="anatomy"&&a.name==="geometry.json"&&receipt.assets?.[a.name]?.sha256===a.sha256&&receipt.assets[a.name].bytes===a.bytes,"Anatomical report artifact mismatch");
 check(Number.isSafeInteger(geometry.foreground_voxels)&&geometry.foreground_voxels>=0&&Array.isArray(geometry.source_shape)&&geometry.source_shape.length===3&&geometry.source_shape.every(v=>Number.isSafeInteger(v)&&v>0),"Invalid anatomical summary");
 return {receipt:identity(source.receipt),geometry:a,measurements:{foregroundVoxels:geometry.foreground_voxels,sourceShape:geometry.source_shape,branches:geometry.branches,domain:geometry.domain},clinicalValidated:false};
}
function build({source,anatomy,publications,createdAt}){
 check(source&&typeof source.caseId==="string"&&hash(source.sourceSha)&&Array.isArray(source.rows)&&Array.isArray(source.localRecords)&&Array.isArray(publications)&&Number.isFinite(Date.parse(createdAt)),"Invalid report context");
 const seen=new Set(),server=[];
 for(const row of source.rows){
  check(row.origin==="SERVER"&&hash(row.id)&&Object.hasOwn(manifests,row.kind)&&!seen.has(row.id),"Invalid server registry entry");seen.add(row.id);
  const hits=publications.filter(p=>p.id===row.id);check(hits.length<=1,"Duplicate report publication");
  if(!hits.length){server.push({id:row.id,kind:row.kind,domain:row.domain,status:row.publicationAsset?"PUBLICATION_NOT_INCLUDED":row.status,clinicalValidated:false});continue;}
  const p=hits[0],pub=p.publication,manifest=p.manifest,checked=p.checked;
  check(row.publicationAsset&&pub?.experiment_id===row.id&&pub.request?.mode===row.kind&&pub.request.anatomy_receipt_sha256===source.receipt.sha256&&checked?.publicationSha256===row.publicationAsset.sha256&&p.manifestAsset.name===manifests[row.kind]&&p.manifestAsset.group===row.id&&pub.assets?.[p.manifestAsset.name]?.sha256===p.manifestAsset.sha256&&pub.assets[p.manifestAsset.name].bytes===p.manifestAsset.bytes&&manifest&&typeof manifest==="object"&&!Array.isArray(manifest)&&manifest.review==="PENDING"&&manifest.clinical_navigation_allowed===false,"Invalid checked publication report");
  server.push({id:row.id,kind:row.kind,domain:row.domain,status:"PUBLICATION_AND_RESULT_MANIFEST_CHECKED",publicationArtifact:identity(row.publicationAsset),resultManifestArtifact:identity(p.manifestAsset),parentSha256:checked.parentSha256,parameters:pub.request.parameters,publication:pub,resultManifest:manifest,solverReplayed:false,allResultBytesIndependentlyChecked:false,clinicalValidated:false});
 }
 check(publications.every(p=>seen.has(p.id)),"Publication outside registry");
 const local=source.localRecords.map(r=>{const p=r.payload;check(hash(r.sha256)&&p?.schema==="pulmo.local-instrument-evidence/1"&&p.caseId===source.caseId&&p.sourceSha===source.sourceSha&&p.publication==="LOCAL_UNPUBLISHED_RESEARCH"&&p.clinicalValidated===false&&p.result?.clinicalNavigationAllowed===false&&Object.hasOwn(localMetrics,p.kind),"Invalid local report record");return {id:r.sha256,kind:p.kind,status:"SESSION_EXACT_REPLAY",summary:localSummary(r),record:r,clinicalValidated:false};});
 check(new Set(local.map(r=>r.id)).size===local.length,"Duplicate local records");
 return copy({schema:"pulmo.scientific-report/1",caseId:source.caseId,sourceSha:source.sourceSha,createdAt,anatomy,serverExperiments:server,localExperiments:local,limitations:{researchOnly:true,clinicalValidated:false,signedPublication:false,runtimeIdentityVerified:false,sourceVolumeIncluded:false,binaryResultArtifactsIncluded:false,serverSolversReplayed:false,localReplayScope:"CURRENT_AUTHORIZED_SESSION"}});
}
async function seal(payload){const body=canonical(payload),bytes=new TextEncoder().encode(body);check(bytes.length<=MAX-256,"Research package exceeds 32 MiB budget");const h=await root.crypto.subtle.digest("SHA-256",bytes);return {payload,sha256:Array.from(new Uint8Array(h),x=>x.toString(16).padStart(2,"0")).join("")};}
async function verifySeal(record){
 check(record&&typeof record==="object"&&!Array.isArray(record)&&Object.keys(record).length===2&&hash(record.sha256),"Invalid report envelope");
 const payload=record.payload;
 check(payload?.schema==="pulmo.scientific-report/1"&&typeof payload.caseId==="string"&&hash(payload.sourceSha)&&Number.isFinite(Date.parse(payload.createdAt))&&Array.isArray(payload.serverExperiments)&&Array.isArray(payload.localExperiments)&&payload.limitations?.researchOnly===true&&payload.limitations.clinicalValidated===false,"Unsupported research report");
 const actual=await seal(payload);
 check(actual.sha256===record.sha256,"Report payload digest mismatch");
 return Object.freeze({status:"PAYLOAD_DIGEST_MATCH",sha256:actual.sha256,serverCount:payload.serverExperiments.length,localCount:payload.localExperiments.length,authenticityVerified:false,solverReplayed:false,clinicalValidated:false});
}
function html(record){
 const p=record.payload,esc=v=>String(v??"Not available").replace(/[&<>"']/g,x=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[x])),pre=v=>"<pre>"+esc(JSON.stringify(v,null,2))+"</pre>",table=rows=>"<table><tbody>"+rows.map(([k,v])=>"<tr><th>"+esc(k)+"</th><td>"+esc(v)+"</td></tr>").join("")+"</tbody></table>";
 const sections=[table([["Case",p.caseId],["Normalized source SHA-256",p.sourceSha],["Generated",p.createdAt],["JSON payload SHA-256",record.sha256]]),"<h2>Anatomical reconstruction</h2>"+pre(p.anatomy.measurements),"<h2>Server experiments</h2>"];
 for(const x of p.serverExperiments){sections.push("<h3>"+esc(x.kind)+"</h3>"+table([["Experiment",x.id],["Evidence state",x.status],["Parent SHA-256",x.parentSha256]])+(x.parameters?"<details><summary>Parameters and result manifest</summary>"+pre(x.parameters)+pre(x.resultManifest)+"</details>":""));}
 sections.push("<h2>Local instrument experiments</h2>");for(const x of p.localExperiments){sections.push("<h3>"+esc(x.kind)+"</h3>"+table([["Record SHA-256",x.id],["Evidence state",x.status],...Object.entries(x.summary)])+"<details><summary>Recorded parameters</summary>"+pre(x.record.payload.settings)+"</details>");}
 return '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width"><meta http-equiv="Content-Security-Policy" content="default-src \'none\'; style-src \'unsafe-inline\'"><title>PulmoSIMU research evidence</title><style>body{font:15px system-ui;color:#243340;max-width:1000px;margin:40px auto;padding:24px}h1{font-size:30px}h2{border-bottom:1px solid #ccd5dc;padding-bottom:8px;margin-top:32px}h3{margin-top:24px}table{border-collapse:collapse;width:100%;table-layout:fixed}th,td{text-align:left;padding:8px;border-bottom:1px solid #e1e6ea;overflow-wrap:anywhere}th{width:32%;font-weight:600}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f2f5f7;padding:12px}summary{cursor:pointer}small{color:#516779}@media print{body{margin:0;padding:0}h2,h3{break-after:avoid}tr{break-inside:avoid}}</style></head><body><small>PULMOSIMU / SCIENTIFIC EVIDENCE</small><h1>Research evidence report</h1><p>Unpublished research only. Manifest inspection is not independent server solver replay. Local exact replay applies to this session. No clinical validation, actual device calibration or binary source volume included.</p>'+sections.join("")+'<h2>Limitations</h2>'+pre(p.limitations)+'<p>Complete local receipts and checked publication manifests are in the companion JSON package. Treat operator-entered parameters and notes as potentially sensitive.</p></body></html>';
}
root.PulmoScientificReport=Object.freeze({manifests,validateAnatomy,build,seal,verifySeal,html});if(typeof module!=="undefined")module.exports=root.PulmoScientificReport;
})(globalThis);
