/* INT02: hosted case selection through the existing in-memory authenticated transport.
 * No token export, storage, new auth system, or XR payload transfer.
 */
(function(root){"use strict";
const uuid=/^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/;
const hash=/^[0-9a-f]{64}$/;
function create(client){
 let generation=0,current=null,lease=null;
 function clear(){generation++;current=null;lease=null;}
 function snapshot(){if(!client.valid()){clear();return null;}return current;}
 async function select(id){
  const previous=client.valid()&&current?.caseId===id?lease:null;
  clear();const run=generation;
  function guard(){if(run!==generation||!client.valid())throw Error("Case selection expired");}
  if(!uuid.test(id)||!client.valid())throw Error("Authenticated case selection required");
  const record=await client.case(id);guard();
  if(record?.case_id!==id)throw Error("Case identity mismatch");
  const wf=record.workflow||{},normalized=wf.normalized?.sha256;
  const ready=wf.state==="ANATOMY_REVIEW_PENDING";
  const inventory=ready?await client.assets(id):{assets:[]};guard();
  if(!Array.isArray(inventory?.assets)||inventory.assets.length>5000)throw Error("Invalid case inventory");
  const seen=new Set();
  const assets=inventory.assets.map(a=>{
   if(!hash.test(a?.asset_id)||!hash.test(a?.sha256)||!Number.isSafeInteger(a.bytes)||a.bytes<=0||typeof a.name!=="string"||a.name.length>512||seen.has(a.asset_id))throw Error("Invalid case artifact");
   seen.add(a.asset_id);return Object.freeze({asset_id:a.asset_id,sha256:a.sha256,bytes:a.bytes,name:a.name,group:typeof a.group==='string'?a.group:null});
  });
  if(ready&&!hash.test(normalized))throw Error("Normalized source identity missing");
  current=Object.freeze({schema:"pulmo.hosted-campus-case/1",caseId:id,sourceSha256:hash.test(normalized)?normalized:null,workflowState:typeof wf.state==="string"?wf.state:"UNKNOWN",authorization:"SERVER_CASE_READ_ACCEPTED",artifactBytesVerified:false,clinicalValidated:false,assets:Object.freeze(assets),campusTransferAllowed:false,CTLinkedBronchoscopyAllowed:false});
  if(previous&&current.sourceSha256===previous.normalizedSourceSha256&&current.assets.some(a=>a.asset_id===previous.assetId&&a.sha256===previous.assetSha256&&a.group==="anatomy"&&a.name==="airway-surface/airway.glb"))lease=previous;
  return current;
 }
 async function loadAnatomy(id){
  const q=snapshot(),run=generation;
  if(!q||q.caseId!==id||q.workflowState!=="ANATOMY_REVIEW_PENDING"||!hash.test(q.sourceSha256))throw Error("Authorized reconstruction required");
  const candidates=q.assets.filter(a=>a.group==="anatomy"&&a.name==="airway-surface/airway.glb");
  if(candidates.length!==1)throw Error("Unique source-derived airway surface required");
  const a=candidates[0];
  // Existing hosted transport checks actual byte count, SHA-256, and session epoch.
  const bytes=await client.asset(id,a);
  if(run!==generation||!client.valid()||current!==q)throw Error("Case selection expired");
  if(!(bytes instanceof ArrayBuffer)||bytes.byteLength!==a.bytes)throw Error("Surface bytes mismatch");
  const evidence=Object.freeze({caseId:id,normalizedSourceSha256:q.sourceSha256,assetSha256:a.sha256,assetId:a.asset_id,artifactBytesVerified:true,sourceGeometryRegistrationVerified:false,clinicalValidated:false,CTLinkedBronchoscopyAllowed:false});
  lease=evidence;return {bytes,evidence};
 }
 async function loadSpatialAnatomy(id){
  const q=snapshot(),run=generation;
  if(!q||q.caseId!==id)throw Error("Authorized case required");
  const unique=name=>{const a=q.assets.filter(x=>x.group==="anatomy"&&x.name===name);if(a.length!==1)throw Error("Unique reconstruction artifact required: "+name);return a[0];};
  const meta=unique("airway-surface/reconstruction.json"),receipt=unique("anatomy-receipt.json");
  if(meta.bytes>1048576||receipt.bytes>1048576)throw Error("Manifest budget exceeded");
  const payload=await loadAnatomy(id);
  try{
   const [metadataBytes,receiptBytes]=await Promise.all([client.asset(id,meta),client.asset(id,receipt)]);
   if(run!==generation||!client.valid()||current!==q||metadataBytes.byteLength!==meta.bytes)throw Error("Case selection expired");
   const manifest=JSON.parse(new TextDecoder("utf-8",{fatal:true}).decode(metadataBytes));
   const packageReceipt=JSON.parse(new TextDecoder("utf-8",{fatal:true}).decode(receiptBytes));
   const mask=packageReceipt.assets?.["airway-mask/mask.raw"], listed=packageReceipt.assets?.["airway-surface/reconstruction.json"],surface=packageReceipt.assets?.["airway-surface/airway.glb"];
   if(packageReceipt.schema!=="pulmo.hosted-anatomy/1"||packageReceipt.request?.normalized_sha256!==q.sourceSha256||listed?.sha256!==meta.sha256||surface?.sha256!==payload.evidence.assetSha256||!hash.test(mask?.sha256))throw Error("Anatomy receipt mismatch");
   const frame=root.PulmoHostedSpatialFrame.assessReconstruction(payload.evidence,manifest,mask.sha256);
   return {...payload,metadataBytes,metadataSha256:meta.sha256,maskSha256:mask.sha256,frame};
  }catch(e){if(run===generation)lease=null;throw e;}
 }
 function anatomyEvidence(){const q=snapshot();return q&&lease&&q.caseId===lease.caseId&&q.sourceSha256===lease.normalizedSourceSha256&&q.assets.some(a=>a.asset_id===lease.assetId&&a.sha256===lease.assetSha256&&a.group==="anatomy"&&a.name==="airway-surface/airway.glb")?lease:null;}
 async function revalidate(id,required){
  const q=snapshot(),run=generation;if(!q||q.caseId!==id||!Array.isArray(required)||!required.length)return false;
  try{const record=await client.case(id);if(run!==generation||current!==q||!client.valid()||record?.case_id!==id||record.workflow?.state!=="ANATOMY_REVIEW_PENDING"||record.workflow?.normalized?.sha256!==q.sourceSha256)return false;
   const inventory=await client.assets(id);return run===generation&&current===q&&client.valid()&&root.PulmoHostedCampus.contains(inventory?.assets,required);
  }catch{return false;}
 }
 function revokeAnatomy(){lease=null;}
 return Object.freeze({select,snapshot,clear,loadAnatomy,loadSpatialAnatomy,anatomyEvidence,revalidate,revokeAnatomy});
}
root.PulmoCampusAccess=Object.freeze({create});
if(typeof module!=="undefined")module.exports=root.PulmoCampusAccess;
})(globalThis);
