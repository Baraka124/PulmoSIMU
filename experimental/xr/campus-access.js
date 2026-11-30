/* INT02: hosted case selection through the existing in-memory authenticated transport.
 * No token export, storage, new auth system, or XR payload transfer.
 */
(function(root){"use strict";
const uuid=/^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/;
const hash=/^[0-9a-f]{64}$/;
function create(client){
 let generation=0,current=null;
 function clear(){generation++;current=null;}
 function snapshot(){if(!client.valid()){clear();return null;}return current;}
 async function select(id){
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
   seen.add(a.asset_id);return Object.freeze({asset_id:a.asset_id,sha256:a.sha256,bytes:a.bytes,name:a.name});
  });
  if(ready&&!hash.test(normalized))throw Error("Normalized source identity missing");
  current=Object.freeze({schema:"pulmo.hosted-campus-case/1",caseId:id,sourceSha256:hash.test(normalized)?normalized:null,workflowState:typeof wf.state==="string"?wf.state:"UNKNOWN",authorization:"SERVER_CASE_READ_ACCEPTED",artifactBytesVerified:false,clinicalValidated:false,assets:Object.freeze(assets),campusTransferAllowed:false,CTLinkedBronchoscopyAllowed:false});
  return current;
 }
 return Object.freeze({select,snapshot,clear});
}
root.PulmoCampusAccess=Object.freeze({create});
if(typeof module!=="undefined")module.exports=root.PulmoCampusAccess;
})(globalThis);
