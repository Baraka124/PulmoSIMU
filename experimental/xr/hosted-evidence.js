/* INT07A: portable local scientific experiment receipts. No server publication,
 * clinical authorization, patient identifiers beyond opaque case ID, or credentials.
 */
(function(root){"use strict";
const check=(v,m)=>{if(!v)throw Error(m);},sha=x=>typeof x==="string"&&/^[a-f0-9]{64}$/.test(x);
const release="324027c61a3f746b76caffeca6cd4763fe000587";
const blobs=Object.freeze({"hosted-airway":"8ebd2b5068da25bfdfb7bed49e3798f52129bf85","hosted-passage":"1b25dee48592f8f8f2c8a8f109a180076779e9e5","hosted-biomechanics":"0dbcc7792d4c25ed68ea3c869b2c435f3bd51c68","hosted-rod":"281d15ea7cdad31465e2a99d5d235e3c2c6fd8c7","hosted-contact":"34bb27b12742efef247c5366487b263d60048f33","instrument-mechanics":"a38a36f40a0046287221a6b287ae8de83255cf6f","instrument-elastica":"d1babddf4f5b5b33e9349811805231f475f26885","curved-channel-contact":"dc8110d608950bceb46a84437134e1c944d0bf52","instrument-friction":"746e49cadec92c57851e3b21ac133ac91fcfef4c","instrument-contact":"b6641ee9be8ddb8a8749abb703689f4b3eb84c34"});
const names=Object.freeze(["anatomy-receipt.json","geometry.json","branches/branch-analysis.json","branches/branch-graph.json","branches/spatial-evidence.json","branches/passage-bounds.json","airway.nii.gz","airway-surface/airway.glb","airway-surface/reconstruction.json"]);
const stages=Object.freeze({passage:["passage"],bending:["passage","bending"],contact:["passage","bending","contact"],friction:["passage","bending","contact","friction"],rod:["passage","bending","rod"]});
function canonical(v){
 if(v===null||typeof v==="boolean"||typeof v==="string")return JSON.stringify(v);
 if(typeof v==="number"){check(Number.isFinite(v),"Nonfinite evidence value");return JSON.stringify(v);}
 if(Array.isArray(v))return "["+v.map(canonical).join(",")+"]";
 check(v&&typeof v==="object"&&(Object.getPrototypeOf(v)===Object.prototype||Object.getPrototypeOf(v)===null),"Invalid evidence value");
 return "{"+Object.keys(v).sort().map(k=>JSON.stringify(k)+":"+canonical(v[k])).join(",")+"}";
}
function inventory(items){
 check(Array.isArray(items)&&items.length===names.length,"Exact scientific evidence inventory required");
 return names.map(name=>{const a=items.filter(x=>x.group==="anatomy"&&x.name===name);check(a.length===1&&sha(a[0].sha256)&&Number.isSafeInteger(a[0].bytes)&&a[0].bytes>0,"Invalid source artifact identity");return {group:"anatomy",name,sha256:a[0].sha256,bytes:a[0].bytes};});
}
function execute(model,kind,settings){
 const stagesFor=stages[kind];check(stagesFor&&settings&&Object.keys(settings).length===stagesFor.length&&stagesFor.every(k=>Object.hasOwn(settings,k)),"Invalid experiment parameter chain");
 const candidate=root.PulmoHostedPassage.search(model,settings.passage);
 if(kind==="passage")return candidate;
 check(candidate.status==="VOXEL_MODEL_CANDIDATE","Candidate replay failed");
 const bending=root.PulmoHostedBiomechanics.analyze(model,candidate,settings.bending);
 if(kind==="bending")return bending;
 if(kind==="rod")return root.PulmoHostedRod.solve(model,candidate,bending,settings.rod);
 const contact=root.PulmoHostedContact.solve(model,candidate,bending,settings.contact);
 return kind==="contact"?contact:root.PulmoHostedContact.friction(contact,settings.friction);
}
function payload({caseId,sourceSha,artifacts,kind,settings,result,createdAt}){
 check(typeof caseId==="string"&&/^[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}$/i.test(caseId)&&sha(sourceSha)&&stages[kind]&&typeof createdAt==="string"&&Number.isFinite(Date.parse(createdAt)),"Invalid case or experiment identity");
 check(result&&result.clinicalNavigationAllowed===false,"Research-only result required");
 check(settings&&Object.keys(settings).length===stages[kind].length&&stages[kind].every(k=>Object.hasOwn(settings,k)),"Invalid parameter chain");
 const p={schema:"pulmo.local-instrument-evidence/1",caseId,sourceSha,kind,createdAt,artifacts:inventory(artifacts),implementation:{referenceCommit:release,gitBlobs:blobs,runtimeIdentityVerified:false},settings,result,publication:"LOCAL_UNPUBLISHED_RESEARCH",clinicalValidated:false,hardwareCommand:false};
 const body=canonical(p);check(body.length<=8*1024*1024-256,"Evidence record exceeds budget");return JSON.parse(body);
}
async function digest(v){const bytes=new TextEncoder().encode(canonical(v));const h=await root.crypto.subtle.digest("SHA-256",bytes);return Array.from(new Uint8Array(h),x=>x.toString(16).padStart(2,"0")).join("");}
async function create(args){const p=payload(args),record={payload:p,sha256:await digest(p)};check(new TextEncoder().encode(canonical(record)).length<=8*1024*1024,"Evidence record exceeds byte budget");return record;}
async function verify(record,{caseId,sourceSha,artifacts,model}){
 check(record&&Object.keys(record).length===2&&sha(record.sha256)&&record.payload?.schema==="pulmo.local-instrument-evidence/1","Invalid evidence envelope");
 const p=record.payload;check(new TextEncoder().encode(canonical(record)).length<=8*1024*1024&&await digest(p)===record.sha256,"Evidence digest mismatch");
 check(p.caseId===caseId&&p.sourceSha===sourceSha&&canonical(p.artifacts)===canonical(inventory(artifacts)),"Case or source artifact identity changed");
 check(canonical(p)===canonical(payload({caseId,sourceSha,artifacts,kind:p.kind,settings:p.settings,result:p.result,createdAt:p.createdAt})),"Unsupported implementation or record metadata");
 const replay=execute(model,p.kind,p.settings),exact=canonical(replay)===canonical(p.result);
 return {status:exact?"EXACT_REPLAY":"NUMERICAL_OR_IMPLEMENTATION_DIFFERENCE",exact,kind:p.kind,sha256:record.sha256,result:replay,clinicalValidated:false,runtimeIdentityVerified:false};
}
root.PulmoHostedEvidence=Object.freeze({names,canonical,inventory,execute,payload,create,verify});if(typeof module!=="undefined")module.exports=root.PulmoHostedEvidence;
})(globalThis);
