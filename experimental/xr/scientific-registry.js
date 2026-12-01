/* INT07B: case-scoped scientific catalogue; local receipts never become server publications. */
(function(root){"use strict";
const check=(v,m)=>{if(!v)throw Error(m);},hash=x=>typeof x==="string"&&/^[a-f0-9]{64}$/.test(x);
const modes=Object.freeze({
 steady_airway:["physiology","anatomy","branches/branch-analysis.json"],transient_airway:["physiology","steady_airway","flow-experiment.json"],
 fluid_fem:["physiology","anatomy","domain/domain.json"],transient_fem:["physiology","anatomy","domain/domain.json"],
 arterial_haemodynamics:["haemodynamics","anatomy","regions/artery/branches/branch-analysis.json"],venous_haemodynamics:["haemodynamics","anatomy","regions/vein/branches/branch-analysis.json"],
 prepare_wall_domains:["engineering","anatomy","anatomy-receipt.json"],linear_solid:["engineering","prepare_wall_domains","coupled-preparation.json"],hyperelastic_solid:["engineering","prepare_wall_domains","coupled-preparation.json"],coupled_fsi:["engineering","prepare_wall_domains","coupled-preparation.json"],fsi_sensitivity:["engineering","prepare_wall_domains","coupled-preparation.json"]});
const unique=(assets,group,name)=>{const a=assets.filter(x=>x.group===group&&x.name===name);check(a.length===1&&hash(a[0].sha256)&&hash(a[0].asset_id)&&Number.isSafeInteger(a[0].bytes)&&a[0].bytes>0,"Unique artifact required: "+name);return a[0];};
function create(){
 let scope=null,local=new Map(),verified=new Map(),rows=[],generation=0;
 function clear(){generation++;scope=null;local.clear();verified.clear();rows=[];}
 function sync(q,jobs){
  if(!q||q.authorization!=="SERVER_CASE_READ_ACCEPTED"||q.workflowState!=="ANATOMY_REVIEW_PENDING"||!hash(q.sourceSha256)||q.clinicalValidated!==false||!Array.isArray(q.assets)||!Array.isArray(jobs)){clear();return;}
  let receipt;try{receipt=unique(q.assets,"anatomy","anatomy-receipt.json");}catch{clear();return;}
  const key=q.caseId+":"+q.sourceSha256+":"+receipt.sha256;
  if(scope?.key!==key){clear();}
  scope={key,caseId:q.caseId,sourceSha:q.sourceSha256,receipt,assets:q.assets.slice(),jobs:jobs.slice()};
  rows=jobs.filter(j=>hash(j.experiment_id)&&Object.hasOwn(modes,j.mode)&&jobs.filter(x=>x.experiment_id===j.experiment_id).length===1).map(j=>{
   let pub=null;try{if(j.state==="RESULT_REVIEW_PENDING")pub=unique(scope.assets,j.experiment_id,"publication.json");}catch{}
   const old=verified.get(j.experiment_id);const ok=pub&&old&&old.publicationSha256===pub.sha256&&root.PulmoHostedCampus.contains(scope.assets,old.required);
   if(!ok)verified.delete(j.experiment_id);
   return {id:j.experiment_id,kind:j.mode,domain:modes[j.mode][0],origin:"SERVER",status:ok?"PUBLICATION_MANIFEST_CHECKED":pub?"PUBLICATION_LISTED":j.state==="RESULT_REVIEW_PENDING"?"PUBLICATION_UNAVAILABLE":j.state,publicationAsset:pub,clinicalValidated:false};
  });
  for(const id of verified.keys())if(!rows.some(r=>r.id===id&&r.status==="PUBLICATION_MANIFEST_CHECKED"))verified.delete(id);
  for(const [id,r] of local)if(!root.PulmoHostedCampus.contains(scope.assets,r.required))local.delete(id);
 }
 function snapshot(){return scope?{caseId:scope.caseId,sourceSha:scope.sourceSha,rows:[...rows.map(r=>({...r})),...Array.from(local.values(),x=>({...x.row}))]}:null;}
 function publication(id,pub){
  check(scope,"No authorized catalogue");const row=rows.find(r=>r.id===id);check(row?.publicationAsset,"Publication unavailable");const req=pub?.request,mode=modes[row.kind];
  check(pub.schema==="pulmo.hosted-publication/1"&&pub.experiment_id===id&&req?.schema==="pulmo.hosted-experiment-request/1"&&req.mode===row.kind&&req.review_attested===true&&req.anatomy_receipt_sha256===scope.receipt.sha256&&hash(req.parent_sha256)&&req.parameters&&typeof req.parameters==="object"&&!Array.isArray(req.parameters),"Publication lineage mismatch");
  const parentGroup=mode[1]==="anatomy"?"anatomy":req.parent_experiment_id;
  check(mode[1]==="anatomy"?req.parent_experiment_id===null:hash(parentGroup)&&scope.jobs.filter(j=>j.experiment_id===parentGroup&&j.mode===mode[1]&&j.state==="RESULT_REVIEW_PENDING").length===1,"Publication parent mismatch");
  const parent=unique(scope.assets,parentGroup,mode[2]);check(parent.sha256===req.parent_sha256,"Parent digest mismatch");
  check(pub.assets&&typeof pub.assets==="object"&&!Array.isArray(pub.assets)&&Object.keys(pub.assets).length>0&&Object.keys(pub.assets).length<=32,"Invalid publication inventory");
  const listed=scope.assets.filter(a=>a.group===id&&a.name!=="publication.json");check(listed.length===Object.keys(pub.assets).length,"Incomplete publication inventory");
  const required=[scope.receipt,parent,row.publicationAsset];
  for(const [name,meta] of Object.entries(pub.assets)){const a=unique(scope.assets,id,name);check(a.sha256===meta?.sha256&&a.bytes===meta.bytes,"Publication artifact mismatch");required.push(a);}
  return {scopeKey:scope.key,generation,required:[...new Map(required.map(a=>[a.asset_id,a])).values()],parameters:req.parameters,assetCount:listed.length,parentSha256:parent.sha256,publicationSha256:row.publicationAsset.sha256};
 }
 function markPublication(id,checked){check(scope&&checked.scopeKey===scope.key&&checked.generation===generation&&rows.some(r=>r.id===id&&r.publicationAsset?.sha256===checked.publicationSha256)&&root.PulmoHostedCampus.contains(scope.assets,checked.required),"Publication no longer current");verified.set(id,checked);rows=rows.map(r=>r.id===id?{...r,status:"PUBLICATION_MANIFEST_CHECKED"}:r);}
 async function register(record,model,required){
  check(scope&&root.PulmoHostedCampus.contains(scope.assets,required),"Current anatomy required");const key=scope.key,run=generation;
  const result=await root.PulmoHostedEvidence.verify(record,{caseId:scope.caseId,sourceSha:scope.sourceSha,artifacts:required,model});
  check(run===generation&&scope?.key===key&&root.PulmoHostedCampus.contains(scope.assets,required),"Local evidence authorization changed");
  if(!result.exact)return result;
  check(local.has(result.sha256)||local.size<50,"Local catalogue capacity (50 records)");
  const p=record.payload;const canonical=root.PulmoHostedEvidence.canonical(record),bytes=new TextEncoder().encode(canonical).length;
  check(bytes+Array.from(local.entries()).filter(([id])=>id!==result.sha256).reduce((sum,[,x])=>sum+x.bytes,0)<=24*1024*1024,"Local evidence retention budget (24 MiB)");
  local.set(result.sha256,{record:JSON.parse(canonical),bytes,required:required.slice(),row:{id:result.sha256,kind:p.kind,domain:"instrument",origin:"LOCAL",status:"EXACT_REPLAY",createdAt:p.createdAt,clinicalValidated:false}});
  return result;
 }
 function reportSources(){
  check(scope,"No authorized catalogue");
  return {caseId:scope.caseId,sourceSha:scope.sourceSha,receipt:{...scope.receipt},rows:rows.map(r=>({...r})),localRecords:Array.from(local.values(),x=>JSON.parse(root.PulmoHostedEvidence.canonical(x.record))),required:[...new Map([scope.receipt,...Array.from(local.values()).flatMap(x=>x.required)].map(a=>[a.asset_id,a])).values()]};
 }
 return Object.freeze({clear,sync,snapshot,publication,markPublication,register,reportSources});
}
root.PulmoScientificRegistry=Object.freeze({create});if(typeof module!=="undefined")module.exports=root.PulmoScientificRegistry;
})(globalThis);
