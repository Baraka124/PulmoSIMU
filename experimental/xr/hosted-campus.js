/* INT05A: one authorized case, explicit station-specific evidence routes. */
(function(root){"use strict";
const hash=x=>typeof x==="string"&&/^[a-f0-9]{64}$/.test(x);
const definitions=Object.freeze({
 anatomy:["steady_airway"],
 physiology:["steady_airway","transient_airway","fluid_fem","transient_fem","arterial_haemodynamics","venous_haemodynamics"],
 engineering:["prepare_wall_domains","linear_solid","hyperelastic_solid","coupled_fsi","fsi_sensitivity"],
 intervention:[]
});
function describe(q,jobs=[]){
 if(!q||q.schema!=="pulmo.hosted-campus-case/1"||q.authorization!=="SERVER_CASE_READ_ACCEPTED"||q.clinicalValidated!==false||q.CTLinkedBronchoscopyAllowed!==false||!Array.isArray(q.assets))return null;
 const ready=q.workflowState==="ANATOMY_REVIEW_PENDING"&&hash(q.sourceSha256);
 const anatomy=q.assets.filter(a=>a.group==="anatomy"),unique=(group,name)=>q.assets.filter(a=>a.group===group&&a.name===name).length===1;
 const receipt=ready&&unique("anatomy","anatomy-receipt.json"),surface=receipt&&unique("anatomy","airway-surface/airway.glb")&&unique("anatomy","airway-surface/reconstruction.json");
 const list=Object.entries(definitions).map(([id,modes])=>{
  const experiments=jobs.filter(j=>hash(j?.experiment_id)&&modes.includes(j.mode)&&j.state==="RESULT_REVIEW_PENDING").filter(j=>unique(j.experiment_id,"publication.json")).map(j=>Object.freeze({id:j.experiment_id,mode:j.mode,fieldListed:unique(j.experiment_id,"field-review.json")}));
  const groups=new Set(experiments.map(j=>j.id));
  const artifacts=id==="anatomy"?anatomy.filter(a=>/^(geometry\.json|branches\/branch-(analysis|morphometry|graph)\.json|regions\/index\.json)$/.test(a.name)):id==="intervention"?[]:q.assets.filter(a=>groups.has(a.group)&&(/experiment\.json$|^field-review\.json$|^sensitivity\.json$|^coupled-preparation\.json$/.test(a.name)));
  return Object.freeze({id,state:id==="intervention"?"REFERENCE_ONLY":id==="anatomy"?(surface?"SOURCE_SURFACE_LISTED":"SOURCE_PENDING"):experiments.length?"RESULTS_LISTED":"NO_PUBLISHED_RESULTS",experiments:Object.freeze(experiments),artifacts:Object.freeze(ready&&receipt?artifacts.slice():[]),clinicalValidated:false});
 });
 return Object.freeze({schema:"pulmo.hosted-campus-context/1",caseId:q.caseId,sourceSha256:q.sourceSha256,receiptListed:Boolean(receipt),surfaceListed:Boolean(surface),stations:Object.freeze(list),referenceProcedureSeparate:true,CTLinkedBronchoscopyAllowed:false,artifactBytesVerified:false});
}
function contains(inventory,required){return Array.isArray(inventory)&&Array.isArray(required)&&required.length>0&&required.every(a=>inventory.filter(b=>b.asset_id===a.asset_id&&b.sha256===a.sha256&&b.name===a.name&&b.group===a.group&&b.bytes===a.bytes).length===1);}
root.PulmoHostedCampus=Object.freeze({describe,contains});if(typeof module!=="undefined")module.exports=root.PulmoHostedCampus;
})(globalThis);
