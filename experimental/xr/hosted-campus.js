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
function routes(q,jobs){
 const c=describe(q,jobs);if(!c?.receiptListed)return null;
 const receipt=q.assets.find(a=>a.group==="anatomy"&&a.name==="anatomy-receipt.json");
 const list=c.surfaceListed?[Object.freeze({id:"anatomy",station:"anatomy",kind:"geometry",label:"Airway reconstruction"})]:[];
 for(const st of c.stations.filter(s=>["physiology","engineering"].includes(s.id)))for(const job of st.experiments)if(job.fieldListed&&["fluid_fem","transient_fem","linear_solid","hyperelastic_solid","coupled_fsi"].includes(job.mode))list.push(Object.freeze({id:job.id,station:st.id,kind:"field",label:job.mode.replaceAll("_"," "),experimentId:job.id}));
 return Object.freeze({schema:"pulmo.hosted-campus-routes/1",caseId:c.caseId,sourceSha256:c.sourceSha256,receiptSha256:receipt.sha256,routes:Object.freeze(list),clinicalValidated:false,CTLinkedBronchoscopyAllowed:false});
}
function route(context,id){if(context?.schema!=="pulmo.hosted-campus-routes/1"||context.clinicalValidated!==false||context.CTLinkedBronchoscopyAllowed!==false||!hash(context.sourceSha256)||!hash(context.receiptSha256)||!Array.isArray(context.routes)||context.routes.length>13)throw Error("Invalid campus context");const matches=context.routes.filter(r=>r.id===id);if(matches.length!==1)throw Error("Station route unavailable");const r=matches[0];if(r.kind==="geometry"?r.id!=="anatomy"||r.station!=="anatomy":r.kind!=="field"||!hash(r.id)||r.experimentId!==r.id||!["physiology","engineering"].includes(r.station))throw Error("Invalid station route");return r;}
function roomRoutes(context,zone){
 if(!context||!Array.isArray(context.routes)||!["anatomy","physiology","engineering"].includes(zone))return [];
 return context.routes.filter(r=>r.station===zone&&["geometry","field"].includes(r.kind));
}
function roomState(context,zone,field){
 const available=roomRoutes(context,zone),active=available.find(r=>r.id===context?.routeId),pending=context?.pending===true;
 const current=active&&!pending?active:null;
 const values=current?.kind==="field"&&field&&Number.isFinite(field.range?.[0])&&Number.isFinite(field.range?.[1])&&Number.isSafeInteger(field.sampleCount)?[String(field.quantity)+" · "+String(field.unit),(field.sampleStatistics?"Sample range ":"Scale ")+(field.sampleStatistics?.range??field.range).map(x=>x.toPrecision(5)).join(" to "),field.sampleCount+" samples"+(field.sampleStatistics?" · median "+field.sampleStatistics.median.toPrecision(5):""),field.time_s===null?"Static result":"Solved t = "+field.time_s+" s"]:[];
 return {zone,available:available.length,active:current?.id??null,ready:Boolean(current),pending,rows:zone==="intervention"?["INDEPENDENT REFERENCE ONLY","No case-linked procedure available"]:pending?["VERIFYING CASE ARTIFACTS"]:current?[current.label,...values]:available.length?["SELECT CASE EXPERIMENT",available.length+" authorized routes listed"]:["NO CASE RESULT AVAILABLE"],referenceSeparate:true};
}
function roomActionAllowed(context,zone,action,state){
 if(!state?.active||!state.tracking||state.pending||state.mode!=="anatomy"||context?.pending)return false;
 if(zone==="hub")return ["campus-anatomy","campus-physiology","campus-engineering","campus-intervention"].includes(action);
 if(!roomRoutes(context,zone).length)return false;
 return action==="hosted-room-open";
}
root.PulmoHostedCampus=Object.freeze({describe,contains,routes,route,roomRoutes,roomState,roomActionAllowed});if(typeof module!=="undefined")module.exports=root.PulmoHostedCampus;
})(globalThis);
