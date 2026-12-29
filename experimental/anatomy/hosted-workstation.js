(function(){
"use strict";
const $=id=>document.getElementById(id),client=PulmoHostedClient.create();
const campusAccess=PulmoCampusAccess.create(client),registry=PulmoScientificRegistry.create();
let immersiveViewer=null,immersiveEvidence=null,viewerRecheck=false,campusStation='anatomy',atlasViewer=null,ctLink=null,inspection=null,inspectionRecheck=false,pendingResult=null;
let llRegistry=null,llRegistryGeneration=0;
function clearAnatomyRegistry(){clearMultiscale();llRegistryGeneration++;llRegistry=null;const host=$("ll-registry-host");if(host)host.replaceChildren();}
let registryQueued=false;
function refreshAnatomyRegistry(force=false){
 const host=$("ll-registry-host");if(!host||document.body.dataset.uiWorkspace!=="anatomy-registry"||!client.valid())return;
 if(refreshing){registryQueued=true;return;}
 const api=PulmoAnatomyRegistry,id=selected,ct=record?.workflow?.normalized?.sha256||null,inv=[...assets],key=api.inventoryKey(id,ct,inv);
 if(!force&&llRegistry?.key===key)return;
 const generation=++llRegistryGeneration,run=epoch;
 llRegistry={key,generation,required:[]};const active=()=>llRegistry?.generation===generation&&epoch===run&&selected===id&&client.valid()&&api.inventoryKey(selected,record?.workflow?.normalized?.sha256||null,assets)===key;
 const render=report=>{if(!active())return;llRegistry.report=report;api.mount(host,report,{onReload:()=>refreshAnatomyRegistry(true),onCT:id&&ct?()=>{document.dispatchEvent(new Event("pulmo-open-ct"));if($("ct-overview").hidden&&!$("inspect-ct").disabled)$("inspect-ct").click();}:null,onFocus:id?row=>{
  if(!active()||!row.geometry)return;
  if(busy||refreshing){status("Another case operation is active. Try again shortly.");return;}
  action(async token=>{if(!active())return;const atlas=llRegistry.required.find(x=>x.name==="atlas/quality.json");
   if(!atlas||!await campusAccess.revalidate(id,llRegistry.required)||!active())throw Error("Registry source authorization or identity changed");
   const q=llRegistry.atlas;await inspect(atlas,q,token,true,row.layer);
   if(token===epoch&&id===selected&&atlasViewer)document.dispatchEvent(new Event("pulmo-open-anatomy"));
  });
 }:null});};
 const atlas=inv.find(a=>a.group==="anatomy"&&a.name==="atlas/quality.json");
 if(!id||!ct||!atlas){render(api.referenceOnly(id,ct,id?"No published computational atlas is currently listed.":"Select a research case to inspect its evidence."));return;}
 const pendingRegistry=llRegistry;pendingRegistry.checking=true;
 host.replaceChildren(el("h2","Anatomy registry"),el("p","Checking the published atlas and layer evidence…"));
 const fast=!!caps?.release_features?.includes("network_context_fastpath")&&typeof client.contextAsset==="function";
 const read=async(meta,scoped=true)=>{if(meta.bytes>2097152)throw Error("Registry report exceeds metadata budget");const bytes=await (fast&&scoped?client.contextAsset(id,meta,atlas.sha256):client.asset(id,meta));if(!active())throw Error("Case changed");return JSON.parse(new TextDecoder("utf-8",{fatal:true}).decode(bytes));};
 void (async()=>{try{
  const a=await read(atlas);if(!active())return;
  const qual=inv.find(x=>x.group==="anatomy"&&x.name==="atlas/surfaces/quality.json");
  const matches=qual&&a.assets?.[qual.name]?.sha256===qual.sha256&&a.assets[qual.name].bytes===qual.bytes;
  const q=matches?await read(qual):null;if(!active())return;
  const report=api.assess({caseId:id,ct,inventory:inv,atlas:a,quality:q,atlasMeta:atlas,qualityMeta:matches?qual:null,manifest:record?.workflow?.anatomy?.assets||null});
  // Source masks, native mesh and estimates remain bound to the exact case inventory.
  const sourceNames=new Set(report.rows.flatMap(r=>[r.caseEvidence?.artifact,r.caseEvidence?.graph_artifact].filter(Boolean)));
  if(report.rows.some(r=>r.geometry))sourceNames.add("atlas/surfaces/atlas.glb");
  llRegistry.required=[atlas,...(matches?[qual]:[]),...inv.filter(x=>x.group==="anatomy"&&sourceNames.has(x.name))];llRegistry.atlas=a;
  if(inspection?.id===id)for(const item of llRegistry.required)if(!inspection.required.some(x=>x.asset_id===item.asset_id))inspection.required.push(item);
  if(!await campusAccess.revalidate(id,llRegistry.required)||!active())throw Error("Registry source authorization changed");
  render(report);
  const review=el("button","Review digital twin evidence without 3D");
  review.type="button";
  review.onclick=async()=>{
   if(!active()||busy)return;
   review.disabled=true;
   try{
    if(refreshing)status("Waiting for case refresh before reviewing evidence…");
    const until=Date.now()+30000;
    while(refreshing&&active()&&Date.now()<until)await new Promise(resolve=>setTimeout(resolve,100));
    if(!active())return;
    if(refreshing||busy){status("Case still updating. Retry evidence review.");return;}
    await action(async token=>{
     if(!active()||!await campusAccess.revalidate(id,llRegistry.required)||!active())throw Error("Registry source authorization or identity changed");
     await inspect(atlas,a,token,false,null,true);
     if(token===epoch&&id===selected)document.dispatchEvent(new Event("pulmo-open-anatomy"));
    });
   }finally{if(review.isConnected)review.disabled=false;}
  };
  host.prepend(review);
 }catch(e){if(active())render(api.referenceOnly(id,ct,"Case-specific registry unavailable: "+(e.name==="AbortError"?"transfer timed out":e.message)+". Retry evidence loading."));}finally{pendingRegistry.checking=false;}})();
}
document.addEventListener("pulmo-workspace-change",e=>{if(e.detail==="anatomy-registry")refreshAnatomyRegistry();});
/* LL.16–20: case-bound, read-only multiscale explorer. No clinical navigation. */
let msState=null,msGeneration=0;
function clearMultiscale(){msGeneration++;msState=null;$("ll-multiscale-host")?.replaceChildren();}
function refreshMultiscale(force=false){
 const host=$("ll-multiscale-host");if(!host||document.body.dataset.uiWorkspace!=="multiscale"||!client.valid()||!globalThis.PulmoMultiscaleUI)return;
 const api=PulmoMultiscale,id=selected,ct=record?.workflow?.normalized?.sha256||null,inv=[...assets],key=PulmoAnatomyRegistry.inventoryKey(id,ct,inv);
 if(!force&&msState?.key===key)return;
 const generation=++msGeneration,run=epoch;msState={generation,key};
 const active=()=>msState?.generation===generation&&epoch===run&&selected===id&&client.valid()&&PulmoAnatomyRegistry.inventoryKey(selected,record?.workflow?.normalized?.sha256||null,assets)===key;
 const render=(model,reason="")=>{if(!active())return;PulmoMultiscaleUI.mountExplorer(host,model,{registry:PulmoAnatomyRegistry,reason,valid:active,onReload:()=>refreshMultiscale(true),onCT:model?ijk=>{if(!active())return;if(busy||refreshing){status("Another case operation is active. Try again shortly.");return;}action(async t=>{if(!await campusAccess.revalidate(id,model.required)||!active())throw Error("Multiscale source authorization changed");await loadCt(t,ijk);if(active())document.dispatchEvent(new Event("pulmo-open-ct"));});}:null,onExport:model?async()=>active()&&await campusAccess.revalidate(id,model.required)&&active():null});};
 const atlasMeta=api.meta(inv,"atlas/quality.json"),graphMeta=api.meta(inv,"atlas/network-graph.json");
 if(!id||!ct||!atlasMeta||!graphMeta){render(null,"Select a case with its published computational atlas and network graph. Reference and assumed acinar model remain available.");return;}
 host.replaceChildren(el("h2","Multiscale anatomy"),el("p","Checking the published source graph, territory and vascular evidence…"));
 const read=async(meta,limit)=>{if(!meta||meta.bytes>limit)throw Error("Source metadata exceeds inspection budget");const bytes=await client.asset(id,meta);if(!active())throw Error("Case changed");return JSON.parse(new TextDecoder("utf-8",{fatal:true}).decode(bytes));};
 void(async()=>{try{const atlas=await read(atlasMeta,2*1024*1024);if(!api.matches(atlas,graphMeta)||atlas.ct_sha256!==ct)throw Error("Source graph is not bound to current atlas");const graph=await read(graphMeta,64*1024*1024);
 const optional=async(name)=>{const a=api.meta(inv,name);if(!api.matches(atlas,a))return null;try{return await read(a,8*1024*1024);}catch{return null;}};
 const territories=await optional("atlas/territories.json"),vascular=await optional("atlas/vascular.json");if(!active())return;
 const model=api.contract({caseId:id,ct,inventory:inv,atlas,graph,territories,vascular});
 if(globalThis.PulmoAnatomyFidelity){try{const q=await optional("atlas/surfaces/quality.json");if(!active())return;const audit=PulmoAnatomyFidelity.surfaceRows(model,q,atlas,inv);model.surfaceAudit=audit.rows;for(const m of audit.required)if(!model.required.some(x=>x.asset_id===m.asset_id))model.required.push(m);}catch(e){model.surfaceAuditError=e.message;}}
 if(!await campusAccess.revalidate(id,model.required)||!active())throw Error("Multiscale evidence authorization changed");render(model);
 }catch(e){if(active())render(null,"Source multiscale inspection unavailable: "+e.message);}})();
}
document.addEventListener("pulmo-workspace-change",e=>{if(e.detail==="multiscale")refreshMultiscale();});
function closeAtlas(){atlasViewer?.clear();atlasViewer=null;}
function currentCtLink(){return ctLink&&ctLink.id===selected&&ctLink.digest===record?.workflow?.normalized?.sha256?ctLink:null;}
function selectCtLink(axis){const link=currentCtLink();if(!link)return;link.axis=axis;for(const b of $("ct-overview").querySelectorAll("[data-ct-axis]"))b.setAttribute("aria-pressed",String(axis!==null&&Number(b.dataset.ctAxis)===axis));atlasViewer?.selectPlane(axis,false);}
function endInspection(){if(document.body.classList.contains("atlas-open"))setLayout("focus",false);inspection=null;closeAtlas();document.body.classList.remove("atlas-open","experiment-open");$("result").classList.remove("atlas-result");}
async function verifyInspection(){const current=inspection;if(!current||current.contextLoading||inspectionRecheck||busy)return;inspectionRecheck=true;try{const ok=await campusAccess.revalidate(current.id,current.required);if(inspection===current&&!ok){clearAnatomyRegistry();resetView();status("Inspection closed: source authorization or identity changed.");}}catch{if(inspection===current){clearAnatomyRegistry();resetView();status("Inspection closed: source verification unavailable.");}}finally{inspectionRecheck=false;}}
function closeImmersive(){const v=immersiveViewer;immersiveViewer=null;immersiveEvidence=null;v?.close();$("immersive-frame-host").replaceChildren();$("immersive-pane").hidden=true;}
function immersiveValid(evidence){if(!client.valid()||!selected)return false;if(!evidence)return !!campusAccess.snapshot();if(evidence.required){const q=campusAccess.snapshot();return q?.caseId===selected&&selected===evidence.caseId&&PulmoHostedCampus.contains(q.assets,evidence.required);}return selected===evidence.caseId&&campusAccess.anatomyEvidence()===evidence;}

async function openCampusViewer(token,routeId,index=0,timeIndex){
 if(refreshing||token!==epoch||!client.valid()||!selected)throw Error("Select an authorized case");
 const id=selected,q=campusAccess.snapshot(),context=PulmoHostedCampus.routes(q,jobs);
 const first=PulmoHostedCampus.route(context,routeId);
 closeImmersive();$("immersive-pane").hidden=false;
 let viewer=null;
 const guard=()=>{if(token!==epoch||selected!==id||!client.valid()||!viewer||immersiveViewer!==viewer)throw Error("Case access ended");};
 async function loadRoute(route,initial=false){
  // Let open() assign the viewer before asynchronous loading proceeds.
  await Promise.resolve();guard();
  const current=campusAccess.snapshot(),inv=current?.assets;if(current?.caseId!==id||current.sourceSha256!==context.sourceSha256)throw Error("Case changed");
  const unique=(g,n)=>{const a=inv.filter(x=>x.group===g&&x.name===n);if(a.length!==1)throw Error("Unique station artifact required");return a[0];};
  const receipt=unique("anatomy","anatomy-receipt.json");if(receipt.sha256!==context.receiptSha256)throw Error("Anatomy changed");
  let payload,required;
  if(route.kind==="geometry"){
   required=[receipt,unique("anatomy","airway-surface/airway.glb"),unique("anatomy","airway-surface/reconstruction.json")];
   payload=await campusAccess.loadSpatialAnatomy(id);
  }else{
   const field=unique(route.id,"field-review.json"),pub=unique(route.id,"publication.json");
   if(field.bytes>16*1024*1024||pub.bytes>1048576)throw Error("Station payload budget exceeded");
   const [fieldBytes,publicationBytes]=await Promise.all([client.asset(id,field),client.asset(id,pub)]);
   guard();const decode=b=>JSON.parse(new TextDecoder("utf-8",{fatal:true}).decode(b)),data=decode(fieldBytes),publication=decode(publicationBytes);
   const v=PulmoHostedFields.lineage(PulmoHostedFields.validate(data,field,inv),publication,inv);
   const solver=unique(route.id,data.source_asset),parent=inv.filter(a=>a.sha256===v.parentSha256&&a.group===(publication.request.parent_experiment_id??"anatomy")&&a.name===(["fluid_fem","transient_fem"].includes(v.mode)?"domain/domain.json":"coupled-preparation.json"));
   if(parent.length!==1)throw Error("Station parent unavailable");
   required=[receipt,field,pub,solver,parent[0]];
   payload={fieldBytes,publicationBytes,asset:field,inventory:required,index:initial?index:0,timeIndex:initial?timeIndex:undefined};
  }
  guard();if(!await campusAccess.revalidate(id,required))throw Error("Station authorization changed");guard();
  const evidence=Object.freeze({...payload.evidence,kind:route.kind==="field"?"numerical":"anatomy",caseId:id,required:Object.freeze(required)});
  immersiveEvidence=evidence;return {...payload,evidence};
 }
 viewer=PulmoHostedAnatomyViewer.open({container:$("immersive-frame-host"),context,initialRoute:routeId,fieldOnly:first.kind==="field",load:()=>loadRoute(first,true),transition:route=>loadRoute(route),active:e=>token===epoch&&selected===id&&(!e?client.valid():immersiveValid(e)),status:t=>{$("immersive-status").textContent=t;},onFailure:()=>{if(immersiveViewer===viewer){closeImmersive();controls();}}});
 immersiveViewer=viewer;try{await viewer.promise;guard();}catch(e){if(immersiveViewer===viewer)closeImmersive();throw e;}
}
function renderCampusAccess(){const q=campusAccess.snapshot(),context=PulmoHostedCampus.describe(q,jobs),host=$("campus-stations");$("campus-case-status").textContent=context?"Scientific campus · case "+context.caseId.slice(0,8)+" · "+q.assets.length+" listed artifacts":"Scientific campus: no authorized case selected.";
 host.replaceChildren();if(!context)return;const labels={anatomy:"Anatomy",physiology:"Physiology",engineering:"Engineering",intervention:"Intervention"};const nav=el("div",undefined,"view-tools");
 for(const station of context.stations){const b=el("button",labels[station.id]);b.type="button";b.setAttribute("aria-pressed",String(campusStation===station.id));b.onclick=()=>{campusStation=station.id;renderCampusAccess();};nav.append(b);}host.append(nav);
 const station=context.stations.find(x=>x.id===campusStation)||context.stations[0];host.append(el("p",station.id==="intervention"?"Reference procedure only · no case-linked bronchoscopy":station.state.replaceAll("_"," ").toLowerCase()+" · "+station.experiments.length+" published experiments"));
 for(const a of station.artifacts){const b=el("button",a.name+" · "+a.group.slice(0,8));b.type="button";b.disabled=busy||refreshing;b.onclick=()=>action(async run=>{const id=selected;const bytes=await client.asset(id,a);if(run!==epoch||id!==selected)return;await inspect(a,JSON.parse(new TextDecoder("utf-8",{fatal:true}).decode(bytes)),run);});host.append(b);}
 if(station.id==="intervention")host.append(el("p","Reference procedures remain separate from this authenticated case."));
}
const surface=PulmoHostedSurface.create($("surface"),$("surface-caption"));
let caps=null,rows=[],selected=null,record=null,assets=[],jobs=[],busy=false,epoch=0,refreshing=false,graph=null,flow=null,branchHighlight=null,unsupportedEdges=null,rodPreview=null,yaw=.55,pitch=.2,drag=null;
const el=(tag,text,cls)=>{const n=document.createElement(tag);if(text!==undefined)n.textContent=String(text);if(cls)n.className=cls;return n;};
const status=t=>{$("notice").textContent=t;};
const uuid=/^[0-9a-f-]{36}$/;
function renderRegistry(){
 const host=$("scientific-registry"),q=campusAccess.snapshot();
 registry.sync(q?.caseId===selected?q:null,jobs);
 const snapshot=registry.snapshot();host.replaceChildren();
 $("registry-panel").hidden=!snapshot;
 if(!snapshot)return;
 const server=snapshot.rows.filter(r=>r.origin==="SERVER"),local=snapshot.rows.filter(r=>r.origin==="LOCAL");
 host.append(el("p",server.length+" server experiments · "+local.length+" local exact replays. Session catalogue only; local records are not uploaded or published."));
 for(const [label,entries] of [["Server experiments",server],["Local reproducible instrument experiments",local]]){
  host.append(el("h4",label));
  if(!entries.length)host.append(el("p","No entries"));
  for(const entry of entries){
   const row=el("div",undefined,"job");row.append(el("strong",entry.kind.replaceAll("_"," ")),el("p",entry.domain+" · "+entry.status.replaceAll("_"," ")+" · "+entry.id.slice(0,12)));
   if(entry.createdAt)row.append(el("small",entry.createdAt));
   if(entry.origin==="SERVER"&&entry.publicationAsset){
    const button=el("button",entry.status==="PUBLICATION_MANIFEST_CHECKED"?"Recheck publication":"Check publication manifest");button.type="button";button.disabled=busy||refreshing;
    button.onclick=()=>action(async token=>{
      const id=selected,a=entry.publicationAsset;
      if(id!==snapshot.caseId||a.bytes>1048576||!client.valid()||refreshing)throw Error("Current case publication required");
      const pub=JSON.parse(new TextDecoder("utf-8",{fatal:true}).decode(await client.asset(id,a)));
      if(token!==epoch||selected!==id||!client.valid())throw Error("Case changed");
      const checked=registry.publication(entry.id,pub);
      if(!await campusAccess.revalidate(id,checked.required)||token!==epoch||selected!==id||!client.valid())throw Error("Publication authorization changed");
      registry.markPublication(entry.id,checked);
      status("Publication manifest and "+checked.assetCount+" listed result identities checked. Result bytes not independently replayed.");
    });row.append(button);
   }
   host.append(row);
  }
 }
 const exportButton=el("button","Prepare scientific evidence package");exportButton.type="button";exportButton.disabled=busy||refreshing;
 exportButton.onclick=()=>action(async token=>{
  if(refreshing||!client.valid()||selected!==snapshot.caseId)throw Error("Authorized case required");
  const source=registry.reportSources(),id=selected,Q=campusAccess.snapshot(),R=PulmoScientificReport,E=PulmoHostedEvidence;
  const guard=()=>{if(token!==epoch||selected!==id||!client.valid()||campusAccess.snapshot()!==Q)throw Error("Case authorization changed");};
  const unique=(group,name)=>{const a=Q.assets.filter(x=>x.group===group&&x.name===name);if(a.length!==1)throw Error("Required artifact unavailable: "+name);return a[0];};
  async function read(a,budget){if(a.bytes>budget)throw Error("Report artifact exceeds budget: "+a.name);const bytes=await client.asset(id,a);guard();return JSON.parse(new TextDecoder("utf-8",{fatal:true}).decode(bytes));}
  const geometryAsset=unique("anatomy","geometry.json"),receipt=await read(source.receipt,2*1024*1024),geometry=await read(geometryAsset,2*1024*1024);
  const anatomy=R.validateAnatomy(source,receipt,geometry,geometryAsset),publications=[],required=[...source.required,geometryAsset];
  // Include all available publication manifests; a failed check aborts rather than silently omitting evidence.
  for(const row of source.rows.filter(x=>x.publicationAsset)){
   const publication=await read(row.publicationAsset,1024*1024),checked=registry.publication(row.id,publication),manifestAsset=unique(row.id,R.manifests[row.kind]),manifest=await read(manifestAsset,2*1024*1024);
   publications.push({id:row.id,publication,checked,manifestAsset,manifest});required.push(...checked.required,manifestAsset);
  }
  guard();const uniqueRequired=[...new Map(required.map(a=>[a.asset_id,a])).values()];
  if(!await campusAccess.revalidate(id,uniqueRequired))throw Error("Report evidence authorization changed");guard();
  const report=await R.seal(R.build({source,anatomy,publications,createdAt:new Date().toISOString()}));guard();
  const result=$("report-downloads");result.replaceChildren();
  const text=el("p","Package prepared · "+publications.length+" checked server publications · "+source.localRecords.length+" local replay records. Contains case identities and potentially sensitive parameters; store appropriately.");
  result.append(text);
  for(const [label,body,type,ext] of [["Download machine-readable JSON",E.canonical(report),"application/json","json"],["Download printable scientific report",R.html(report),"text/html","html"]]){
   const b=el("button",label);b.type="button";b.onclick=()=>action(async t=>{
    if(t!==token||selected!==id||!client.valid()||!b.isConnected||!await campusAccess.revalidate(id,uniqueRequired)||t!==epoch||selected!==id||!client.valid()||!b.isConnected)throw Error("Reprepare the authorized report");
    const url=URL.createObjectURL(new Blob([body],{type})),link=el("a");link.href=url;link.download="PulmoSIMU-evidence-"+id.slice(0,8)+"-"+report.sha256.slice(0,12)+"."+ext;link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
   });result.append(b);
  }
  status("Scientific evidence package prepared; choose JSON or printable HTML.");
 });host.append(exportButton);
 host.append(el("small","Manifest checks verify publication bytes and listed identities; local exact replay reruns the numerical computation. Neither is clinical validation."));
}
// Mirror the conservative server gate; technical screening is not clinical validation.
function labelLikeInput(wf){
 const r=wf?.normalized?.intensity_range;
 return Array.isArray(r)&&r.length===2&&r.every(Number.isFinite)&&r[0]>=0&&r[0]<=r[1]&&r[1]<=16;
}
const stageNames={PREFLIGHT:"Input integrity",INFERENCE:"Airway inference",MASK_FRAME_VALIDATION:"Mask coordinate validation",GEOMETRY:"Airway geometry",REGIONAL_GEOMETRY:"Regional geometry",LUNG_MODEL:"Whole-lung inference",COMPUTATIONAL_ATLAS:"Computational atlas",PUBLICATION_VALIDATION:"Publication integrity"};

const diagnosticHistory=new Map();
function diagnosticAdvice(wf,configured){
 if(!wf)return "Select an authorized research case.";
 if(labelLikeInput(wf))return "Select the original chest CT in HU; do not retry a label mask.";
 if(wf.state==="ANATOMY_FAILED"){switch(wf.reason){case "EXECUTION_TIMEOUT":return "Execution exceeded its limit. Use bounded retry only if available; otherwise review worker capacity.";case "PROVIDER_OR_GEOMETRY_FAILURE":return "Review the recorded failed stage and source evidence. Do not repeatedly upload identical CT.";case "INTEGRITY_OR_STORAGE_FAILURE":return "Review artifact integrity and storage configuration before any retry.";default:return "Export case evidence and review the reported failure before requesting recovery.";}}
 if(wf.state==="ANATOMY_REVIEW_PENDING")return "Inspect derived anatomy and quality evidence; review pending is not scientific validation.";
 if(wf.state==="ANATOMY_WAITING_STORAGE")return "Wait for workspace capacity; avoid duplicate reconstruction requests.";
 if(wf.state==="NORMALIZED_REVIEW_PENDING")return configured?"Review source CT and research-input attestation before reconstruction.":"Reconstruction runtime unavailable; inspect CT or check service status.";
 return "Follow the workflow state; do not queue duplicate requests.";
}
function renderDiagnostics(){
 const h=$("case-diagnostics");if(!h)return;const wf=record?.workflow;
 if(!selected||!client.valid()||!wf){h.replaceChildren(el("p","No authorized case selected."));return;}
 const event={state:String(wf.state||"UNKNOWN"),reason:String(wf.reason||""),stage:String(wf.failed_stage||wf.progress_stage||""),retries:Number(wf.manual_retries||0)};
 let rows=diagnosticHistory.get(selected)||[];const last=rows.at(-1);if(!last||["state","reason","stage","retries"].some(k=>last[k]!==event[k])){rows=[...rows,{...event,observed_at:new Date().toISOString()}].slice(-30);diagnosticHistory.set(selected,rows);}
 const summary=el("dl",undefined,"metric-grid");for(const [k,v] of [["State",event.state],["Reason",event.reason||"Not reported"],["Stage",event.stage||"Not reported"],["Manual retries",event.retries],["Worker configured",caps?.anatomy_configured?"Yes":"No / unavailable"]])summary.append(el("dt",k),el("dd",v));
 const advice=el("p",diagnosticAdvice(wf,caps?.anatomy_configured),"diagnostic-advice"),history=el("details");history.open=!!h.querySelector("details[open]");const title=el("summary","Observed session transitions · "+rows.length);history.append(title);for(const row of [...rows].reverse())history.append(el("p",row.observed_at+" · "+row.state+(row.stage?" · "+row.stage:"")+(row.reason?" · "+row.reason:"")));
 h.replaceChildren(summary,advice,history,el("small","Session-observed transitions only; not a complete server-side audit log. Existing retry limits and permissions remain enforced."));
}
function reconstructionMessage(wf,configured){
 if(!wf?.normalized)return "Awaiting normalized input";
 if(labelLikeInput(wf)&&wf.state!=="ANATOMY_REVIEW_PENDING")return "Input blocked · label-like intensity range. Select the original chest CT in HU, not a segmentation mask.";
 if(wf.state==="ANATOMY_RUNNING")return (stageNames[wf.progress_stage]||"Airway inference")+" · running";
 if(wf.state==="ANATOMY_FAILED"){
  const messages={CT_INTENSITY_NOT_SUITABLE:"Input blocked · use the original chest CT in HU.",EXECUTION_TIMEOUT:"Execution time limit reached.",PROVIDER_OR_GEOMETRY_FAILURE:"Reconstruction worker failed.",INTEGRITY_OR_STORAGE_FAILURE:"Integrity or storage validation failed."};
  const reason=messages[wf.reason]||"Reconstruction failed.";
  const retryable=["EXECUTION_TIMEOUT","PROVIDER_OR_GEOMETRY_FAILURE"].includes(wf.reason);
  const left=Math.max(0,2-(wf.manual_retries||0));
  return reason+(stageNames[wf.failed_stage]?" Stage: "+stageNames[wf.failed_stage]+".":"")+(retryable?" Retries remaining: "+left+".":"")+(retryable&&!left?" Retry limit reached.": "");
 }
 if(wf.state==="ANATOMY_WAITING_STORAGE")return "Waiting for workspace capacity";
 if(wf.state==="ANATOMY_QUEUED")return "Reconstruction queued";
 if(wf.state==="ANATOMY_REVIEW_PENDING")return "Derived anatomy ready for research review";
 return "Normalized volume ready · "+(configured?"Reconstruction available":"Reconstruction unavailable");
}
function controls(){
 refreshAnatomyRegistry();refreshMultiscale();
 const signed=client.valid(),wf=record?.workflow,release=caps?.release_features||[];renderCampusAccess();renderRegistry();renderDiagnostics();
 $("export-evidence").disabled=!signed||busy||!selected||!release.includes("evidence");
 $("retry-anatomy").hidden=!(signed&&release.includes("bounded_retry")&&wf?.state==="ANATOMY_FAILED"&&!labelLikeInput(wf)&&["EXECUTION_TIMEOUT","PROVIDER_OR_GEOMETRY_FAILURE"].includes(wf?.reason)&&(wf?.manual_retries||0)<2);
 $("retry-anatomy").disabled=busy||!caps?.anatomy_configured;
 $("inspect-ct").disabled=!signed||busy||!wf?.normalized?.sha256;
 $("show-surface").disabled=!signed||busy||refreshing||!campusAccess.snapshot()?.assets.some(a=>a.group==="anatomy"&&a.name==="airway-surface/airway.glb");
 $("show-atlas").disabled=!signed||busy||refreshing||!assets.some(a=>a.group==="anatomy"&&a.name==="atlas/quality.json");
 $("open-immersive").disabled=$("show-surface").disabled||!!immersiveViewer;
 $("reconstruction-status").textContent=reconstructionMessage(wf,caps?.anatomy_configured);
 $("signin").hidden=signed;$("signout").hidden=!signed;$("refresh").disabled=!signed||busy;$("upload-panel").hidden=!signed;
 $("login").disabled=!client.configured||!caps?.ready||!caps?.research_intake_configured||busy;
 $("login").title=$("login").disabled?"Waiting for research access and runtime readiness":"Sign in to your research account";
 $("upload").disabled=!signed||busy||!caps?.research_intake_configured||!$("source").files.length||!$("research").checked;
 $("anatomy").disabled=!signed||busy||!caps?.anatomy_configured||wf?.state!=="NORMALIZED_REVIEW_PENDING"||labelLikeInput(wf)||!$("anatomy-review").checked;
 $("anatomy-review").disabled=!signed||labelLikeInput(wf)||wf?.state!=="NORMALIZED_REVIEW_PENDING";
 $("run").disabled=!signed||busy||!caps?.physiology_configured||!$("parent").value||!$("experiment-review").checked||!$("parameters").value.trim();
 const example=$("research-example");example.hidden=!respiratoryResults[$("mode").value];example.disabled=!signed||busy||!selected;
 const timing=$("coupled-timing");let draft=null;try{draft=JSON.parse($("parameters").value);}catch{}
 const mech=draft?.mechanics;timing.hidden=$("mode").value!=="coupled_respiration"||!mech;
 if(!timing.hidden){for(const [id,value] of [["timing-period",mech.period_s],["timing-cycles",mech.cycles],["timing-inspiration",100*(draft.inspiration_fraction??.5)]]){const field=$(id);if(document.activeElement!==field)field.value=Number.isFinite(value)?value:"";field.disabled=!signed||busy;}const duration=mech.period_s*mech.cycles,steps=mech.cycles*mech.steps_per_cycle,frac=Object.hasOwn(draft,"inspiration_fraction")?draft.inspiration_fraction:.5;const validTiming=Number.isFinite(duration)&&mech.period_s>=.5&&mech.period_s<=30&&Number.isInteger(mech.cycles)&&mech.cycles>=1&&mech.cycles<=8&&Number.isInteger(mech.steps_per_cycle)&&mech.steps_per_cycle>=40&&mech.steps_per_cycle<=200&&steps<=1000&&Number.isFinite(frac)&&frac>=.2&&frac<=.8;$("timing-summary").textContent=validTiming?duration.toFixed(1)+" s simulated · "+(60/mech.period_s).toFixed(1)+" breaths/min · final cycle assessed for periodicity":"Enter valid timing within 1000 total steps.";if(!validTiming)$("run").disabled=true;}
 const boundaryBox=$("coupled-boundary"),bound=draft?.boundary;boundaryBox.hidden=timing.hidden||bound?.constraint_profile!=="APEX_TO_BASE/1";
 if(!boundaryBox.hidden){let ok=true;for(const [id,key] of boundaryFields()){const input=$(id),v=bound[key];if(document.activeElement!==input)input.value=Number.isFinite(v)?(key==="apical_strain_fraction"?100*v:v):"";input.disabled=!signed||busy;ok=ok&&Number.isFinite(v)&&v>=0&&v<=(key==="apical_strain_fraction"?1:100);}$("boundary-summary").textContent=ok?"Assumed limits, not measured chest wall or diaphragm.":"Enter all motion limits within the stated ranges.";if(!ok)$("run").disabled=true;}
 const gate=$("experiment-gate");if(gate){const checks=[["Authorized session",signed],["Solver configuration",!!caps?.physiology_configured],["Parent selected",!!$("parent").value],["Explicit parameters present",!!$("parameters").value.trim()],["Research review attested",$("experiment-review").checked]];gate.replaceChildren(...checks.map(([name,ok])=>el("div",(ok?"✓ ":"○ ")+name)));}
 for(const b of document.querySelectorAll(".lifecycle-delete"))b.disabled=!signed||busy||refreshing||b.dataset.blocked==="true";
 $("connection").textContent=signed?"CONNECTED":caps?.ready?"RUNTIME READY":caps?"SERVICE REACHABLE":"OFFLINE";
}
function resetView(){endInspection();surface.clear();$("surface-pane").hidden=true;$("graph-pane").hidden=false;$("ct-overview").replaceChildren();$("ct-overview").hidden=true;graph=null;flow=null;branchHighlight=null;unsupportedEdges=null;rodPreview=null;$("result").replaceChildren();draw();}
function clearCase(){clearAnatomyRegistry();pendingResult=null;ctLink=null;setLayout("focus",false);$("report-downloads").replaceChildren();registry.clear();campusStation='anatomy';closeImmersive();campusAccess.clear();renderCampusAccess();selected=null;record=null;assets=[];jobs=[];resetView();$("anatomy-review").checked=false;$("experiment-review").checked=false;$("parameters").value="";render();}
function reset(){newCases.clear();newRuns.clear();reusedRuns.clear();diagnosticHistory.clear();epoch++;busy=false;refreshing=false;client.clear();rows=[];$("source").value="";$("password").value="";$("research").checked=false;$("hu").checked=false;clearCase();renderList();}
async function action(fn){
 if(busy||refreshing)return;busy=true;const token=epoch;controls();
 try{await fn(token);}
 catch(e){if(token===epoch){if(!client.valid()&&!$("signin").hidden)status("Sign-in or service request failed.");else if(!client.valid()){reset();status("Session ended. Sign in again.");}else status(e.message?.includes("CT_INTENSITY_NOT_SUITABLE")?"Input blocked: use the original CT volume, not a segmentation mask.":e.message||"Request failed.");}}
 finally{if(token===epoch){busy=false;controls();}}
}
const newCases=new Set(),newRuns=new Set(),reusedRuns=new Set();
const lifecycleEnabled=()=>!!caps?.release_features?.includes("case_experiment_lifecycle");
const runKey=(id,j)=>id+":"+j;
function dateStamp(value,legacy=false){
 const time=new Date(value||"");if(!Number.isFinite(time.getTime()))return legacy?"Date unavailable · legacy":"Date unavailable";
 return time.toLocaleString(undefined,{year:"numeric",month:"short",day:"numeric",hour:"2-digit",minute:"2-digit"})+(legacy?" · file date (legacy)":"");
}
function deletionError(e){
 return ({EXPERIMENT_HAS_DEPENDENTS:"This experiment has dependent results. Delete those first.",
  CASE_PROCESSING:"This case is processing. Wait until it finishes.",
  EXPERIMENT_PROCESSING:"This experiment is running. Wait until it finishes.",
  INGESTION_BUSY:"The computational service is busy. Wait until the current job finishes and retry.",
  DELETE_INTEGRITY_FAILURE:"Deletion stopped because storage integrity could not be verified.",
  CASE_NOT_FOUND:"This case no longer exists. Refresh the case list.",
  EXPERIMENT_NOT_FOUND:"This experiment no longer exists. Refresh the run history."})[e.code]||(e.status===429?"The computational service is busy. Wait until the current job finishes and retry.":e.message);
}
function deleteButton(label,blocked,reason,click){
 const b=el("button","Delete","lifecycle-delete");b.type="button";b.setAttribute("aria-label",label);b.dataset.blocked=String(blocked);b.disabled=busy||refreshing||blocked;b.title=reason||label;b.onclick=click;return b;
}
function removeCase(r){
 if(busy||refreshing||!lifecycleEnabled())return;
 const id=r.case_id;
 if(!window.confirm("Permanently delete case "+id.slice(0,8)+"?\n\nThis removes its original CT, normalized images, anatomy, ALL experiments and derived results. This cannot be undone. Export anything you need first."))return;
 action(async run=>{
  let result;try{result=await client.deleteCase(id);}catch(e){if(run===epoch)throw Error(deletionError(e));return;}
  if(run!==epoch)return;
  if(result?.deleted!==true||result.case_id!==id)throw Error("Deletion was not confirmed. Refresh before retrying.");
  rows=rows.filter(x=>x.case_id!==id);newCases.delete(id);diagnosticHistory.delete(id);
  for(const set of [newRuns,reusedRuns])for(const key of set)if(key.startsWith(id+":"))set.delete(key);
  if(selected===id){clearCase();document.dispatchEvent(new Event("pulmo-open-anatomy"));}
  renderList();status(result.cleanup_pending?"Case removed from inventory; storage cleanup pending.":"Case permanently deleted.");await refresh();
 });
}
function removeRun(j){
 if(busy||refreshing||!lifecycleEnabled())return;
 const id=selected,job=j.experiment_id;
 if(!id||!window.confirm("Permanently delete experiment "+job.slice(0,8)+"?\n\nIts parameters, results and derived files will be removed. The source CT, anatomical model and other experiments remain. This cannot be undone."))return;
 action(async run=>{
  let result;try{result=await client.deleteExperiment(id,job);}catch(e){if(run===epoch)throw Error(deletionError(e));return;}
  if(run!==epoch||selected!==id)return;
  if(result?.deleted!==true||result.experiment_id!==job)throw Error("Deletion was not confirmed. Refresh before retrying.");
  newRuns.delete(runKey(id,job));reusedRuns.delete(runKey(id,job));
  if(pendingResult?.experimentId===job)pendingResult=null;
  closeImmersive();resetView();campusAccess.clear();registry.clear();$("report-downloads").replaceChildren();
  assets=assets.filter(a=>a.group!==job);jobs=jobs.filter(x=>x.experiment_id!==job).map(x=>({...x,dependent_experiment_ids:(x.dependent_experiment_ids||[]).filter(v=>v!==job)}));
  $("experiment-review").checked=false;render();document.dispatchEvent(new Event("pulmo-open-experiments"));
  status(result.cleanup_pending?"Experiment removed from inventory; storage cleanup pending.":"Experiment permanently deleted.");await refresh();
 });
}
function renderList(){
 const list=$("case-list");list.replaceChildren();
 const ordered=[...rows].filter(r=>uuid.test(r.case_id)).sort((a,b)=>(Date.parse(b.received_at)||0)-(Date.parse(a.received_at)||0)||String(a.case_id).localeCompare(String(b.case_id)));
 if(client.valid()){const label=el("div",ordered.length+" research case"+(ordered.length===1?"":"s")+" · newest first","lifecycle-list-label");list.append(label);}
 for(const r of ordered){
  const row=el("div",undefined,"case-history-row"),b=el("button",undefined,"record");b.type="button";b.setAttribute("aria-pressed",String(selected===r.case_id));b.dataset.state=labelLikeInput(r.workflow)&&r.workflow?.state!=="ANATOMY_REVIEW_PENDING"?"CT_INPUT_BLOCKED":r.workflow?.state||r.state||"";
  b.append(el("strong","Case "+r.case_id.slice(0,8)),el("span",b.dataset.state.replaceAll("_"," ")),el("small","Created: "+dateStamp(r.received_at),"lifecycle-date"));
  if(newCases.has(r.case_id))b.append(el("small","Created this session","lifecycle-new"));
  b.addEventListener("click",()=>{if(busy)return;epoch++;busy=false;refreshing=false;clearCase();selected=r.case_id;record=r;status("Research case selected · inspect available source evidence.");renderList();render();refresh();});row.append(b);
  if(lifecycleEnabled()){
   const blocked=["NORMALIZING","ANATOMY_RUNNING"].includes(r.workflow?.state)||(r.case_id===selected&&jobs.some(j=>j.state==="RUNNING"));
   row.append(deleteButton("Delete case "+r.case_id.slice(0,8),blocked,blocked?"Wait for active processing to finish":"Delete this case and all its experiments",()=>removeCase(r)));
  }
  list.append(row);
 }
}
function stages(state){
 const steps=["Receipt","Normalization","Reconstruction","Geometry","Experiments"];
 const completed=jobs.some(j=>j.state==="RESULT_REVIEW_PENDING"),running=jobs.some(j=>["QUEUED","RUNNING","WAITING_STORAGE"].includes(j.state));
 let states=["pending","pending","pending","pending","pending"];
 if(state){states[0]="complete";if(state==="NORMALIZING")states[1]="running";
 if(state==="NORMALIZED_REVIEW_PENDING"||state?.startsWith("ANATOMY_"))states[1]="complete";
 if(["ANATOMY_QUEUED","ANATOMY_RUNNING","ANATOMY_WAITING_STORAGE"].includes(state))states[2]="running";
 if(state==="ANATOMY_FAILED")states[2]="failed";
 if(state==="ANATOMY_REVIEW_PENDING"){states[2]="complete";states[3]="review";}}
 if(completed)states[4]="review";else if(running)states[4]="running";
 const words={complete:"Complete",pending:"Pending",running:"Processing",failed:"Failed",review:"Review pending"};
 $("stages").replaceChildren(...steps.map((name,i)=>{const d=el("div",undefined,"stage");d.dataset.phase=states[i];d.dataset.active=String(states[i]!=="pending");d.append(el("span",states[i]==="complete"?"✓":states[i]==="failed"?"×":String(i+1).padStart(2,"0"),"stage-symbol"),el("strong",name),el("small",words[states[i]]));return d;}));
}
const respiratoryResults={dynamic_respiration:"dynamic-respiration-experiment.json",coupled_respiration:"coupled-respiration-experiment.json",cardiopulmonary:"cardiopulmonary-experiment.json"};
const regionalRequirements=["atlas/territories.json","atlas/quality.json","lung-model/lobes.nii.gz"];
const coupledRequirements=regionalRequirements;
function resultForJob(j){return j.state==="RESULT_REVIEW_PENDING"?assets.find(a=>a.group===j.experiment_id&&Object.values(respiratoryResults).includes(a.name)):null;}
async function openResult(a,run){
 const id=selected;const data=JSON.parse(new TextDecoder("utf-8",{fatal:true}).decode(await client.asset(id,a)));
 if(run!==epoch||id!==selected||!client.valid())return;
 await inspect(a,data,run);
}
function presentRespiratoryResult(host,id,required,caption){
 inspection={id,required};$("surface-pane").hidden=true;$("graph-pane").hidden=true;
 document.body.classList.add("experiment-open");document.body.classList.remove("ui-results-hidden");
 document.dispatchEvent(new Event("pulmo-open-result"));
 const close=el("button","Close result");close.type="button";close.className="experiment-close";close.onclick=()=>{resetView();document.dispatchEvent(new Event("pulmo-open-experiments"));controls();void refresh();};(host.querySelector(".dynamic-result-heading")||host).append(close);
 status(caption+" · research result review pending.");
 const next=caption==="Regional respiratory model"?"coupled_respiration":caption==="Coupled 3D respiratory model"?"cardiopulmonary":null;
 if(next){const setup=el("button",next==="coupled_respiration"?"Set up coupled 3D breathing":"Set up perfusion and gas exchange");setup.type="button";setup.className="experiment-next";setup.onclick=()=>{resetView();$("mode").value=next;parentOptions();$("parameters").value="";$("experiment-review").checked=false;document.dispatchEvent(new Event("pulmo-open-experiments"));controls();void refresh();};(host.querySelector(".dynamic-result-heading")||host).append(setup);}
}
async function respiratoryEvidence(asset,data,id,run,needs,extras=[]){
 const required=[asset,...needs.map(([name,sha])=>assets.find(x=>x.group==="anatomy"&&x.name===name&&x.sha256===sha))];
 const pub=assets.find(x=>x.group===asset.group&&x.name==="publication.json");
 if(!pub||required.some(x=>!x))throw Error("Verified respiratory source or publication unavailable");
 required.push(pub,...extras);
 const publication=JSON.parse(new TextDecoder("utf-8",{fatal:true}).decode(await client.asset(id,pub)));
 const manifest=publication?.assets?.[asset.name],mode=Object.keys(respiratoryResults).find(k=>respiratoryResults[k]===asset.name);
 if((mode==="coupled_respiration"&&((publication?.request?.network_motion_profile??null)!==(data.network_motion?.profile??null)||(publication?.request?.interface_motion_profile??null)!==(data.interface_motion?.profile??null)||(publication?.request?.temporal_audit_profile??null)!==(data.temporal_audit?.profile??null)))||publication?.schema!=="pulmo.hosted-publication/1"||publication.experiment_id!==asset.group||publication.request?.mode!==mode||publication.request?.review_attested!==true||publication.request?.parent_sha256!==data.territories_sha256||manifest?.sha256!==asset.sha256||manifest?.bytes!==asset.bytes||extras.some(a=>publication.assets?.[a.name]?.sha256!==a.sha256||publication.assets?.[a.name]?.bytes!==a.bytes))throw Error("Respiratory publication identity mismatch");
 if(run!==epoch||id!==selected||!client.valid())return null;
 if(!await campusAccess.revalidate(id,required))throw Error("Respiratory source authorization changed");
 return run===epoch&&id===selected&&client.valid()?required:null;
}
// Optional context is requested only when the user chooses a network view.
function sourceContextLoader(data,id,run){
 const atlas=assets.find(a=>a.group==="anatomy"&&a.name==="atlas/quality.json"&&a.sha256===data.atlas_quality_sha256),mesh=assets.find(a=>a.group==="anatomy"&&a.name==="atlas/surfaces/atlas.glb"),quality=assets.find(a=>a.group==="anatomy"&&a.name==="atlas/surfaces/quality.json");
 if(!atlas||!mesh||!quality||quality.bytes>2097152)return null;
 return async(progress=()=>{})=>{
  const current=inspection,guard=()=>{if(run!==epoch||id!==selected||!client.valid()||inspection!==current||current?.id!==id)throw Error("Context result closed");};
  guard();current.contextLoading=true;
  const required=[atlas,mesh,quality],fast=!!caps?.release_features?.includes("network_context_fastpath")&&typeof client.contextAsset==="function";
  const transfer=a=>fast?client.contextAsset(id,a,atlas.sha256):client.asset(id,a);
  const read=async a=>JSON.parse(new TextDecoder("utf-8",{fatal:true}).decode(await transfer(a)));
  try{
   progress("Checking published source atlas…");
   if(!fast&&!await campusAccess.revalidate(id,required))throw Error("Context authorization changed");guard();
   const a=await read(atlas);guard();
   if(![mesh,quality].every(x=>a.assets?.[x.name]?.sha256===x.sha256&&a.assets[x.name].bytes===x.bytes))throw Error("Context atlas asset identity mismatch");
   progress("Downloading verified airway and vascular geometry · "+(mesh.bytes/1048576).toFixed(1)+" MiB…");
   const [q,bytes]=await Promise.all([read(quality),transfer(mesh)]);guard();
   progress("Preparing network geometry…");
   const layers=PulmoHostedCoupledRespiration.contextLayers(data,a,q,PulmoHostedAtlas.parse(bytes));
   if(!fast&&!await campusAccess.revalidate(id,required))throw Error("Context authorization changed");guard();
   for(const x of required)if(!current.required.some(v=>v.asset_id===x.asset_id))current.required.push(x);
   return layers;
  }finally{current.contextLoading=false;}
 };
}
// Native vascular context is optional and is never connected to the assumed plexus.
function microSourceLoader(data,id,run){
 const api=PulmoMultiscale,inv=[...assets],ct=data.ct_sha256,atlasMeta=api.meta(inv,"atlas/quality.json"),graphMeta=api.meta(inv,"atlas/network-graph.json"),lobesMeta=api.meta(inv,"lung-model/lobes.nii.gz");
 if(!atlasMeta||!graphMeta||!lobesMeta||atlasMeta.sha256!==data.atlas_quality_sha256||lobesMeta.sha256!==data.lobes_mask_sha256||data.network_motion?.source_graph_sha256&&graphMeta.sha256!==data.network_motion.source_graph_sha256)return null;
 return async()=>{
  const current=inspection,active=()=>current?.id===id&&current===inspection&&epoch===run&&selected===id&&client.valid()&&record?.workflow?.normalized?.sha256===ct;
  const guard=()=>{if(!active())throw Error("Native vascular source or result changed");};
  const read=async(meta,limit)=>{guard();if(meta.bytes>limit)throw Error("Source metadata exceeds inspection budget");const bytes=await client.asset(id,meta);guard();return JSON.parse(new TextDecoder("utf-8",{fatal:true}).decode(bytes));};
  guard();current.contextLoading=true;
  try{
   const atlas=await read(atlasMeta,2097152);if(atlas.ct_sha256!==ct||!api.matches(atlas,graphMeta))throw Error("Native graph identity mismatch");
   const graph=await read(graphMeta,64*1024*1024),model=api.contract({caseId:id,ct,inventory:inv,atlas,graph});
   if(!model.required.some(a=>a.asset_id===lobesMeta.asset_id)||!["artery","vein"].some(k=>model.networks[k]))throw Error("No verified lobar vascular context available");
   const revalidate=async()=>active()&&await campusAccess.revalidate(id,model.required)&&active();
   if(!await revalidate())throw Error("Native vascular source authorization changed");guard();
   for(const a of model.required)if(!current.required.some(v=>v.asset_id===a.asset_id))current.required.push(a);
   return {model,revalidate};
  }finally{current.contextLoading=false;}
 };
}
async function loadCoupledView(asset,data,id,run){
 PulmoHostedCoupledRespiration.validate(data,assets,record?.workflow?.normalized?.sha256,PulmoHostedDynamic,asset.group);
 if(globalThis.PulmoFunctionalPhysiology)PulmoFunctionalPhysiology.build(data);
 const needs=regionalRequirements.map((n,i)=>[n,[data.territories_sha256,data.atlas_quality_sha256,data.lobes_mask_sha256][i]]);
 if(data.network_motion?.source_graph_sha256)needs.push(["atlas/network-graph.json",data.network_motion.source_graph_sha256]);
 let surface,quality,displayQuality=null,extras=[];
 if(data.surface_representation==="MASK_DERIVED_DISPLAY"){
  ({surface,quality}=PulmoHostedCoupledRespiration.displayArtifacts(data,assets,asset.group));extras=[surface,quality];
 }else{
  surface=assets.find(a=>a.group==="anatomy"&&a.name==="atlas/surfaces/atlas.glb"&&a.sha256===data.native_surface_sha256);
  needs.push(["atlas/surfaces/atlas.glb",data.native_surface_sha256],["atlas/surfaces/quality.json",data.surface_quality_sha256]);
 }
 const required=await respiratoryEvidence(asset,data,id,run,needs,extras);if(!required)return null;
 const bytes=await client.asset(id,surface);if(run!==epoch||id!==selected||!client.valid())return null;
 const parsed=PulmoHostedAtlas.parse(bytes);
 if(quality){const q=JSON.parse(new TextDecoder("utf-8",{fatal:true}).decode(await client.asset(id,quality)));PulmoHostedCoupledRespiration.validateDisplayQuality(data,q,parsed);displayQuality=q;}
 if(run!==epoch||id!==selected||!client.valid())return null;
 if(!await campusAccess.revalidate(id,required))throw Error("Motion source authorization changed");
 if(run!==epoch||id!==selected||!client.valid())return null;
 return {parsed,required,displayQuality};
}
function parentOptions(){
 const previous=$("parent").value,mode=$("mode").value;
 const list=assets.filter(a=>mode==="cardiopulmonary"?a.group!=="anatomy"&&a.name==="coupled-respiration-experiment.json":mode==="coupled_respiration"?a.group==="anatomy"&&a.name==="atlas/territories.json"&&coupledRequirements.every(n=>assets.some(x=>x.group==="anatomy"&&x.name===n)):mode==="dynamic_respiration"?a.group==="anatomy"&&a.name==="atlas/territories.json"&&assets.some(x=>x.group==="anatomy"&&x.name==="lung-model/lobes.nii.gz")&&assets.some(x=>x.group==="anatomy"&&x.name==="atlas/quality.json"):mode==="spatial_twin"?a.name==="atlas/network-graph.json"&&a.group==="anatomy":mode==="regional_twin"?a.name==="atlas/vascular.json"&&a.group==="anatomy":mode==="prepare_wall_domains"?a.name==="anatomy-receipt.json"&&assets.some(x=>x.name==="regions/airway-wall/mask.nii.gz"):["linear_solid","hyperelastic_solid","coupled_fsi","fsi_sensitivity"].includes(mode)?a.name==="coupled-preparation.json"&&a.group!=="anatomy":mode==="steady_airway"?a.name==="branches/branch-analysis.json":(mode==="fluid_fem"||mode==="transient_fem")?a.name==="domain/domain.json"&&record?.workflow?.anatomy?.domain?.volume_mesh===true&&!record?.workflow?.anatomy?.domain?.solver_budget_exceeded:mode==="arterial_haemodynamics"?a.name==="regions/artery/branches/branch-analysis.json":mode==="venous_haemodynamics"?a.name==="regions/vein/branches/branch-analysis.json":a.name==="flow-experiment.json"&&a.group!=="anatomy");
 $("parent").replaceChildren(el("option","Select verified parent"));$("parent").firstChild.value="";
 for(const a of list){const j=typeof jobs!=="undefined"?jobs.find(x=>x.experiment_id===a.group):null;const op=el("option",a.name+(a.group==="anatomy"?"":" · "+a.group.slice(0,8)+(j?.created_at?" · "+dateStamp(j.created_at,j.created_at_source==="REQUEST_FILE_MTIME"):"")));op.value=a.asset_id;$("parent").append(op);}
 if(list.some(a=>a.asset_id===previous))$("parent").value=previous;
 else if(list.length===1)$("parent").value=list[0].asset_id;
 $("parent").disabled=!list.length;
 const readiness=$("parent-readiness");
 const requirements=mode==="coupled_respiration"?coupledRequirements:mode==="dynamic_respiration"?regionalRequirements:null;
 const missing=requirements?.filter(n=>!assets.some(a=>a.group==="anatomy"&&a.name===n))||[];
 readiness.replaceChildren();
 if(!list.length){readiness.append(el("strong",selected?"No eligible parent in this case":"Select an authorized case"));
 if(selected&&missing.length){readiness.append(el("p","Missing verified artifacts:"));const ul=el("ul");for(const n of missing)ul.append(el("li",n));readiness.append(ul);
 if(mode==="coupled_respiration")readiness.append(el("p","Coupled motion requires all five native labels and matching source evidence. Missing scientific input cannot be replaced with invented geometry."));}
 else if(selected&&mode==="cardiopulmonary")readiness.append(el("p","Complete and publish a coupled 3D breathing experiment first."));
 else if(selected)readiness.append(el("p","Inspect the selected case's workflow and derived evidence."));}
 readiness.hidden=!!list.length;
 $("parameter-hint").textContent=mode==="cardiopulmonary"?"Select an immutable coupled respiration result. Explicit pulmonary pressures, vascular resistances, fresh ventilation fractions and venous gas assumptions; open-loop research only.":mode==="coupled_respiration"?"Period per breath, simulated cycles (up to 8, max 1000 total steps), inspiratory effort fraction, pressure-volume mechanics, radial and axial motion envelopes, transverse shares and effective resistance exponents. Five source lobar masks required; the research template derives a separately audited motion-display surface without changing the existing atlas.":mode==="dynamic_respiration"?"Explicit pressure swing, shared airway resistance, period and time steps; all five lobes require reference gas volumes, compliance, resistance and regional effort. No automatic CT calibration.":mode==="spatial_twin"?"Select explicit root node IDs, unique same-lobe non-seam terminal triples, viscosities, pressures, microvascular resistance. All unselected terminals assumed sealed.":mode==="regional_twin"?"Explicit effective airway dimensions, pressures, fresh ventilation fractions and vascular resistances for all five lobes. Assumed research only.":mode==="prepare_wall_domains"?"Explicit half-open native voxel ROI [[i0,i1],[j0,j1],[k0,k1]]; review wall candidate and source hashes.":mode==="fsi_sensitivity"?"Three explicit FSI runs: lower, baseline, upper. No uncertainty certification.":mode==="coupled_fsi"?"Review exact interface pairs, both mesh identities, fluid patches, solid supports and material parameters.":mode.endsWith("_solid")?"Review solid mesh, material constants, nodal constraints and face loads.":mode==="transient_fem"?"Mesh-bound pressure waveforms, equal initial patch pressures, explicit time grid.":mode.endsWith("_haemodynamics")?"Select reviewed vascular branches, one inlet waveform, explicit RCR parameters for every other terminal.":mode==="steady_airway"?"selected_branch_ids, viscosity_Pa_s, density_kg_m3, max_gap_mm, pressures_Pa, injections_m3_s, operator_selection_attested":mode==="transient_airway"?"times_s, pressure_waveforms_Pa, compliances_m3_Pa, initial_pressures_Pa, quadratic_losses_Pa_s2_m6, injection_waveforms_m3_s, operator_parameters_attested":"mesh_asset, mesh_sha256, patches, viscosity_Pa_s, density_kg_m3, operator_boundary_attested; optional flow_model";
}
function render(){
 const wf=record?.workflow;
 $("case-title").textContent=selected?"Case "+selected.slice(0,8):"No active case";const visibleState=labelLikeInput(wf)&&wf?.state!=="ANATOMY_REVIEW_PENDING"?"CT_INPUT_BLOCKED":wf?.state||"";$("case-state").textContent=visibleState.replaceAll("_"," ")||"—";$("case-state").dataset.state=visibleState;$("reconstruction-status").dataset.state=wf?.state||"";stages(wf?.state);
 const volume=$("volume");volume.replaceChildren();
 if(wf?.normalized){for(const [k,v] of [["Dimensions",wf.normalized.shape?.join(" × ")],["Spacing (mm)",wf.normalized.spacing_mm?.map(x=>Number(x).toFixed(3)).join(" × ")],["Intensity range (HU)",wf.normalized.intensity_range?.join(" … ")],["SHA-256",wf.normalized.sha256]]){volume.append(el("dt",k),el("dd",v||"—"));}
  const q=wf.normalized.quality;
  const put=(k,v)=>volume.append(el("dt",k),el("dd",v));
  put("Reconstruction input",labelLikeInput(wf)?"Blocked · label-like volume":"Intensities not blocked by label-range check · review required");
  if(q?.schema==="pulmo.ct-intake-quality/1"&&q.source_sha256===wf.normalized.sha256&&Array.isArray(q.native_extent_mm)&&Array.isArray(q.review_flags)){
   put("Technical intake QC",q.technical_status==="PASS_WITH_REVIEW_FLAGS"?"Passed · review flags":q.technical_status==="PASS"?"Passed · technical only":"Unverified");
   put("Voxel count",Number(q.voxel_count).toLocaleString("en-US"));
   put("Native coverage (mm)",q.native_extent_mm.map(x=>Number(x).toFixed(1)).join(" × "));
   put("Repeated adjacent slices",String(q.identical_adjacent_slice_pairs));
   const labels={NIFTI_METADATA_PRESENT_REVIEW:"Header metadata present; review de-identification",CONSTANT_VOLUME_REVIEW:"Constant image values",CONSTANT_SLICE_REVIEW:"Constant slice(s)",REPEATED_ADJACENT_SLICES_REVIEW:"Identical adjacent slices",ANISOTROPIC_GRID_REVIEW:"Anisotropic voxel spacing",BELOW_MINUS_1024_PRESENT_REVIEW:"Values below −1024 HU",NO_LOW_DENSITY_HU_SAMPLES_REVIEW:"No low-density HU samples"};
   put("QC flags",q.review_flags.length?q.review_flags.map(x=>labels[x]||x).join(" · "):"None detected by technical checks");
   put("Clinical / privacy review","Not established · no de-identification certification");
  }else put("Technical intake QC","Not recorded · legacy intake");
 }
 const assetHost=$("assets"),searchTerm=assetHost.querySelector("input[type=search]")?.value||"",groupValue=assetHost.querySelector("select")?.value||"all";assetHost.replaceChildren();
 const summary=el("div",undefined,"ui-evidence-summary");summary.append(el("strong",assets.length+" listed artifacts"),el("small",jobs.filter(j=>j.state==="RESULT_REVIEW_PENDING").length+" result-review pending experiments · "+jobs.filter(j=>["QUEUED","RUNNING","WAITING_STORAGE"].includes(j.state)).length+" active jobs"));assetHost.append(summary);
 const search=el("input"),filter=el("select"),count=el("small"),list=el("div");search.type="search";search.placeholder="Search artifact names";search.value=searchTerm;search.setAttribute("aria-label","Search derived artifacts");filter.setAttribute("aria-label","Artifact group");for(const [v,t] of [["all","All artifacts"],["atlas","Pulmonary atlas"],["anatomy","Other anatomy"],["experiment","Experiment results"]]){const op=el("option",t);op.value=v;filter.append(op);}filter.value=groupValue;assetHost.append(search,filter,count,list);
 for(const a of assets){const r=el("div",undefined,"asset-row"),label=el("span",a.name);label.title=a.sha256;r.append(label);
  if(a.name.endsWith("branch-graph.json")||a.name==="steady-flow.json"||a.name.endsWith("quality.json")||a.name.endsWith("branch-analysis.json")||a.name.endsWith("branch-morphometry.json")||a.name.endsWith("boundary-face-index.json")||a.name.endsWith("transient-trace.json")||a.name==="domain/domain.json"||a.name.endsWith("experiment.json")||a.name==="geometry.json"||a.name==="regions/index.json"||a.name==="lung-model/overlay.json"||a.name==="atlas/territories.json"||a.name==="atlas/vascular.json"||a.name==="atlas/network-graph.json"||a.name.endsWith("/region.json")||a.name==="interface.json"||a.name.endsWith("/node-index.json")||a.name==="coupled-preparation.json"||a.name==="field-review.json"||a.name==="sensitivity.json"){const b=el("button","Inspect");b.addEventListener("click",()=>action(async run=>{const data=JSON.parse(new TextDecoder().decode(await client.asset(selected,a)));if(run!==epoch)return;await inspect(a,data,run);}));r.append(b);}
  const b=el("button","Save");b.addEventListener("click",()=>action(async run=>{const bytes=await client.asset(selected,a);if(run!==epoch)return;const url=URL.createObjectURL(new Blob([bytes],{type:"application/octet-stream"})),link=el("a");link.href=url;link.download=a.name.split("/").pop();link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}));r.append(b);r.dataset.assetGroup=a.group==="anatomy"?(a.name.startsWith("atlas/")?"atlas":"anatomy"):"experiment";r.dataset.assetName=a.name.toLowerCase();list.append(r);
 }
 const applyFilter=()=>{let n=0;for(const row of list.children){row.hidden=!(row.dataset.assetName.includes(search.value.trim().toLowerCase())&&(filter.value==="all"||row.dataset.assetGroup===filter.value));if(!row.hidden)n++;}count.textContent=n+" of "+assets.length+" listed artifacts";};search.oninput=filter.onchange=applyFilter;applyFilter();
 const orderedJobs=[...jobs].sort((a,b)=>(Date.parse(b.created_at)||0)-(Date.parse(a.created_at)||0)||a.experiment_id.localeCompare(b.experiment_id));
 $("jobs").replaceChildren();
 if(orderedJobs.length)$("jobs").append(el("div",orderedJobs.length+" run"+(orderedJobs.length===1?"":"s")+" · newest first","lifecycle-list-label"));
 for(const j of orderedJobs){const row=el("div",undefined,"job");row.dataset.state=j.state;
 const names={dynamic_respiration:"Regional breathing",coupled_respiration:"Coupled 3D breathing",cardiopulmonary:"Perfusion and gas exchange"};row.append(el("strong",names[j.mode]||String(j.mode||"Experiment").replaceAll("_"," ")),el("span",j.state.replaceAll("_"," ").toLowerCase(),"job-state"),el("small",j.experiment_id.slice(0,8),"job-id"));
 const date=el("small","Created: "+dateStamp(j.created_at,j.created_at_source==="REQUEST_FILE_MTIME"),"lifecycle-date job-date");row.append(date);
 if(j.updated_at&&j.updated_at!==j.created_at)row.append(el("small","Updated: "+dateStamp(j.updated_at),"lifecycle-date job-date"));
 const key=runKey(selected,j.experiment_id);
 if(newRuns.has(key))row.append(el("small","Created this session","lifecycle-new job-date"));
 else if(reusedRuns.has(key))row.append(el("small","Existing request reused","lifecycle-new job-date"));
 if(j.parent_experiment_id)row.append(el("small","Parent: "+j.parent_experiment_id.slice(0,8),"lifecycle-date job-date"));
 const result=resultForJob(j),actions=el("div",undefined,"lifecycle-job-actions");
 if(result){const b=el("button","Open result");b.type="button";b.onclick=()=>action(run=>openResult(result,run));actions.append(b);}
 if(j.reason)row.append(el("p",j.reason));
 if(caps?.release_features?.includes("bounded_retry")&&caps?.physiology_configured&&j.state==="FAILED"&&["EXECUTION_TIMEOUT","ENGINE_REJECTED_CONFIGURATION_OR_RESOURCE_FAILURE"].includes(j.reason)&&(j.manual_retries||0)<2){const b=el("button","Retry same experiment");b.addEventListener("click",()=>{if(!window.confirm("Retry the same immutable experiment?"))return;action(async run=>{await client.retryExperiment(selected,j.experiment_id);if(run!==epoch)return;status("Experiment requeued.");await refresh();});});actions.append(b);}
 if(lifecycleEnabled()){
  const dependencies=j.dependent_experiment_ids||[],blocked=j.state==="RUNNING"||dependencies.length>0;
  if(dependencies.length)row.append(el("small","Required by "+dependencies.length+" dependent run"+(dependencies.length===1?"":"s")+" · delete dependent results first","lifecycle-dependency"));
  actions.append(deleteButton("Delete experiment "+j.experiment_id.slice(0,8),blocked,dependencies.length?"Delete dependent results first":blocked?"Wait until the experiment finishes":"Permanently delete experiment",()=>removeRun(j)));
 }
 if(actions.childNodes.length)row.append(actions);$("jobs").append(row);}
 parentOptions();controls();
}
async function refresh(){
 if(!client.valid()||refreshing||immersiveViewer||inspection||llRegistry?.checking)return;refreshing=true;controls();const run=epoch,id=selected;
 try{
  const list=await client.list();if(run!==epoch)return;rows=list.cases||[];renderList();
  if(id&&!rows.some(r=>r.case_id===id)){clearCase();renderList();document.dispatchEvent(new Event("pulmo-open-anatomy"));status("The selected case was removed.");return;}
  if(id){const next=await client.case(id);if(run!==epoch)return;record=next;
   try{await campusAccess.select(id);}catch(e){if(run===epoch)campusAccess.clear();}if(run!==epoch)return;renderCampusAccess();
   if(next.workflow?.state==="ANATOMY_REVIEW_PENDING"){
    const [a,j]=await Promise.all([client.assets(id),client.jobs(id)]);if(run!==epoch)return;assets=a.assets||[];jobs=j.experiments||[];
   }else{assets=[];jobs=[];}
   renderList();render();
   if(pendingResult?.caseId===id){
    const job=jobs.find(j=>j.experiment_id===pendingResult.experimentId),result=job&&resultForJob(job);
    if(result){pendingResult=null;try{await openResult(result,run);}catch(e){if(run===epoch)status("Result ready; open it in Experiments. "+e.message);}}
    else if(job?.state==="FAILED"){pendingResult=null;status("Experiment failed · "+(job.reason||"Inspect experiment diagnostics."));}
    else if(job){status("Experiment "+job.state.toLowerCase().replaceAll("_"," ")+" · result opens when verified.");}
   }
  }
 }catch(e){if(run===epoch){if(!client.valid()){reset();status("Session ended. Sign in again.");}else{clearAnatomyRegistry();campusAccess.clear();registry.clear();record=null;ctLink=null;assets=[];jobs=[];resetView();$("report-downloads").replaceChildren();render();status("Case refresh unavailable · stale artifacts withheld: "+e.message);}}}
 finally{if(run===epoch){refreshing=false;controls();if(registryQueued){registryQueued=false;refreshAnatomyRegistry();}}}
}
function scientificSummary(host,title,rows){
 host.append(el("h3",title));const dl=el("dl",undefined,"metric-grid");
 for(const [name,value,unit] of rows){if(value===undefined||value===null)continue;let s=typeof value==="number"?Number.isInteger(value)?String(value):value.toPrecision(5):String(value);dl.append(el("dt",name),el("dd",s+(unit?" "+unit:"")));}
 host.append(dl);
}
async function inspect(asset,data,run=epoch,openImmediately=false,focusLayer=null,evidenceOnly=false){
 if(inspection)resetView();else endInspection();const host=$("result");host.replaceChildren();rodPreview=null;draw();
 if(asset.group==="anatomy"&&asset.name.startsWith("atlas/")){inspection={id:selected,required:[asset]};$("surface-pane").hidden=true;$("graph-pane").hidden=true;$("ct-overview").hidden=true;const back=el("button","Close scientific inspection");back.onclick=()=>{resetView();setLayout("focus",false);controls();void refresh();};host.append(back);requestAnimationFrame(()=>host.scrollIntoView({block:"start"}));}
 if(data.schema==="pulmo.hosted-field-review/1"){
  const initial=PulmoHostedFields.validate(data,asset,assets);
  const pubs=assets.filter(a=>a.group===asset.group&&a.name==="publication.json");
  if(pubs.length!==1||pubs[0].bytes>1048576)throw Error("Verified experiment publication unavailable; refresh after backend update");
  const publication=JSON.parse(new TextDecoder("utf-8",{fatal:true}).decode(await client.asset(selected,pubs[0])));
  if(run!==epoch||!client.valid())return;
  const validated=PulmoHostedFields.lineage(initial,publication,assets);
  data={...data,fields:validated.fields};
  host.append(el("p","Verified experiment lineage and numerical samples · experiment "+validated.experimentId.slice(0,12)+" · independent overlay registration pending"));
  const source=assets.find(a=>a.group===asset.group&&a.name===data.source_asset&&a.sha256===data.source_sha256);
  if(!source||data.coordinate_units!=="mm"||!Array.isArray(data.fields)||data.fields.length<1||data.fields.length>4)throw Error("Field source identity mismatch");
  const sel=el("select"),cv=el("canvas"),legend=el("p");cv.width=900;cv.height=480;cv.className="trace-chart";cv.style;cv.setAttribute("aria-label","Numerical scalar samples, drag to orbit");cv.className="field-chart";
  for(const [i,field] of data.fields.entries()){const p=field.positions_RAS_mm,v=field.values,r=field.range;if(!Array.isArray(p)||!Array.isArray(v)||!p.length||p.length>20000||p.length!==v.length||!p.every(x=>Array.isArray(x)&&x.length===3&&x.every(Number.isFinite))||!Array.isArray(r)||r.length!==2||!r.every(Number.isFinite)||r[0]>r[1]||!v.every(x=>Number.isFinite(x)&&x>=r[0]&&x<=r[1]))throw Error("Invalid scalar field");const o=el("option",field.quantity+" ("+field.unit+")");o.value=i;sel.append(o);}
  const times=el("select");times.setAttribute("aria-label","Solved time");times.hidden=!validated.temporal;if(validated.temporal){validated.temporal.times.forEach((t,i)=>{const o=el("option","t = "+t+" s · solved step "+(validated.temporal.indices[i]+1)+"/"+validated.temporal.solvedCount);o.value=i;times.append(o);});times.value=String(validated.temporal.times.length-1);}
  // Common physical frame across quantities; no anatomy overlay or invented samples.
  const min=[Infinity,Infinity,Infinity],max=[-Infinity,-Infinity,-Infinity];
  for(const field of data.fields)for(const q of field.positions_RAS_mm)for(let k=0;k<3;k++){min[k]=Math.min(min[k],q[k]);max[k]=Math.max(max[k],q[k]);}
  const mid=min.map((x,k)=>(x+max[k])/2),extent=Math.max(...max.map((x,k)=>x-min[k]),1);
  let yaw=.55,pitch=.25,zoom=1,drag=null,projected=[],picked=null;
  const detail=el("p","Select a numerical sample to inspect its physical coordinates."),frameLabel=el("p","Common RAS frame · "+max.map((x,k)=>(x-min[k]).toFixed(2)).join(" × ")+" mm · no anatomical overlay");
  function paint(){
   const field=data.fields[Number(sel.value)],history=validated.temporal,series=history?.series[Number(sel.value)],p=field.positions_RAS_mm,v=series?series.values[Number(times.value)]:field.values,[lo,hi]=series?series.range:field.range,c=cv.getContext("2d"),scale=zoom*350/extent,cs=Math.cos(yaw),sn=Math.sin(yaw),cp=Math.cos(pitch),sp=Math.sin(pitch);
   const project=q=>{const x=q[0],y=q[1],z=q[2],a=cs*x+sn*y,b=-sn*x+cs*y;return [a,cp*z-sp*b,sp*z+cp*b];};
   c.fillStyle="#10161c";c.fillRect(0,0,cv.width,cv.height);
   projected=p.map((q,i)=>{const a=project(q.map((x,k)=>x-mid[k]));return [450+a[0]*scale,240-a[1]*scale,a[2],i];}).sort((a,b)=>a[2]-b[2]);
   const color=t=>"hsl("+Math.round(235*(1-t))+",80%,58%)";
   for(const [x,y,z,i] of projected){const t=hi===lo?.5:(v[i]-lo)/(hi-lo);c.fillStyle=color(t);c.fillRect(x-1.5,y-1.5,3,3);}
   c.font="12px system-ui";c.fillStyle="#bdc8d2";
   for(const [k,label,ink] of [[0,"R","#e38686"],[1,"A","#83c5ab"],[2,"S","#83a9e3"]]){const q=[0,0,0];q[k]=1;const a=project(q);c.strokeStyle=ink;c.fillStyle=ink;c.beginPath();c.moveTo(55,65);c.lineTo(55+36*a[0],65-36*a[1]);c.stroke();c.fillText(label,55+44*a[0],65-44*a[1]);}
   const target=extent/(zoom*5),power=10**Math.floor(Math.log10(target)),bar=Math.max(...[1,2,5].map(x=>x*power).filter(x=>x<=target));
   c.strokeStyle="#bdc8d2";c.fillStyle="#bdc8d2";c.beginPath();c.moveTo(25,440);c.lineTo(25+bar*scale,440);c.stroke();c.fillText(bar.toPrecision(3)+" mm",25,430);
   for(let i=0;i<180;i++){c.fillStyle=color(hi===lo?.5:i/179);c.fillRect(690+i,420,1,12);}
   c.fillStyle="#bdc8d2";c.textAlign="left";c.fillText(lo.toPrecision(4),690,449);c.textAlign="right";c.fillText(hi.toPrecision(4)+" "+field.unit,870,449);c.textAlign="left";
   if(picked!==null){const hit=projected.find(q=>q[3]===picked);if(hit){c.strokeStyle="#fff";c.beginPath();c.arc(hit[0],hit[1],7,0,Math.PI*2);c.stroke();detail.textContent="Sample "+(picked+1)+" · "+v[picked].toPrecision(7)+" "+field.unit+" · RAS ("+p[picked].map(x=>x.toFixed(3)).join(", ")+") mm";}}
   legend.textContent=field.quantity+" · "+lo.toPrecision(5)+" to "+hi.toPrecision(5)+" "+field.unit+" · "+p.length+" "+field.location+(history?" · solved time "+history.times[Number(times.value)]+" s · retained snapshot "+(Number(times.value)+1)+"/"+history.times.length:field.time_s===null?"":" · final solved time "+field.time_s+" s")+" · computed samples, not contours";
  }
  times.addEventListener("change",paint);
  sel.addEventListener("change",()=>{picked=null;detail.textContent="Select a numerical sample to inspect its physical coordinates.";paint();});
  cv.addEventListener("pointerdown",e=>{drag={x:e.clientX,y:e.clientY,moved:false};cv.setPointerCapture(e.pointerId);});
  cv.addEventListener("pointermove",e=>{if(!drag)return;const dx=e.clientX-drag.x,dy=e.clientY-drag.y;if(Math.abs(dx)+Math.abs(dy)>2)drag.moved=true;if(drag.moved){yaw+=dx*.01;pitch=Math.max(-1.5,Math.min(1.5,pitch+dy*.01));drag.x=e.clientX;drag.y=e.clientY;paint();}});
  cv.addEventListener("pointerup",e=>{if(drag&&!drag.moved){const b=cv.getBoundingClientRect(),x=(e.clientX-b.left)*cv.width/b.width,y=(e.clientY-b.top)*cv.height/b.height;let best=100;picked=null;for(const q of projected){const d=(q[0]-x)**2+(q[1]-y)**2;if(d<=best){best=d;picked=q[3];}}if(picked===null)detail.textContent="No sample selected.";paint();}drag=null;});
  for(const event of ["pointercancel","lostpointercapture"])cv.addEventListener(event,()=>drag=null);
  const plus=el("button","Zoom +"),minus=el("button","Zoom −"),reset=el("button","Reset");plus.onclick=()=>{zoom=Math.min(4,zoom*1.2);paint();};minus.onclick=()=>{zoom=Math.max(.25,zoom/1.2);paint();};reset.onclick=()=>{zoom=1;yaw=.55;pitch=.25;paint();};const launch=el("button","Open immersive numerical samples");launch.type="button";launch.addEventListener("click",()=>action(async token=>{if(run!==epoch)throw Error("Case changed");await openCampusViewer(token,validated.experimentId,Number(sel.value),validated.temporal?Number(times.value):0);}));host.append(sel,times,plus,minus,reset,launch,frameLabel,cv,legend,detail);paint();return;
 }
 if(data.schema==="pulmo.hosted-fsi-sensitivity/1"){
  const rows=data.runs;if(!Array.isArray(rows)||rows.length!==3)throw Error("Invalid sensitivity study");
  host.append(el("h3","Deterministic sensitivity · "+data.parameter));const table=el("table"),head=el("tr");for(const x of ["Value","Peak displacement (mm)","Peak stress (Pa)","Interface residual (mm)"])head.append(el("th",x));table.append(head);
  for(const r of rows){const tr=el("tr");for(const x of [r.value,r.peak_displacement_mm,r.peak_von_mises_Pa,r.interface_residual_mm])tr.append(el("td",Number(x).toPrecision(5)));table.append(tr);}host.append(table,el("p","Fixed geometry; three deterministic runs; not statistical uncertainty."));return;
 }
 if(data.schema==="pulmo.atlas-hydraulic-quality/1"){
  if(asset.group!=="anatomy"||data.ct_sha256!==record?.workflow?.normalized?.sha256||!assets.some(a=>a.group==="anatomy"&&a.name==="atlas/network-graph.json"&&a.sha256===data.graph_sha256)||data.clinical_navigation_allowed!==false)throw Error("Hydraulic source mismatch");
  scientificSummary(host,"Geometry-only hydraulic indicators",[["State",data.state],["Review",data.review],["Reason",data.reason]]);
  for(const [name,n] of Object.entries(data.networks??{})){
   scientificSummary(host,name,[["Graph state",n.state],["Eligible edges",n.eligible_edges],["All edges",n.total_edges],["Eligible length fraction",n.eligible_length_fraction],["Seam exclusions",n.excluded_seam_edges],["Unassigned exclusions",n.excluded_unassigned_edges_after_seam],["Cross-lobe exclusions",n.excluded_cross_lobe_edges_after_seam_unassigned]]);
   const table=el("table"),head=el("tr");for(const h of ["Lobe","Edges","Median EDT radius (mm)","Median factor (m⁻³)","Radius ×0.8","Radius ×1.2"])head.append(el("th",h));table.append(head);
   const fmt=v=>Number.isFinite(v)?v.toPrecision(4):"—";
   for(const [l,q] of Object.entries(n.lobes??{})){const tr=el("tr");for(const v of [l,q.edge_count,fmt(q.endpoint_minimum_EDT_radius_mm?.median),fmt(q.edge_hydraulic_factor_m_inv3?.median),fmt(q.radius_scale_sensitivity_median_m_inv3?.["0.8"]),fmt(q.radius_scale_sensitivity_median_m_inv3?.["1.2"])])tr.append(el("td",String(v)));table.append(tr);}host.append(table);
  }
  for(const note of data.limitations??[])host.append(el("p",note));return;
 }
 if(data.schema==="pulmo.atlas-morphometry/1"){
  scientificSummary(host,"Quantitative pulmonary anatomy",[[ "Review",data.review],["State",data.state||data.lobar?.state],["Labeled lung volume",data.lobar?.total_labeled_volume_ml,"mL"]]);
  for(const [name,q] of Object.entries(data.lobar?.lobes??{}))scientificSummary(host,name,[["Mask volume",q.volume_ml,"mL"],["Fraction of labeled lung",q.fraction_of_labeled_lung],["Face-connected components",q.components_6],["Largest component fraction",q.largest_component_fraction],["Native surface area",q.native_mesh_area_mm2,"mm²"],["Mesh minus mask volume fraction",q.mesh_mask_volume_difference_fraction],["Mesh state",q.native_mesh_state],...((q.native_slice_profiles??[]).map(p=>["Peak native "+["I","J","K"][p.axis]+" slice area",p.peak_area_mm2,"mm²"]))]);
  for(const [name,q] of Object.entries(data.networks??{}))scientificSummary(host,name,[["Graph state",q.state],["Nodes",q.nodes],["Components",q.graph_components],["Largest component node fraction",q.largest_component_node_fraction],["Nonseam terminal nodes",q.nonseam_terminal_nodes],["Nonseam junction nodes",q.nonseam_junction_nodes],["Median nonseam branch length",q.branch_length_mm?.median,"mm"],["Median minimum EDT radius",q.branch_minimum_EDT_radius_mm?.median,"mm"],["Median path/chord ratio",q.branch_path_to_chord_ratio?.median],["Excluded branches",q.closed_seam_or_zero_chord_excluded]]);
  for(const s of data.limitations??[])host.append(el("p",s));return;
 }
 if(data.schema==="pulmo.computational-atlas/1"){
  if(asset.group!=="anatomy"||record?.workflow?.normalized?.sha256!==data.ct_sha256||data.clinical_navigation_allowed!==false)throw Error("Atlas source mismatch");
  scientificSummary(host,"Patient-specific computational atlas",[["State",data.state],["Limitation",data.reason],["Lobar geometry",data.stages?.["R4.3"]?.lobar_state],["Territory state",data.stages?.["R4.3"]?.territory_state],["Assigned candidate voxels",data.stages?.["R4.3"]?.assigned_voxels],["Unassigned voxels",data.stages?.["R4.3"]?.unassigned_voxels],["Export triangles",data.stages?.["R4.6"]?.triangles]]);
  for(const [name,n] of Object.entries(data.stages?.["R4.5"]?.networks??{}))scientificSummary(host,name+" network",[["State",n.state],["Nodes",n.nodes],["Branches",n.branches],["Components",n.graph_components],["Tiles",n.tile_count],["Branch length",n.total_branch_length_mm,"mm"]]);
  for(const [name,n] of Object.entries(data.stages?.["R4.6"]?.layers??{}))host.append(el("p",name+" · "+n.state+(n.stl?" · STL research candidate":"")));
  for(const note of data.limitations??[])host.append(el("p",note));
  const morph=assets.find(a=>a.group==="anatomy"&&a.name==="atlas/morphometry-quality.json"&&data.assets?.[a.name]?.sha256===a.sha256);if(morph){const b=el("button","Quantitative anatomy report");b.type="button";b.onclick=()=>action(async t=>{const id=selected;const q=JSON.parse(new TextDecoder("utf-8",{fatal:true}).decode(await client.asset(id,morph)));if(t!==epoch||id!==selected||!await campusAccess.revalidate(id,[morph]))return;if(t!==epoch||id!==selected)return;await inspect(morph,q,t);});host.append(b);}
  const hydraulic=assets.find(a=>a.group==="anatomy"&&a.name==="atlas/hydraulic-quality.json"&&data.assets?.[a.name]?.sha256===a.sha256);if(hydraulic){const b=el("button","Regional hydraulic geometry");b.type="button";b.onclick=()=>action(async t=>{const id=selected;const q=JSON.parse(new TextDecoder("utf-8",{fatal:true}).decode(await client.asset(id,hydraulic)));if(t!==epoch||id!==selected||!await campusAccess.revalidate(id,[hydraulic]))return;if(t!==epoch||id!==selected)return;await inspect(hydraulic,q,t);});host.append(b);}
  const dtSource=el("button","Digital twin source anatomy");dtSource.type="button";host.append(dtSource);
  const dtPanel=el("div");host.append(dtPanel);
  const loadTwinEvidence=async token=>{
   const current=inspection,id=selected,ct=record?.workflow?.normalized?.sha256,inv=[...assets];
   const guard=()=>{if(token!==epoch||!client.valid()||selected!==id||record?.workflow?.normalized?.sha256!==ct||!current||inspection!==current||!dtSource.isConnected)throw Error("Digital twin source authorization changed");};
   guard();current.contextLoading=true;dtSource.disabled=true;const details=host.querySelector(".atlas-report");if(details)details.open=true;dtPanel.replaceChildren(el("p","Checking the source-bound provider artifacts…"));dtPanel.scrollIntoView({block:"start"});
   try{
    const module=await import("./dt08-hosted-source-ui.mjs");guard();
    await module.inspectHostedAnatomy({client,id,ct,inventory:inv,guard,host:dtPanel,
     revalidate:async required=>{guard();const ok=await campusAccess.revalidate(id,required);guard();return ok;},
     retain:required=>{guard();current.dtSourceRequired=required;for(const a of required)if(!current.required.some(x=>x.asset_id===a.asset_id))current.required.push(a);}});
    guard();status("Native digital twin evidence loaded · anatomical review pending.");
   }catch(e){if(token===epoch&&selected===id&&dtSource.isConnected){dtPanel.replaceChildren(el("p","Digital twin anatomy withheld: "+e.message));throw e;}}
   finally{current.contextLoading=false;if(dtSource.isConnected)dtSource.disabled=false;}
  };
  dtSource.onclick=()=>action(loadTwinEvidence);
  if(evidenceOnly){await loadTwinEvidence(run);return;}
  const glb=assets.find(a=>a.group==="anatomy"&&a.name==="atlas/surfaces/atlas.glb");
  if(glb&&data.assets?.[glb.name]?.sha256===glb.sha256&&data.assets[glb.name].bytes===glb.bytes){
   const button=el("button","Open layered 3D / VR atlas");button.type="button";host.insertBefore(button,host.children[1]||null);
   const display=assets.find(a=>a.group==="anatomy"&&a.name==="atlas/surfaces/atlas-display.glb"&&data.stages?.["R4.6"]?.display_glb==="atlas-display.glb"&&data.assets?.[a.name]?.sha256===a.sha256&&data.assets[a.name].bytes===a.bytes);
   const launch=async (token,useDisplay=false)=>{const chosen=useDisplay?display:glb;if(!chosen)throw Error("Display asset unavailable");const id=selected,bytes=await client.asset(id,chosen);
    if(token!==epoch||id!==selected||!client.valid()||!button.isConnected)return;
    if(!await campusAccess.revalidate(id,[asset,chosen]))throw Error("Atlas authorization changed");
    if(token!==epoch||id!==selected||!button.isConnected)return;
    let frame=null,frameAsset=null,qualityLayers=null;
    const candidate=assets.find(a=>a.group==="anatomy"&&a.name==="atlas/surfaces/quality.json");
    if(candidate&&data.assets?.[candidate.name]?.sha256===candidate.sha256&&data.assets[candidate.name].bytes===candidate.bytes&&candidate.bytes<=2097152){
      try{const q=JSON.parse(new TextDecoder("utf-8",{fatal:true}).decode(await client.asset(id,candidate)));if(token!==epoch||id!==selected||!button.isConnected)return;if(q.schema!=="pulmo.atlas-surfaces/1"||q.ct_sha256!==data.ct_sha256||q.glb_units!=="m"||q.glb!=="atlas.glb")throw Error("Frame evidence mismatch");if(useDisplay&&(q.display_glb!=="atlas-display.glb"||q.display_only!==true))throw Error("Display evidence mismatch");frame=PulmoHostedAtlas.frameContract(data.source_shape,data.voxel_to_ras_mm,q.model_from_ras_mm,q.ras_from_model);if(!await campusAccess.revalidate(id,[asset,chosen,candidate]))throw Error("Frame authorization changed");frameAsset=candidate;qualityLayers=q.layers??null;}catch{frame=null;frameAsset=null;qualityLayers=null;}
    }
    if(token!==epoch||id!==selected||!button.isConnected||!client.valid())return;
    if(useDisplay&&!frameAsset)throw Error("Verified display frame required");const prior=atlasViewer?.snapshotView?.();closeAtlas();host.querySelector(".atlas-viewer")?.remove();inspection.required=[...new Map([...(frameAsset?[asset,chosen,frameAsset]:[asset,chosen]),...(inspection.dtSourceRequired||[])].map(a=>[a.asset_id,a])).values()];const view=el("div",undefined,"atlas-viewer");host.insertBefore(view,button.nextSibling);button.disabled=true;
    let pickedIJK=null;const jump=el("button","Inspect selected point in CT");jump.type="button";jump.disabled=true;
    atlasViewer=PulmoHostedAtlas.create(view,bytes,()=>token===epoch&&id===selected&&client.valid()&&view.isConnected&&assets.some(a=>a.name===chosen.name&&a.sha256===chosen.sha256)&&(!frameAsset||assets.some(a=>a.name===frameAsset.name&&a.sha256===frameAsset.sha256)),frame,{displayOnly:useDisplay,qualityLayers,identity:{case_id:id,asset_sha256:chosen.sha256,ct_sha256:data.ct_sha256},onPlaneChange:p=>selectCtLink(p?.axis??null),onNativePick:ijk=>{pickedIJK=ijk;jump.disabled=!ijk;}});
    view.querySelector(".atlas-tools").prepend(jump);view.querySelector(".atlas-tools").append(dtSource);jump.onclick=()=>action(async t=>{if(!pickedIJK||t!==epoch||id!==selected||!view.isConnected)return;await loadCt(t,pickedIJK);if(t===epoch&&id===selected)document.dispatchEvent(new Event("pulmo-open-ct"));});
    if(prior&&!focusLayer)atlasViewer.restoreView(prior);
    if(focusLayer&&(!qualityLayers?.[focusLayer]||atlasViewer.mesh.layers.find(l=>l.name===focusLayer)?.idx.length/3!==qualityLayers[focusLayer].faces||!atlasViewer.focusLayer(focusLayer))){closeAtlas();view.remove();button.disabled=false;throw Error("Selected native structure does not match its published surface audit");}
    const link=currentCtLink();if(link){atlasViewer.setPlanes(link.planes);atlasViewer.selectPlane(link.axis,false);}
    if(display){const toggle=el("button",useDisplay?"Native scientific geometry":"Refined display geometry");toggle.type="button";toggle.className="atlas-representation";toggle.onclick=()=>action(t=>launch(t,!useDisplay));view.querySelector('.atlas-tools').prepend(toggle);}
    host.querySelector(".atlas-deviation")?.remove();if(qualityLayers){const section=el("details",undefined,"atlas-deviation");section.append(el("summary","Sampled reconstruction deviation · RAS projection"));const picker=el("select"),plot=el("canvas"),legend=el("p");plot.width=520;plot.height=300;plot.style.maxWidth="100%";plot.setAttribute("aria-label","Coronal projection of sampled native-to-display upper-bound distances");for(const [name,q] of Object.entries(qualityLayers)){if(q?.triangle_comparison?.sample_map?.frame!=="RAS_MM")continue;const o=el("option",name);o.value=name;picker.append(o);}const paint=()=>{const points=(qualityLayers[picker.value]?.triangle_comparison?.sample_map?.points??[]).slice(0,128).filter(p=>Array.isArray(p.ras_mm)&&p.ras_mm.length===3&&p.ras_mm.every(Number.isFinite)&&Number.isFinite(p.upper_mm)&&p.upper_mm>=0);const c=plot.getContext("2d");c.fillStyle="#101820";c.fillRect(0,0,520,300);if(!points.length){legend.textContent="No spatial samples published for this layer.";return;}const x=points.map(p=>p.ras_mm[0]),z=points.map(p=>p.ras_mm[2]),xmin=Math.min(...x),zmin=Math.min(...z),scale=Math.min(480/Math.max(1,Math.max(...x)-xmin),260/Math.max(1,Math.max(...z)-zmin)),max=Math.max(.001,...points.map(p=>p.upper_mm));for(const p of points){c.fillStyle="hsl("+Math.round(210*(1-p.upper_mm/max))+" 75% 55%)";c.beginPath();c.arc(20+(p.ras_mm[0]-xmin)*scale,280-(p.ras_mm[2]-zmin)*scale,3,0,Math.PI*2);c.fill();}legend.textContent=points.length+" native surface samples · blue 0 mm to red "+max.toFixed(2)+" mm · upper-bound estimates, not clinical thresholds."};picker.onchange=paint;section.append(picker,plot,legend);paint();host.append(section);}
    const report=host.querySelector(".atlas-report")||el("details",undefined,"atlas-report");if(!report.firstChild)report.append(el("summary","Scientific atlas report · expand for geometry and quality metrics"));for(const child of [...host.children])if(child!==view&&child!==button&&child!==host.firstElementChild&&child!==report)report.append(child);host.append(report);host.classList.add("atlas-result");document.body.classList.add("atlas-open");requestAnimationFrame(()=>window.dispatchEvent(new Event("resize")));
   };const openPreferred=async t=>{if(display){try{await launch(t,true);return;}catch(e){if(t!==epoch||!client.valid())return;button.disabled=false;status("Refined display unavailable; opening verified native atlas.");}}await launch(t,false);};button.onclick=()=>action(openPreferred);if(openImmediately){if(focusLayer)await launch(run,false);else await openPreferred(run);}
  }else host.append(el("p","No verified combined GLB is available for this case."));return;
 }
 if(data.schema==="pulmo.atlas-territories/1"){
  scientificSummary(host,"Lobar geometry and estimated territories",[["Lobar state",data.lobar_geometry?.state],["Territory state",data.territories?.state],["Assigned voxels",data.territories?.assigned_voxels],["Unassigned voxels",data.territories?.unassigned_voxels],["Seed count",data.territories?.seeds?.length]]);
  for(const [name,l] of Object.entries(data.lobar_geometry?.lobes??{})){const t=data.territories?.lobes?.[name];scientificSummary(host,name,[["Volume",l.volume_ml,"mL"],["Terminal seeds",t?.seed_count],["Assigned voxels",t?.assigned_voxels],["Ambiguous voxels",t?.ambiguous_voxels],["Unassigned voxels",t?.unassigned_voxels]]);}
  for(const i of data.lobar_geometry?.interfaces??[])if(i.area_mm2>0)host.append(el("p",i.lobes.join(" / ")+" · "+i.area_mm2.toFixed(2)+" mm² shared voxel faces"+(i.cross_bilateral?" · cross-bilateral review":"")));
  host.append(el("p","Interface measurements are not observed fissures. Estimated terminal territories are not named bronchopulmonary segments or ventilation estimates."));return;
 }
 if(data.schema==="pulmo.atlas-networks/1"){
  host.append(el("h3","Source graph selection · node and edge IDs"),el("p","Node IDs are zero-based. Terminal triples require the same nonzero lobe label and source-connected roots. No automatic anatomical bridges."));
  for(const [name,g] of Object.entries(data.networks)){
   scientificSummary(host,name,[["State",g.state],["Nodes",g.nodes_ijk.length],["Edges",g.edges.length]]);
   const selector=el("select");for(let l=0;l<=5;l++){const o=el("option",["All lobes","LUL","LLL","RUL","RML","RLL"][l]);o.value=l;selector.append(o);}
   const result=el("pre");const render=()=>{const l=Number(selector.value);const rows=[];for(let i=0;i<g.degrees.length;i++)if(g.degrees[i]===1&&!g.seam_nodes[i]&&(!l||g.node_lobes[i]===l))rows.push(i+" · lobe "+g.node_lobes[i]+" · RAS "+g.nodes_ras_mm[i].map(x=>x.toFixed(1)).join(", "));result.textContent=rows.slice(0,200).join("\n")+"\n"+rows.length+" eligible terminal nodes (first 200 shown)";};selector.addEventListener("change",render);host.append(selector,result);render();
  }return;
 }
 if(data.schema==="pulmo.cardiopulmonary-experiment/1"){
  const id=selected, pubAsset=assets.find(a=>a.group===asset.group&&a.name==="publication.json");
  if(!pubAsset)throw Error("Cardiopulmonary publication unavailable");
  const pub=JSON.parse(new TextDecoder().decode(await client.asset(id,pubAsset)));
  if(run!==epoch||id!==selected||!client.valid())return;
  const parent=PulmoHostedCardiopulmonary.validate(data,pub,asset,assets,record?.workflow?.normalized?.sha256);
  if(!await campusAccess.revalidate(id,[asset,pubAsset,parent]))throw Error("Cardiopulmonary authorization changed");
  if(run!==epoch||id!==selected||!client.valid())return;
  const breathing=JSON.parse(new TextDecoder("utf-8",{fatal:true}).decode(await client.asset(id,parent)));
  const view=await loadCoupledView(parent,breathing,id,run);if(!view)return;
  if(data.results.frames.length!==breathing.last_cycle.frames.length||data.results.frames.some((f,i)=>f.time_s!==breathing.last_cycle.frames[i].time_s))throw Error("Cardiopulmonary time grid mismatch");
  if(run!==epoch||id!==selected||!client.valid())return;
  PulmoHostedDynamic.mount(host,breathing,()=>run===epoch&&id===selected&&client.valid()&&host.isConnected,{surfaceFactory:canvas=>PulmoHostedCoupledRespiration.create(canvas,view.parsed,breathing),cardiopulmonary:data,acinarSource:{ct_sha256:data.ct_sha256,cardiopulmonary_sha256:asset.sha256,respiration_sha256:parent.sha256,review:"PENDING"},revalidateSource:async()=>run===epoch&&id===selected&&client.valid()&&await campusAccess.revalidate(id,[asset,pubAsset,parent])&&run===epoch&&id===selected&&client.valid(),displayQuality:view.displayQuality,loadContext:sourceContextLoader(breathing,id,run),loadMicroSource:microSourceLoader(breathing,id,run),validationSource:{ct_sha256:breathing.ct_sha256,lobes_mask_sha256:breathing.lobes_mask_sha256,respiration_sha256:parent.sha256,cardiopulmonary_sha256:asset.sha256},validateExport:async()=>run===epoch&&id===selected&&client.valid()&&await campusAccess.revalidate(id,[asset,pubAsset,...view.required])&&run===epoch&&id===selected&&client.valid()});
  if(!globalThis.PulmoFunctionalPhysiology){const summary=el("details");summary.append(el("summary","Cardiopulmonary cycle-mean gas exchange and evidence"));host.append(summary);PulmoHostedCardiopulmonary.mount(summary,data);}
  presentRespiratoryResult(host,id,[asset,pubAsset,...view.required],"Cardiopulmonary model");return;
 }
 if(data.schema==="pulmo.coupled-respiration-experiment/1"){
  const id=selected,view=await loadCoupledView(asset,data,id,run);if(!view)return;
  PulmoHostedDynamic.mount(host,data,()=>run===epoch&&id===selected&&client.valid()&&host.isConnected,{surfaceFactory:canvas=>PulmoHostedCoupledRespiration.create(canvas,view.parsed,data),displayQuality:view.displayQuality,loadContext:sourceContextLoader(data,id,run),validationSource:{ct_sha256:data.ct_sha256,lobes_mask_sha256:data.lobes_mask_sha256,respiration_sha256:asset.sha256,cardiopulmonary_sha256:null},validateExport:async()=>run===epoch&&id===selected&&client.valid()&&await campusAccess.revalidate(id,view.required)&&run===epoch&&id===selected&&client.valid()});
  presentRespiratoryResult(host,id,view.required,"Coupled 3D respiratory model");
  return;
 }
 if(data.schema==="pulmo.dynamic-respiration-experiment/1"){
  PulmoHostedDynamic.validate(data,assets,record?.workflow?.normalized?.sha256);
  const id=selected,required=await respiratoryEvidence(asset,data,id,run,[[regionalRequirements[0],data.territories_sha256],[regionalRequirements[1],data.atlas_quality_sha256],[regionalRequirements[2],data.lobes_mask_sha256]]);
  if(!required)return;
  PulmoHostedDynamic.mount(host,data,()=>run===epoch&&id===selected&&client.valid()&&host.isConnected);
  presentRespiratoryResult(host,id,required,"Regional respiratory model");
  return;
 }
 if(data.schema==="pulmo.spatial-twin-experiment/1"){
  host.append(el("h3","Spatial respiratory network · research only"),el("p","Terminal markers are spatial samples, not measured perfusion. Unpaired territories remain unresolved."));
  const options=el("select");for(const [i,n] of ["Baseline",...data.scenarios.map(s=>s.scenario.name)].entries()){const o=el("option",n);o.value=i;options.append(o);}
  const canvas=el("canvas");canvas.width=640;canvas.height=420;const details=el("div");host.append(options,canvas,details);
  const paint=()=>{const i=Number(options.value),r=i?data.scenarios[i-1]:data.baseline;const c=canvas.getContext("2d");c.fillStyle="#151a20";c.fillRect(0,0,640,420);const t=r.terminals;const xs=t.map(x=>x.ras_mm[0]),zs=t.map(x=>x.ras_mm[2]),xmin=Math.min(...xs),xmax=Math.max(...xs),zmin=Math.min(...zs),zmax=Math.max(...zs);const scale=Math.min(560/Math.max(1,xmax-xmin),340/Math.max(1,zmax-zmin));c.fillStyle="#b9c9d8";c.font="14px sans-serif";c.fillText("RAS coronal projection · V/Q sample markers",20,22);for(const q of t){const ratio=q.V_Q;c.fillStyle=ratio===null?"#999":ratio<.5?"#527fcb":ratio>2?"#cf6065":"#d4b673";c.beginPath();c.arc(40+(q.ras_mm[0]-xmin)*scale,380-(q.ras_mm[2]-zmin)*scale,5,0,Math.PI*2);c.fill();}details.replaceChildren();scientificSummary(details,"Conservation and coverage",[["Airway residual",r.residual_m3_s.airway,"m³/s"],["Vascular residual",r.residual_m3_s.vascular,"m³/s"],["Unresolved airway nodes",r.unresolved_nodes.airway],["Unresolved artery nodes",r.unresolved_nodes.artery],["Unresolved vein nodes",r.unresolved_nodes.vein],["Paired territories",t.filter(q=>q.territory_id!==null).length]]);for(const q of t.slice(0,100))scientificSummary(details,"Terminal "+q.pair_id,[["Territory ID",q.territory_id],["Lobe label",q.lobe_label],["Fresh ventilation",q.fresh_L_min,"L/min"],["Blood flow",q.blood_L_min,"L/min"],["V/Q",q.V_Q]]);details.append(el("p","First 100 terminal results shown; full edge flows, nodal pressures and scenario arrays in the result JSON. Blue V/Q below 0.5; gold 0.5–2; red above 2; grey unresolved. Illustrative display thresholds only."));};options.addEventListener("change",paint);paint();for(const l of data.limitations)host.append(el("p",l));return;
 }
 if(data.schema==="pulmo.regional-twin-experiment/1"){
  scientificSummary(host,"R4.14 · Integrated regional research experiment",[["Model",data.model],["Parameter provenance",data.parameter_source],["Review",data.review]]);
  const sf=data.structure_function;
  if(sf){
   if(data.ct_sha256!==record?.workflow?.normalized?.sha256||!assets.some(a=>a.group==="anatomy"&&a.name==="atlas/vascular.json"&&a.sha256===data.atlas_vascular_sha256)||sf.hydraulic_sha256&&!assets.some(a=>a.group==="anatomy"&&a.name==="atlas/hydraulic-quality.json"&&a.sha256===sf.hydraulic_sha256))throw Error("Regional evidence source mismatch");
   const controls=el("div"),select=el("select"),panel=el("div");select.setAttribute("aria-label","Regional model scenario");
   for(const [i,name] of ["Baseline",...data.scenarios.map(s=>s.scenario.name)].entries()){const o=el("option",name);o.value=i;select.append(o);}controls.append(el("h3","Regional anatomy and modeled function"),select);host.append(controls,panel);
   const fmt=v=>Number.isFinite(v)?v.toPrecision(4):"—",pct=v=>Number.isFinite(v)?(100*v).toFixed(1)+"%":"—";
   const paint=()=>{panel.replaceChildren();const i=Number(select.value),r=i?data.scenarios[i-1]:data.baseline;
    scientificSummary(panel,"Selected model",[["Fresh ventilation proxy",r.totals.fresh_ventilation_L_min,"L/min"],["Blood flow proxy",r.totals.blood_flow_L_min,"L/min"],["V/Q",r.totals.V_Q],["Geometry evidence",sf.hydraulic_state]]);
    const table=el("table"),head=el("tr");for(const name of ["Lobe","Labeled volume","Modeled V share","Modeled Q share","V (L/min)","Q (L/min)","V/Q","Δ V/Q"])head.append(el("th",name));table.append(head);
    for(const [l,q] of Object.entries(sf.lobes)){const x=r.lobes[l],tr=el("tr");tr.append(el("td",l));for(const v of [q.labeled_volume_fraction,x.ventilation_fraction,x.perfusion_fraction]){const cell=el("td",pct(v));if(Number.isFinite(v)){const meter=el("meter");meter.min=0;meter.max=1;meter.value=v;meter.style.cssText="display:block;width:100%;min-width:42px;height:7px;";meter.setAttribute("aria-label",pct(v));cell.append(meter);}tr.append(cell);}for(const v of [fmt(x.fresh_ventilation_L_min),fmt(x.blood_flow_L_min),fmt(x.V_Q),fmt(x.V_Q-data.baseline.lobes[l].V_Q)])tr.append(el("td",v));table.append(tr);}panel.append(table);
    const more=el("details");more.append(el("summary","Geometry coverage and scenario range"));for(const [l,q] of Object.entries(sf.lobes)){scientificSummary(more,l,[["Unassigned territory fraction",pct(q.unassigned_territory_fraction)],["Airway mask volume",q.mask_volumes_ml.airway,"mL"],["Artery mask volume",q.mask_volumes_ml.artery,"mL"],["Vein mask volume",q.mask_volumes_ml.vein,"mL"],["Airway eligible edges",q.geometry.airway?.edge_count??"Unavailable"],["Median airway edge factor",q.geometry.airway?.median_factor_m_inv3,"m⁻³"],["Median artery edge factor",q.geometry.artery?.median_factor_m_inv3,"m⁻³"],["Median vein edge factor",q.geometry.vein?.median_factor_m_inv3,"m⁻³"],["Scenario V range (L/min)",fmt(q.scenario_envelope.fresh_ventilation_L_min.min)+" – "+fmt(q.scenario_envelope.fresh_ventilation_L_min.max)],["Scenario Q range (L/min)",fmt(q.scenario_envelope.blood_flow_L_min.min)+" – "+fmt(q.scenario_envelope.blood_flow_L_min.max)],["Scenario V/Q range",fmt(q.scenario_envelope.V_Q.min)+" – "+fmt(q.scenario_envelope.V_Q.max)]]);}panel.append(more);
    if(sf.model_inputs){const assumptions=el("details");assumptions.append(el("summary","Explicit equivalent-circuit inputs"));const m=sf.model_inputs;scientificSummary(assumptions,"Boundary assumptions",[["Parameter source",sf.parameter_source],["Air viscosity",m.air_viscosity_Pa_s,"Pa·s"],["Airway inlet",m.airway_inlet_pressure_Pa,"Pa"],["Alveolar pressure",m.alveolar_pressure_Pa,"Pa"],["Arterial pressure",m.arterial_pressure_Pa,"Pa"],["Venous pressure",m.venous_pressure_Pa,"Pa"]]);for(const [l,q] of Object.entries(m.lobes)){const change=i&&data.scenarios[i-1].scenario.lobe===l?data.scenarios[i-1].scenario.factors:{};scientificSummary(assumptions,l,[["Effective airway length",q.airway_length_mm,"mm"],["Effective airway radius",q.airway_radius_mm*(change.airway_radius_factor??1),"mm"],["Fresh fraction",q.fresh_fraction*(change.fresh_fraction_factor??1)],["Arterial resistance",q.arterial_resistance_Pa_s_m3*(change.arterial_resistance_factor??1),"Pa·s/m³"],["Microvascular resistance",q.microvascular_resistance_Pa_s_m3*(change.microvascular_resistance_factor??1),"Pa·s/m³"],["Venous resistance",q.venous_resistance_Pa_s_m3*(change.venous_resistance_factor??1),"Pa·s/m³"]]);}panel.append(assumptions);}
    panel.append(el("p",sf.interpretation));};
   select.onchange=paint;paint();
  }
  const detailHost=sf?el("details"):host;if(sf){detailHost.append(el("summary","Full solver results and scenario deltas"));host.append(detailHost);}
  const display=(title,result)=>{
   scientificSummary(detailHost,title,[["Fresh ventilation",result.totals.fresh_ventilation_L_min,"L/min"],["Blood flow",result.totals.blood_flow_L_min,"L/min"],["V/Q",result.totals.V_Q]]);
   for(const [name,r] of Object.entries(result.lobes))scientificSummary(detailHost,name,[["Airway resistance",r.airway_resistance_Pa_s_m3,"Pa·s/m³"],["Fresh ventilation proxy",r.fresh_ventilation_L_min,"L/min"],["Vascular resistance",r.vascular_resistance_Pa_s_m3,"Pa·s/m³"],["Perfusion proxy",r.blood_flow_L_min,"L/min"],["V/Q",r.V_Q],["Pre-microvascular pressure",r.pre_microvascular_pressure_Pa,"Pa"],["Post-microvascular pressure",r.post_microvascular_pressure_Pa,"Pa"],["Pressure balance residual",r.pressure_balance_residual_Pa,"Pa"]]);
  };
  display("Baseline",data.baseline);
  for(const s of data.scenarios){display(s.scenario.name,s);scientificSummary(detailHost,"Change vs baseline",[["Fresh ventilation",s.delta_totals.fresh_ventilation_L_min,"L/min"],["Blood flow",s.delta_totals.blood_flow_L_min,"L/min"],["V/Q",s.delta_totals.V_Q]]);}
  for(const limitation of data.limitations)host.append(el("p",limitation));return;
 }
 if(data.schema==="pulmo.atlas-vascular/1"){
  for(const [name,n] of Object.entries(data.networks??{}))scientificSummary(host,name+" provider mask",[["State",n.state],["Volume",n.volume_ml,"mL"],["Face-connected components",n.face_connected_components],["Other vascular overlap",n.other_vascular_mask_overlap_voxels],["Airway overlap",n.airway_overlap_voxels]]);
  const regional=data.regional_correspondence;
  if(regional){
   scientificSummary(host,"R4.9 · Regional spatial correspondence",[["State",regional.state],["Method",regional.method],["Terminal territories",regional.terminal_occupancy?.length]]);
   for(const [name,r] of Object.entries(regional.lobes??{})){
    scientificSummary(host,name,[["Lobe voxels",r.lobe_voxels],["Assigned territory voxels",r.assigned_voxels],["Unresolved territory voxels",r.unassigned_voxels]]);
    for(const [structure,v] of Object.entries(r.structures??{}))scientificSummary(host,name+" · "+structure,[["State",v.state],["Mask volume",v.mask_volume_ml,"mL"],["Assigned mask voxels",v.assigned_mask_voxels],["Unresolved mask voxels",v.unassigned_mask_voxels],["Graph state",v.graph_state],["Graph nodes",v.graph_nodes]]);
   }
   scientificSummary(host,"Outside lobar labels (mask voxels)",Object.entries(regional.outside_lobe_mask_voxels??{}));
   host.append(el("p","Spatial overlap only: terminal occupancy does not identify supplying vessels, blood flow, ventilation or V/Q."));
  }
  host.append(el("p","Separate arterial and venous labels. No flow direction, perfusion, shunts or cross-network connectivity inferred."));return;
 }
 if(data.schema==="pulmo.atlas-surfaces/1"){
  scientificSummary(host,"Common-frame mesh evidence",[["State",data.state],["Triangles",data.triangles],["GLB units",data.glb_units],["STL units",data.stl_units],["Print certified",data.print_certified]]);
  for(const [name,n] of Object.entries(data.layers??{}))scientificSummary(host,name,[["State",n.state],["Faces",n.faces],["Boundary edges",n.boundary_edges],["Nonmanifold edges",n.nonmanifold_edges],["Closed oriented manifold",n.closed_oriented_edge_vertex_manifold],["Volume error fraction",n.mesh_minus_mask_volume_fraction],["Source boundary contact",n.source_boundary_contact],["STL candidate",n.stl]]);
  host.append(el("p","No mesh repair, self-intersection assessment or print certification. Scan-edge closure may be artificial."));return;
 }
 if(data.schema==="pulmo.lung-model-evidence/1"){
  const sides=data.sides??{},comparison=data.comparison??{};
  scientificSummary(host,"Model-based bilateral lung evidence",[["State",data.state],["Limitation",data.reason],["Provider",data.model?.provider],["Dataset",data.model?.dataset_id],["Inference resolution",data.model?.inference_resolution_mm,"mm"],["Left lung",sides.left?.volume_ml,"mL"],["Right lung",sides.right?.volume_ml,"mL"],["Whole lung",sides.whole?.volume_ml,"mL"],["Deterministic agreement",comparison.dice_agreement],["Model-only voxels",comparison.model_only_voxels],["Candidate-only voxels",comparison.candidate_only_voxels],["Review",data.review]]);
  if(data.lobes)scientificSummary(host,"Provider label inventory",Object.entries(data.lobes).map(([k,v])=>[k,v.volume_ml,"mL"]));
  const profile=data.native_profile;
  if(profile?.schema==="pulmo.native-lobar-profile/1"){
   const names=["LUL","LLL","RUL","RML","RLL"], rows=profile.slice_voxels, area=profile.voxel_face_area_mm2;
   if(!Array.isArray(rows)||rows.length<1||rows.length>4096||!Number.isFinite(area)||area<=0||
      !Number.isInteger(profile.axis)||profile.axis<0||profile.axis>2||
      rows.some(r=>!Array.isArray(r)||r.length!==5||r.some(v=>!Number.isSafeInteger(v)||v<0))||
      names.some((name,i)=>!Number.isSafeInteger(data.lobes?.[name]?.voxels)||rows.reduce((a,r)=>a+r[i],0)!==data.lobes[name].voxels))
      throw Error("Inconsistent native lobar profile");
   const table=el("table"),head=el("tr");
   for(const h of ["Lobe","Mean HU","< -950","-950 to < -700","-700 to < -400","≥ -400"])head.append(el("th",h));
   table.append(head);
   for(const name of names){
    const d=profile.lobes?.[name], count=data.lobes[name].voxels;
    if(!Array.isArray(d?.hu_bin_voxels)||d.hu_bin_voxels.length!==4||d.hu_bin_voxels.some(v=>!Number.isSafeInteger(v)||v<0)||d.hu_bin_voxels.reduce((a,b)=>a+b,0)!==count||
       (count>0?!Number.isFinite(d.mean_hu):d.mean_hu!==null))throw Error("Inconsistent lobar HU inventory");
    const tr=el("tr");for(const v of [name,d.mean_hu==null?"—":d.mean_hu.toFixed(1),...d.hu_bin_voxels.map(n=>count?(100*n/count).toFixed(1)+"%":"—")])tr.append(el("td",v));table.append(tr);
   }
   const cv=el("canvas"),selector=el("select"),detail=el("p");
   cv.width=640;cv.height=220;cv.className="field-chart";cv.setAttribute("aria-label","Native slice segmentation area profile");
   selector.setAttribute("aria-label","Native slice for exact area measurement");
   rows.forEach((_,i)=>{const o=el("option","Slice "+i);o.value=String(i);selector.append(o);});
   const ctx=cv.getContext("2d"), colors=["#4ba1ea","#3ccacc","#f5b54e","#e77d5b","#b18be5"];
   const peak=Math.max(1,...rows.map(r=>r.reduce((a,b)=>a+b,0)*area));
   function drawProfile(){
    const index=Number(selector.value),x=i=>36+i*594/Math.max(1,rows.length-1),y=v=>190-160*v/peak;
    ctx.fillStyle="#111619";ctx.fillRect(0,0,640,220);ctx.strokeStyle="#727d86";ctx.beginPath();ctx.moveTo(36,30);ctx.lineTo(36,190);ctx.lineTo(630,190);ctx.stroke();
    ctx.fillStyle="#c1cbd0";ctx.font="12px sans-serif";ctx.fillText(peak.toFixed(0)+" mm²",38,19);ctx.fillText("Native axis "+"IJK"[profile.axis]+" · slice index",38,211);
    names.forEach((_,j)=>{ctx.strokeStyle=colors[j];ctx.beginPath();rows.forEach((r,i)=>i?ctx.lineTo(x(i),y(r[j]*area)):ctx.moveTo(x(i),y(r[j]*area)));ctx.stroke();});
    ctx.strokeStyle="#fff";ctx.beginPath();ctx.moveTo(x(index),30);ctx.lineTo(x(index),190);ctx.stroke();
    detail.textContent=names.map((n,j)=>n+" "+(rows[index][j]*area).toFixed(1)+" mm²").join(" · ");
   }
   selector.onchange=drawProfile;
   host.append(el("h3","Native lobar attenuation inventory"),el("p","Percentages of model-labelled voxels, not diagnostic classifications."),table,el("h3","Native-plane occupancy profile"),el("p","Exact voxel-face area; no interpolation. Each trace is a lobe (LUL blue · LLL cyan · RUL amber · RML coral · RLL violet)."),cv,selector,detail);drawProfile();
  }else if(data.lobes)host.append(el("p","Native profile unavailable for this earlier package; no measurements inferred."));

  host.append(el("p","3 mm model predictions restored to the CT grid by the provider. Agreement is not accuracy; dense disease preservation and anatomy require independent review."));
  for(const flag of data.review_flags||[])host.append(el("p",flag.replaceAll("_"," ")));return;
 }
 if(data.schema==="pulmo.lung-model-overlay/1"){
  const source=assets.find(a=>a.group==="anatomy"&&a.name==="lung-model/lobes.nii.gz");
  if(asset.group!=="anatomy"||!source||source.sha256!==data.label_sha256||data.ct_sha256!==record?.workflow?.normalized?.sha256||data.display_only!==true||!Array.isArray(data.shape)||data.shape.length!==2||!data.shape.every(n=>Number.isInteger(n)&&n>=1&&n<=256)||!Number.isInteger(data.axis)||data.axis<0||data.axis>2||!Array.isArray(data.frames)||data.frames.length<1||data.frames.length>5)throw Error("Invalid lung overlay evidence");
  const [rows,cols]=data.shape,n=rows*cols;
  function decode(s){if(typeof s!=="string"||s.length>4*Math.ceil(n/3))throw Error("Invalid preview payload");const a=Uint8Array.from(atob(s),c=>c.charCodeAt(0));if(a.length!==n)throw Error("Preview size mismatch");return a;}
  const frames=data.frames.map(frame=>{if(!Number.isInteger(frame.index)||frame.index<0)throw Error("Invalid slice");const gray=decode(frame.gray),labels=decode(frame.labels);if(labels.some(v=>v>5))throw Error("Invalid lobe index");return {index:frame.index,gray,labels};});
  const cv=el("canvas"),sel=el("select"),opacity=el("input"),caption=el("p"),mode=el("select"),lobe=el("select");cv.width=cols;cv.height=rows;cv.className="field-chart";cv.setAttribute("aria-label","Lung model mask over the CT native-plane preview");
  sel.setAttribute("aria-label","Representative CT slice");
  frames.forEach((f,i)=>{const o=el("option","Native slice "+f.index);o.value=String(i);sel.append(o);});
  opacity.type="range";opacity.min="0";opacity.max="100";opacity.value="45";opacity.setAttribute("aria-label","Lung overlay opacity");
  for(const [value,title] of [["fill","Filled labels"],["edge","Boundary only"],["ct","CT only"],["mask","Labels only"]]){const o=el("option",title);o.value=value;mode.append(o);}mode.setAttribute("aria-label","Overlay mode");
  ["All lobes","LUL","LLL","RUL","RML","RLL"].forEach((title,i)=>{const o=el("option",title);o.value=String(i);lobe.append(o);});lobe.setAttribute("aria-label","Visible lobe");
  const palette=[[0,0,0],[75,161,234],[60,202,204],[245,181,78],[231,125,91],[177,139,229]];
  const ctx=cv.getContext("2d");function render(){const f=frames[Number(sel.value)],alpha=Number(opacity.value)/100,im=ctx.createImageData(cols,rows);
    for(let i=0;i<n;i++){const l=f.labels[i],visible=l&&(Number(lobe.value)===0||Number(lobe.value)===l),edge=i%cols===0||i%cols===cols-1||i<cols||i>=n-cols||f.labels[i-1]!==l||f.labels[i+1]!==l||f.labels[i-cols]!==l||f.labels[i+cols]!==l,g=mode.value==="mask"?0:f.gray[i],w=visible&&mode.value!=="ct"&&(mode.value!=="edge"||edge)?(mode.value==="mask"?1:alpha):0;for(let c=0;c<3;c++)im.data[4*i+c]=Math.round(g*(1-w)+palette[l][c]*w);im.data[4*i+3]=255;}ctx.putImageData(im,0,0);caption.textContent="Native axis "+["I","J","K"][data.axis]+" · index "+f.index+" · opacity "+opacity.value+"%";}
  sel.onchange=render;opacity.oninput=render;mode.onchange=render;lobe.onchange=render;
  host.append(el("h3","CT + model label overlay"),el("p","Five representative native-plane previews. Display sampling only; no diagnostic orientation or measurement."),sel,mode,lobe,el("label","Overlay opacity"),opacity,cv,caption,el("p","LUL blue · LLL cyan · RUL amber · RML coral · RLL violet"));render();return;
 }
 if(data.schema==="pulmo.pulmonary-mask-evidence/1"){
  const lung=data.lung_field_candidate,air=data.airway;
  scientificSummary(host,"Native-grid pulmonary mask evidence",[["Lung candidate",lung?.state],["Candidate voxels",lung?.foreground_voxels],["Candidate volume",lung?.volume_ml?.toFixed(2),"mL"],["Connected components",lung?.components_6_connected],["Discarded low-attenuation voxels",lung?.discarded_low_attenuation_voxels],["Provider airway",air?.state],["Airway voxels",air?.foreground_voxels],["Airway components",air?.components_6_connected],["Airway volume",air?.volume_ml?.toFixed(2),"mL"],["Airway overlap with candidate",air?.fraction_inside_lung_candidate==null?null:(100*air.fraction_inside_lung_candidate).toFixed(1),"%"],["Resampling",data.resampling],["Review",data.review]]);
  host.append(el("p","Low-attenuation candidate only. Dense disease may be excluded and other gas included. Overlap is descriptive, not a segmentation accuracy score; airway output is not altered."));
  for(const flag of data.review_flags||[])host.append(el("p",flag.replaceAll("_"," ")));return;
 }
 if(data.schema==="pulmo.hosted-geometry/1"){
  scientificSummary(host,"Source-derived geometry",[["Structure",data.structure],["Foreground voxels",data.foreground_voxels],["Source grid",data.source_shape?.join(" × ")],["Geometry crop",data.crop_shape?.join(" × ")],["Morphometry crop",data.branch_crop_shape?.join(" × ")],["Resampling",data.resampling],["Pulmonary mask evidence",data.pulmonary_evidence?.state??"Legacy case"],["Branch analysis",data.branches?.state],["Branch count",data.branches?.branch_count],["Estimated sections",data.branches?.estimated_section_count],["Numerical domain",data.domain?.state],["Domain limitation",data.domain?.reason],["Volume mesh",data.domain?.volume_mesh],["FEM budget exceeded",data.domain?.solver_budget_exceeded],["Review",data.review]]);
  return;
 }
 if(data.schema==="pulmo.branch-analysis/1"){
  scientificSummary(host,"Branch topology and morphometry",[["Branches",data.branch_count],["Connected graph components",data.graph_component_count],["Cycle rank",data.cycle_rank],["Sampled sections",data.section_count],["Estimated sections",data.estimated_section_count],["Structure",data.structure],["Review",data.review]]);return;
 }
 if(data.schema==="pulmo.branch-morphometry/1"){
  const sections=data.sections;if(!Array.isArray(sections)||sections.length>1024)throw Error("Invalid morphometry package");
  scientificSummary(host,"Cross-sectional measurements",[["Sampled sections",sections.length],["Estimated sections",data.estimated_sections],["Review",data.review]]);
  const table=el("table"),head=el("tr");for(const v of ["Branch","Arc (mm)","Area (mm²)","Diameter (mm)","Status"])head.append(el("th",v));table.append(head);
  for(const s of sections){const tr=el("tr");for(const v of [s.branch_id,s.arc_mm,s.area_mm2,s.hydraulic_diameter_mm,s.status])tr.append(el("td",v==null?"—":typeof v==="number"?Number(v.toPrecision(5)):v));table.append(tr);}host.append(table);return;
 }
 if(data.schema==="pulmo.numerical-domain/1"){
  scientificSummary(host,"Numerical domain",[["Structure",data.structure],["Grid",data.shape?.join(" × ")],["Nodes",data.volume_quality?.nodes],["Tetrahedra",data.volume_quality?.tetrahedra],["Boundary faces",data.volume_quality?.boundary_faces],["Manifold candidate",data.volume_quality?.candidate_domain_topology_ok],["Connected components",data.volume_quality?.face_connected_components],["Boundary conditions assigned",data.boundary_conditions_assigned],["Review",data.review]]);
  host.append(el("p",data.domain_difference||""));return;
 }
 if(["pulmo.anatomical-flow-experiment/1","pulmo.transient-flow-experiment/1","pulmo.stokes-experiment/1","pulmo.transient-fem-experiment/1","pulmo.haemodynamic-experiment/1","pulmo.linear-solid-experiment/1","pulmo.hyperelastic-solid-experiment/1","pulmo.quasistatic-fsi/1"].includes(data.schema)){
  scientificSummary(host,"Experiment evidence",[["Model",data.model],["Review",data.review],["Selected branches",data.selected_branch_count],["Time samples",data.time_samples],["Node count",data.node_count],["Mesh identity",data.mesh_sha256]]);
  if(data.quality&&typeof data.quality==="object")scientificSummary(host,"Numerical diagnostics",Object.entries(data.quality).filter(([k,v])=>typeof v==="number"||typeof v==="boolean"||typeof v==="string").map(([k,v])=>[k.replaceAll("_"," "),v]));
  const pre=el("pre",JSON.stringify(data,null,2).slice(0,25000));host.append(pre);return;
 }
 if(asset.group==="anatomy"&&asset.name==="branches/branch-graph.json"){
  const id=selected,q=campusAccess.snapshot();if(q?.caseId!==id)throw Error("Authorized anatomy case required");
  const unique=name=>{const a=q.assets.filter(x=>x.group==="anatomy"&&x.name===name);if(a.length!==1)throw Error("Unique anatomy artifact required: "+name);return a[0];};
  const graphAsset=unique("branches/branch-graph.json"),analysisAsset=unique("branches/branch-analysis.json"),geometryAsset=unique("geometry.json"),receiptAsset=unique("anatomy-receipt.json");
  if(graphAsset.sha256!==asset.sha256||graphAsset.bytes!==asset.bytes||[analysisAsset,geometryAsset,receiptAsset].some(a=>a.bytes>2*1024*1024))throw Error("Graph evidence changed or exceeds budget");
  const [analysis,geometry,receipt]=await Promise.all([analysisAsset,geometryAsset,receiptAsset].map(async a=>JSON.parse(new TextDecoder("utf-8",{fatal:true}).decode(await client.asset(id,a)))));
  if(run!==epoch||selected!==id||!client.valid())return;
  const audit=PulmoHostedAirway.lineage(data,analysis,geometry,receipt,q.assets,q.sourceSha256);
  if(!await campusAccess.revalidate(id,[graphAsset,analysisAsset,geometryAsset,receiptAsset,unique("airway.nii.gz")]))throw Error("Graph authorization changed");if(run!==epoch||selected!==id)return;
  graph=data;branchHighlight=null;unsupportedEdges=null;rodPreview=null;$("surface-pane").hidden=true;$("graph-pane").hidden=false;draw();
  scientificSummary(host,"Source-linked airway topology",[["Nodes",audit.nodes],["Edges",audit.edges],["Components",audit.components],["Cycle rank",audit.cycles],["Isolated nodes",audit.isolated],["Branch chains",audit.branches.length],["Total skeleton length",audit.totalLengthMM,"mm"]]);
  host.append(el("p","Producer lineage and graph arithmetic checked. Cycles and fragments retained. EDT radii are voxel-based proxies; lumen occupancy and clinical navigation are not validated."));
  const spatialAsset=q.assets.filter(a=>a.group==="anatomy"&&a.name==="branches/spatial-evidence.json");
  if(spatialAsset.length===1){try{
    if(spatialAsset[0].bytes>4*1024*1024)throw Error("Spatial evidence exceeds budget");
    const e=JSON.parse(new TextDecoder("utf-8",{fatal:true}).decode(await client.asset(id,spatialAsset[0])));
    if(run!==epoch||selected!==id||!client.valid())return;
    const spatial=PulmoHostedAirway.spatial(audit,e,receipt,q.assets);
    if(!await campusAccess.revalidate(id,[graphAsset,analysisAsset,geometryAsset,receiptAsset,spatialAsset[0],unique("airway.nii.gz"),unique("airway-surface/airway.glb"),unique("airway-surface/reconstruction.json")]))throw Error("Spatial authorization changed");
    if(run!==epoch||selected!==id||!client.valid())return;
    unsupportedEdges=spatial.unsupportedEdges;draw();
    scientificSummary(host,"Mask–skeleton–surface correspondence",[["Sampled status",spatial.allSampledChecksPass?"All sampled checks passed":"Discrepancies detected"],["Skeleton nodes inside original mask",spatial.nodesInside+" / "+spatial.nodeCount],["Edges below sampled 0.5 isovalue",spatial.unsupportedEdges.length+" / "+spatial.edgeCount],["Junction voxel candidates",spatial.junctionCandidates],["GLB vertices outside tolerance",spatial.surfaceFailures+" / "+spatial.surfaceVertices],["Maximum surface isovalue error",spatial.surfaceMaxError],["Minimum sampled edge occupancy",spatial.edgeMinimum]]);
    host.append(el("p","Unsupported sampled edges are marked red. Nine occupancy probes per edge and per-vertex surface checks are not a continuous lumen or instrument-clearance certificate."));
    const passageAsset=q.assets.filter(a=>a.group==="anatomy"&&a.name==="branches/passage-bounds.json");
    if(passageAsset.length===1){try{
      if(passageAsset[0].bytes>16*1024*1024)throw Error("Passage evidence exceeds budget");
      const bounds=JSON.parse(new TextDecoder("utf-8",{fatal:true}).decode(await client.asset(id,passageAsset[0])));
      if(run!==epoch||selected!==id||!client.valid())return;
      const model=PulmoHostedPassage.validate(data,audit,spatial,bounds,receipt,q.assets);
      const required=[graphAsset,analysisAsset,geometryAsset,receiptAsset,spatialAsset[0],passageAsset[0],unique("airway.nii.gz"),unique("airway-surface/airway.glb"),unique("airway-surface/reconstruction.json")];
      if(!await campusAccess.revalidate(id,required))throw Error("Passage authorization changed");
      if(run!==epoch||selected!==id||!client.valid())return;
      const E=PulmoHostedEvidence;
      const live=()=>run===epoch&&selected===id&&graph===data&&client.valid()&&!refreshing;
      async function evidenceAuthorized(){if(!live()||!await campusAccess.revalidate(id,required)||!live())throw Error("Scientific evidence authorization changed");}
      function addEvidenceExport(target,kind,settings,output){
        const captured=JSON.parse(E.canonical(settings)),saved=JSON.parse(E.canonical(output)),button=el("button","Export "+kind+" reproducibility record");button.type="button";
        button.onclick=()=>action(async token=>{
          if(token!==run||!button.isConnected)throw Error("Recompute the current experiment");
          await evidenceAuthorized();if(!button.isConnected)throw Error("Experiment changed");
          const replay=E.execute(model,kind,captured);if(E.canonical(replay)!==E.canonical(saved))throw Error("Experiment replay differs; export rejected");
          const record=await E.create({caseId:id,sourceSha:q.sourceSha256,artifacts:required,kind,settings:captured,result:saved,createdAt:new Date().toISOString()});
          if(!live()||!button.isConnected)throw Error("Experiment changed");
          const checked=await registry.register(record,model,required);if(!checked.exact)throw Error("Local numerical replay differs");if(!live()||!button.isConnected)throw Error("Experiment changed");
          const url=URL.createObjectURL(new Blob([E.canonical(record)],{type:"application/json"})),link=el("a");link.href=url;link.download="PulmoSIMU-"+id.slice(0,8)+"-"+kind+"-"+record.sha256.slice(0,12)+".json";link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
          status("Local unpublished "+kind+" record exported and catalogued after exact replay; not a signed server publication.");
        });target.append(button);
      }
      const evidencePanel=el("section"),file=el("input"),checkButton=el("button","Verify and replay local evidence"),replayOutput=el("div");
      evidencePanel.append(el("h3","Scientific reproducibility records"),el("p","Export local research results with exact source identities and parameters. Records include an opaque case ID and operator-entered notes; do not include identifying information. Files do not contain the source volume or credentials. A digest detects record changes, not authorship."));
      file.type="file";file.accept=".json,application/json";file.setAttribute("aria-label","Import local scientific evidence record");checkButton.type="button";
      file.addEventListener("change",()=>replayOutput.replaceChildren());
      checkButton.onclick=()=>action(async token=>{
        const chosen=file.files?.[0];if(token!==run||!checkButton.isConnected||!chosen||chosen.size>8*1024*1024)throw Error("Select a local evidence JSON within the 8 MiB budget");
        await evidenceAuthorized();const record=JSON.parse(await chosen.text());if(!live()||file.files?.[0]!==chosen||!checkButton.isConnected)throw Error("Evidence selection changed");
        const result=await registry.register(record,model,required);
        if(!live()||file.files?.[0]!==chosen||!checkButton.isConnected)throw Error("Evidence selection changed");
        replayOutput.replaceChildren();scientificSummary(replayOutput,"Local evidence replay",[["Result",result.status],["Experiment",result.kind],["Record SHA-256",result.sha256],["Exact result equality",result.exact?"Yes":"No"],["Session catalogue",result.exact?"Registered":"Not registered"]]);replayOutput.append(el("p","Unpublished local research record. Exact replay is not clinical validation or proof of the executable runtime's identity."));
      });evidencePanel.append(file,checkButton,replayOutput);host.append(evidencePanel);
      const panel=el("section");panel.append(el("h3","Research passage candidate"),el("p","Explicit graph endpoints and spherical instrument-envelope parameters. This model cannot establish actual lumen or flexible shaft clearance. A discrete turn limit is not a measured bend radius."));
      const form=el("div",undefined,"metric-grid"),inputs={};
      for(const [key,label,min,max,step] of [["start","Start node ID",0,audit.nodes-1,1],["end","End node ID",0,audit.nodes-1,1],["diameterMM","Envelope diameter (mm)",.01,30,.01],["marginMM","Additional radial margin (mm)",0,10,.01],["maxTurnDeg","Maximum discrete turn (degrees)",.1,180,.1]]){const l=el("label",label),input=el("input");input.type="number";input.min=String(min);input.max=String(max);input.step=String(step);input.required=true;l.append(input);inputs[key]=input;form.append(l);}
      const mech=el("section"),mechanicsResult=el("div"),mechanicsForm=el("div",undefined,"metric-grid");mech.hidden=true;mech.append(el("h3","Prescribed-path bending demand"),el("p","Discrete centreline curvature, not a flexible shaft equilibrium. Provide explicit rigidity and a comparison curvature limit; no tissue loads are inferred."));
      const mechInputs={};for(const [k,label,min,max] of [["bendingRigidityNm2","Effective bending rigidity EI (N·m²)",1e-10,100],["maximumCurvaturePerM","Comparison curvature limit (1/m)",.000001,100000]]){const l=el("label",label),i=el("input");i.type="number";i.min=String(min);i.max=String(max);i.step="any";i.required=true;l.append(i);mechanicsForm.append(l);mechInputs[k]=i;}
      const provenance=el("select");for(const [v,t] of [["","Select parameter provenance"],["ASSUMED","Assumed research parameter"],["OPERATOR_REPORTED_MEASUREMENT","Operator-reported measurement"]]){const o=el("option",t);o.value=v;provenance.append(o);}const provLabel=el("label","Parameter provenance");provLabel.append(provenance);mechanicsForm.append(provLabel);const note=el("textarea");note.maxLength=300;note.placeholder="Source, measurement method or assumption";const noteLabel=el("label","Parameter source note");noteLabel.append(note);mechanicsForm.append(noteLabel);
      let currentCandidate=null,passageInputs=null;
      const mechButton=el("button","Evaluate bending demand");mechButton.type="button";mechButton.onclick=()=>action(async token=>{
        if(token!==run||selected!==id||graph!==data||!client.valid()||!currentCandidate||Object.entries(inputs).some(([k,i])=>!i.value.trim()||Number(i.value)!==passageInputs[k]))throw Error("Re-evaluate the current authorized passage first");
        const candidate=currentCandidate,values={parameterSource:provenance.value,sourceNote:note.value.trim()};for(const [k,i] of Object.entries(mechInputs)){if(!i.value.trim()||!i.checkValidity())throw Error("Enter explicit "+k);values[k]=Number(i.value);}
        if(!await campusAccess.revalidate(id,required)||token!==epoch||selected!==id||graph!==data||candidate!==currentCandidate||Object.entries(mechInputs).some(([k,i])=>!i.value.trim()||Number(i.value)!==values[k])||provenance.value!==values.parameterSource||note.value.trim()!==values.sourceNote)throw Error("Mechanical inputs or authorization changed");
        const m=PulmoHostedBiomechanics.analyze(model,candidate,values);rodPreview=null;draw();mechanicsResult.replaceChildren();scientificSummary(mechanicsResult,"Prescribed bending demand",[["Peak discrete curvature",m.peakCurvaturePerM,"1/m"],["Peak equivalent bending moment",m.peakMomentNm,"N·m"],["Discrete bending energy",m.energyJ,"J"],["Nodes above comparison limit",m.exceedCount],["Peak-demand node",m.peakNodeId]]);
        try{const b=PulmoHostedBiomechanics.benchmark(m);scientificSummary(mechanicsResult,"Independent planar pure-moment benchmark",[["Status",b.status],["Solved curvature",b.solvedCurvaturePerM,"1/m"],["Solved angle",b.solvedAngleRad,"rad"],["Stationarity residual",b.residual]]);}catch(e){mechanicsResult.append(el("p","Independent benchmark unavailable: "+e.message));}
        addEvidenceExport(mechanicsResult,"bending",{passage:{...passageInputs},bending:values},m);
        mechanicsResult.append(el("p","No anatomical equilibrium, shaft clearance, wall contact, torsion or device calibration established."));
        const local=el("section"),fields=el("div",undefined,"metric-grid"),output=el("div"),ci={};
        local.append(el("h3","Local channel contact and friction"),el("p","Equivalent planar circular channel derived from one discrete bend and adjacent conservative voxel bounds. Explicit assumed or reported loads and stiffness; not an actual reconstructed wall."));
        function numberField(target,store,key,label,min,max,step="any"){const l=el("label",label),i=el("input");i.type="number";i.min=String(min);i.max=String(max);i.step=step;i.required=true;l.append(i);target.append(l);store[key]=i;return i;}
        const rod=el("section"),rf=el("div",undefined,"metric-grid"),ro=el("div"),ri={};
        rod.append(el("h3","Three-dimensional bounded centreline equilibrium"),el("p","Fixed endpoint research window, discrete elastic energy and conservative graph-centred displacement balls. This is not a geometrically exact rod, wall-contact simulation or insertion model."));
        numberField(rf,ri,"startIndex","First path index",0,candidate.path.length-3,"1");
        numberField(rf,ri,"endIndex","Last path index (maximum 96 edges from first)",2,candidate.path.length-1,"1");
        numberField(rf,ri,"axialRigidityN","Axial rigidity EA (N)",.001,1e8);
        const rp=el("select");for(const [v,t] of [["","Select axial property provenance"],["ASSUMED","Assumed research property"],["OPERATOR_REPORTED_MEASUREMENT","Operator-reported measurement"]]){const o=el("option",t);o.value=v;rp.append(o);}const rl=el("label","Axial property provenance");rl.append(rp);rf.append(rl);const rn=el("textarea"),rnl=el("label","Axial property source note");rn.maxLength=300;rnl.append(rn);rf.append(rnl);
        const rb=el("button","Solve bounded 3D equilibrium");rb.type="button";rb.disabled=candidate.path.length<3;rb.onclick=()=>action(async token=>{
          if(token!==run||!rod.isConnected||candidate!==currentCandidate||selected!==id||graph!==data||!client.valid())throw Error("Re-evaluate authorized bending demand");
          const p={...readInputs(ri),parameterSource:rp.value,sourceNote:rn.value.trim()};
          if(!await campusAccess.revalidate(id,required)||token!==epoch||!rod.isConnected||candidate!==currentCandidate||selected!==id||graph!==data||Object.entries(ri).some(([k,i])=>!i.value.trim()||Number(i.value)!==p[k])||rp.value!==p.parameterSource||rn.value.trim()!==p.sourceNote)throw Error("Rod inputs or authorization changed");
          rodPreview=null;ro.replaceChildren();draw();const r=PulmoHostedRod.solve(model,candidate,m,p);
          scientificSummary(ro,"Bounded 3D model",[["Status",r.status],["Projected residual",r.projectedResidual],["Residual tolerance",r.residualTolerance],["Iterations",r.iterations],["Initial energy",r.initialEnergyJ,"J"],["Final total energy",r.totalEnergyJ,"J"],["Bending energy",r.bendingEnergyJ,"J"],["Axial energy",r.axialEnergyJ,"J"],["Maximum displacement",r.maximumDisplacementMM,"mm"],["Maximum axial strain",r.maxAbsAxialStrain],["Minimum remaining bound",r.minimumRemainingBoundMM,"mm"],["Active interior constraints",r.activeInteriorConstraints]]);
          addEvidenceExport(ro,"rod",{passage:{...passageInputs},bending:values,rod:p},r);
          if(r.equilibriumSolved){rodPreview=r.rows;branchHighlight=candidate.path.slice(p.startIndex,p.endIndex+1);draw();const launch=el("button","Inspect stationary centreline in XR");launch.type="button";const settings=Object.freeze({passage:Object.freeze({...passageInputs}),bending:Object.freeze({...values}),rod:Object.freeze({...p})});launch.onclick=()=>action(async token=>{
            if(token!==run||!launch.isConnected||candidate!==currentCandidate||selected!==id||graph!==data||!client.valid()||rodPreview!==r.rows)throw Error("Recompute the current authorized rod result");
            closeImmersive();$("immersive-pane").hidden=false;let viewer=null;
            const guard=()=>token===epoch&&selected===id&&client.valid()&&(!viewer||immersiveViewer===viewer)&&launch.isConnected&&candidate===currentCandidate&&graph===data&&rodPreview===r.rows;
            viewer=PulmoHostedAnatomyViewer.open({container:$("immersive-frame-host"),rodOnly:true,active:e=>guard()&&(!e||immersiveValid(e)),status:t=>{$("immersive-status").textContent=t;},load:async()=>{
              await Promise.resolve();if(!guard())throw Error("Case changed");
              const names=PulmoHostedRodView.names,docs=names.map(n=>unique(n));if(docs.some(a=>a.bytes>16*1024*1024)||docs.reduce((sum,a)=>sum+a.bytes,0)>24*1024*1024)throw Error("Rod replay exceeds evidence budget");
              const [bytes,verified]=await Promise.all([Promise.all(docs.map(a=>client.asset(id,a))),campusAccess.revalidate(id,required)]);if(!verified||!guard())throw Error("Rod case authorization changed");
              const documents=Object.fromEntries(names.map((n,i)=>[n,bytes[i]]));const evidence=Object.freeze({kind:"rod",caseId:id,required:Object.freeze(required.slice())});immersiveEvidence=evidence;
              return {documents,inventory:required,sourceSha:q.sourceSha256,settings,evidence};
            }});immersiveViewer=viewer;try{await viewer.promise;}catch(e){if(immersiveViewer===viewer)closeImmersive();throw e;}
          });ro.append(launch);ro.append(el("p","Amber: original graph window. Cyan: computed stationary centreline in the same RAS frame. Active constraints are mathematical displacement limits, not anatomical contact forces."));}
          else ro.append(el("p","No converged geometry published."));ro.append(el("p","Stationarity does not prove a global or local minimum, actual lumen clearance, torsion, self-contact or clinical suitability."));
        });for(const x of [...Object.values(ri),rp,rn])x.addEventListener("input",()=>{ro.replaceChildren();rodPreview=null;draw();});rod.append(rf,rb,ro);mechanicsResult.append(rod);
        numberField(fields,ci,"nodeIndex","Interior path index (1 to "+(candidate.path.length-2)+")",1,candidate.path.length-2,"1");
        numberField(fields,ci,"wallStiffnessNPerM2","Surrogate normal foundation stiffness (N/m²)",0,1e8);
        numberField(fields,ci,"tipMomentNm","Applied tip moment (N·m)",-10,10);
        numberField(fields,ci,"transverseTipForceN","Applied transverse tip force (N)",-100,100);
        numberField(fields,ci,"frictionCoefficient","Assumed/reported friction coefficient",0,2);
        const cp=el("select");for(const [v,t] of [["","Select contact parameter provenance"],["ASSUMED","Assumed research parameters"],["OPERATOR_REPORTED_MEASUREMENT","Operator-reported measurements"]]){const o=el("option",t);o.value=v;cp.append(o);}const cn=el("textarea");cn.maxLength=300;cn.placeholder="Contact and friction parameter source";const cpl=el("label","Contact parameter provenance"),cnl=el("label","Source note");cpl.append(cp);cnl.append(cn);fields.append(cpl,cnl);
        function readInputs(map){const v={};for(const [k,i] of Object.entries(map)){if(!i.value.trim()||!i.checkValidity())throw Error("Enter explicit "+k);v[k]=Number(i.value);}return v;}
        const cb=el("button","Solve local contact surrogate");cb.type="button";cb.disabled=candidate.path.length<3;cb.onclick=()=>action(async token=>{
          if(token!==run||!local.isConnected||candidate!==currentCandidate||graph!==data||selected!==id||!client.valid())throw Error("Re-evaluate authorized bending demand");
          const p={...readInputs(ci),diameterMM:passageInputs.diameterMM,parameterSource:cp.value,sourceNote:cn.value.trim()};
          if(!await campusAccess.revalidate(id,required)||token!==epoch||!local.isConnected||candidate!==currentCandidate||graph!==data||selected!==id||Object.entries(ci).some(([k,i])=>!i.value.trim()||Number(i.value)!==p[k])||cp.value!==p.parameterSource||cn.value.trim()!==p.sourceNote)throw Error("Contact parameters or authorization changed");
          const c=PulmoHostedContact.solve(model,candidate,m,p);output.replaceChildren();
          scientificSummary(output,"Solved local circular-channel surrogate",[["Graph node",c.nodeId],["Local support",c.localSupportMM,"mm"],["Equivalent channel radius",c.channelRadiusMM,"mm"],["Conservative channel half-width",c.channelHalfWidthMM,"mm"],["Active contact nodes",c.activeNodes],["Sum of normal reaction magnitudes",c.normalReactionSumN,"N"],["Minimum sampled gap",c.minimumSampledGapMM,"mm"],["Maximum model compression",c.maximumCompressionMM,"mm"],["Sum of Coulomb capacities",c.coulombCapacitySumN,"N"],["Scaled stationarity residual",c.residual],["Residual tolerance",c.residualTolerance]]);
          addEvidenceExport(output,"contact",{passage:{...passageInputs},bending:values,contact:p},c);
          const fp=el("section"),ff=el("div",undefined,"metric-grid"),fo=el("div"),fi={};
          fp.append(el("h3","One-way axial friction"),el("p","Fixed normal reactions from this solved surrogate. Enter explicit axial properties and a displacement history starting at zero, within 5% of the local support length."));
          numberField(ff,fi,"axialRigidityN","Axial rigidity EA (N)",.001,1e8);numberField(ff,fi,"tangentialStiffnessNPerM2","Tangential foundation stiffness (N/m²)",.000001,1e9);
          const history=el("textarea"),hl=el("label","Displacement history (JSON array, mm)");history.maxLength=4096;hl.append(history);ff.append(hl);
          const fn=el("textarea"),fl=el("label","Axial parameter source note");fn.maxLength=300;fl.append(fn);ff.append(fl);
          const fb=el("button","Solve fixed-normal friction history");fb.type="button";fb.onclick=()=>action(async t=>{
            if(t!==run||!fp.isConnected||candidate!==currentCandidate||selected!==id||graph!==data||!client.valid())throw Error("Reopen current contact result");
            const raw=history.value,source=fn.value.trim(),v={...readInputs(fi),historyMM:JSON.parse(raw),parameterSource:cp.value,sourceNote:source};
            if(!await campusAccess.revalidate(id,required)||t!==epoch||!fp.isConnected||candidate!==currentCandidate||selected!==id||graph!==data||history.value!==raw||fn.value.trim()!==source||Object.entries(fi).some(([k,i])=>!i.value.trim()||Number(i.value)!==v[k]))throw Error("Friction inputs or authorization changed");
            const f=PulmoHostedContact.friction(c,v);fo.replaceChildren();scientificSummary(fo,"Fixed-normal friction equilibrium",[["History steps",f.steps.length],["Peak absolute axial drive force",f.peakAbsoluteDriveForceN,"N"],["Total friction dissipation",f.totalDissipationJ,"J"],["Peak residual",f.peakResidualN,"N"]]);
            addEvidenceExport(fo,"friction",{passage:{...passageInputs},bending:values,contact:p,friction:v},f);
            const table=el("table"),head=el("tr");for(const label of ["Step","Base (mm)","Tip (mm)","Drive (N)","Sliding nodes","Dissipation (J)"])head.append(el("th",label));table.append(head);
            for(const row of f.steps){const tr=el("tr");for(const x of [row.index,row.baseDisplacementM*1000,row.tipDisplacementM*1000,row.driveForceN,row.slidingNodes,row.cumulativeDissipationJ])tr.append(el("td",Number(x).toPrecision(5)));table.append(tr);}fo.append(table,el("p","One-way fixed normal model; no two-way anatomical contact or physical device actuation."));
          });for(const i of [...Object.values(fi),history,fn])i.addEventListener("input",()=>fo.replaceChildren());fp.append(ff,fb,fo);output.append(fp);
        });for(const i of [...Object.values(ci),cp,cn])i.addEventListener("input",()=>output.replaceChildren());local.append(fields,cb,output);mechanicsResult.append(local);

      });mech.append(mechanicsForm,mechButton,mechanicsResult);for(const i of [...Object.values(mechInputs),provenance,note])i.addEventListener("input",()=>{mechanicsResult.replaceChildren();rodPreview=null;draw();});
      for(const i of Object.values(inputs))i.addEventListener("input",()=>{currentCandidate=null;passageInputs=null;mech.hidden=true;mechanicsResult.replaceChildren();result.replaceChildren();branchHighlight=null;rodPreview=null;draw();});
      const result=el("div"),button=el("button","Evaluate candidate passage");button.type="button";button.onclick=()=>action(async token=>{
        if(token!==run||selected!==id||graph!==data||!client.valid())throw Error("Reopen the authorized airway graph");
        const values={};for(const [k,input] of Object.entries(inputs)){if(!input.value.trim()||!input.checkValidity())throw Error("Enter valid explicit "+k);values[k]=Number(input.value);}
        if(!await campusAccess.revalidate(id,required)||token!==epoch||selected!==id||graph!==data)throw Error("Passage evidence authorization changed");
        if(Object.entries(inputs).some(([k,i])=>!i.value.trim()||Number(i.value)!==values[k]))throw Error("Passage inputs changed during verification");
        const candidate=PulmoHostedPassage.search(model,values);result.replaceChildren();mechanicsResult.replaceChildren();rodPreview=null;currentCandidate=candidate.status==="VOXEL_MODEL_CANDIDATE"?candidate:null;passageInputs=currentCandidate?{...values}:null;mech.hidden=!currentCandidate;
        branchHighlight=candidate.path??null;draw();
        scientificSummary(result,"Voxel-model passage evaluation",[["Status",candidate.status.replaceAll("_"," ")],["Required envelope radius",candidate.requiredRadiusMM,"mm"],["Candidate length",candidate.lengthMM,"mm"],["Minimum conservative bound",candidate.minimumBoundMM,"mm"],["Maximum discrete turn",candidate.maximumDiscreteTurnDeg,"degrees"],["Node count",candidate.path?.length]]);
        addEvidenceExport(result,"passage",{passage:values},candidate);
        result.append(el("p","No result authorizes insertion, clinical navigation or instrument actuation. A missing candidate does not prove anatomical obstruction."));
      });panel.append(form,button,result,mech);host.append(panel);
    }catch(e){if(run!==epoch||selected!==id||!client.valid())return;host.append(el("p","Passage evidence rejected: "+e.message));}}
    else host.append(el("p","Passage bounds unavailable for this reconstruction."));
   }catch(e){if(run!==epoch||selected!==id||!client.valid())return;host.append(el("p","Spatial evidence rejected: "+e.message));}
  }else host.append(el("p","Spatial evidence unavailable for this reconstruction; no occupancy or surface correspondence claimed."));
  const select=el("select");select.setAttribute("aria-label","Inspect candidate airway branch");const all=el("option","All candidate branches");all.value="";select.append(all);
  const cap=Math.min(audit.branches.length,2000);for(let j=0;j<cap;j++){const b=audit.branches[j],o=el("option","Branch "+b.id+" · "+b.lengthMM.toFixed(2)+" mm"+(b.closed?" · closed":""));o.value=String(b.id);select.append(o);}
  const detail=el("div");select.onchange=()=>{detail.replaceChildren();const b=select.value===""?null:audit.branches[Number(select.value)];branchHighlight=b?.path??null;rodPreview=null;draw();if(b)scientificSummary(detail,"Candidate chain "+b.id,[["Component",b.component],["Length",b.lengthMM,"mm"],["Minimum EDT radius",b.minRadiusMM,"mm"],["Mean EDT radius",b.meanRadiusMM,"mm"],["Start node",b.start],["End node",b.end],["Closed chain",b.closed?"Yes":"No"]]);};
  host.append(select,detail);if(cap<audit.branches.length)host.append(el("p","Branch selector lists the first "+cap+" chains; full graph and topology counts retained."));return;
 }
 if(asset.name.endsWith("branch-graph.json")){
  if(data.schema!=="pulmo.anatomical-branch-graph/1"||!Array.isArray(data.nodes_ras_mm)||data.nodes_ras_mm.length>100000||!data.nodes_ras_mm.every(p=>Array.isArray(p)&&p.length===3&&p.every(Number.isFinite))||!Array.isArray(data.branches)||!Array.isArray(data.edges)||data.edges.length>300000||!data.edges.every(e=>Array.isArray(e)&&e.length===2&&e.every(i=>Number.isInteger(i)&&i>=0&&i<data.nodes_ras_mm.length)))throw Error("Invalid branch graph");
  $("surface-pane").hidden=true;$("graph-pane").hidden=false;graph=data;branchHighlight=null;unsupportedEdges=null;rodPreview=null;draw();host.append(el("p","Artifact graph · "+data.nodes_ras_mm.length+" nodes · "+data.branches.length+" branches. Drag to rotate."));
  const branches=data.branches, points=data.nodes_ras_mm;
  if(branches.length>300000||branches.some((b,i)=>b.id!==i||!Array.isArray(b.voxel_node_ids)||b.voxel_node_ids.length<2||b.voxel_node_ids.some(n=>!Number.isInteger(n)||n<0||n>=points.length)||!Number.isFinite(b.length_mm)||b.length_mm<=0))throw Error("Invalid branch inventory");
  const degrees=new Uint32Array(points.length);for(const [a,b] of data.edges){degrees[a]++;degrees[b]++;}
  const terminals=Array.from(degrees.keys()).filter(i=>degrees[i]===1), isolated=Array.from(degrees.keys()).filter(i=>degrees[i]===0);
  scientificSummary(host,"Undirected topology", [["Terminal nodes",terminals.length],["Isolated nodes",isolated.length],["Graph components",data.graph_components?.length],["Cycle rank",data.cycle_rank],["Junction nodes",Array.from(degrees).filter(d=>d>=3).length]]);
  const selector=el("input"),root=el("input"),details=el("div"),rootButton=el("button","Evaluate selected inlet candidate"),rootStatus=el("p");
  selector.type="number";selector.min="0";selector.max=String(Math.max(0,branches.length-1));selector.step="1";selector.value="0";selector.setAttribute("aria-label","Branch ID");
  root.type="number";root.min="0";root.max=String(points.length-1);root.step="1";root.placeholder="Terminal node ID";root.setAttribute("aria-label","Candidate inlet terminal node ID");
  let levels=null;
  function renderBranch(){
    details.replaceChildren();const n=Number(selector.value),b=branches[n];if(!selector.value||!Number.isInteger(n)||!b){branchHighlight=null;draw();details.append(el("p","Select a valid branch ID."));return;}
    branchHighlight=b.voxel_node_ids;draw();
    scientificSummary(details,"Selected chain "+b.id,[["Start node",b.start],["End node",b.end],["Length",b.length_mm,"mm"],["Chord",b.chord_mm,"mm"],["Tortuosity",b.tortuosity],["Mean EDT diameter proxy",Number.isFinite(b.mean_EDT_radius_mm)?2*b.mean_EDT_radius_mm:null,"mm"],["Minimum EDT diameter proxy",Number.isFinite(b.minimum_EDT_radius_mm)?2*b.minimum_EDT_radius_mm:null,"mm"],["Root-relative chain depth",levels?.get(b.id)??"Not established"]]);
    const junctions=data.topology_inventory?.junctions;
    if(Array.isArray(junctions)&&junctions.length<=2048){
      const t=el("table"),h=el("tr");for(const v of ["Junction node","Adjacent chain","Angle (deg)"])h.append(el("th",v));t.append(h);let count=0;
      for(const j of junctions){if(!Array.isArray(j.angles))continue;for(const a of j.angles){if(!Array.isArray(a.branches)||!a.branches.includes(n)||!Number.isFinite(a.angle_deg))continue;const tr=el("tr");for(const v of [j.node,a.branches.find(x=>x!==n),a.angle_deg.toFixed(1)])tr.append(el("td",v));t.append(tr);count++;}}
      if(count)details.append(el("h3","Incident-chain chord angles"),t);
    }
  }
  rootButton.onclick=()=>{
    levels=null;const id=Number(root.value);if(!root.value||!Number.isInteger(id)||degrees[id]!==1){rootStatus.textContent="Choose a degree-one terminal node.";renderBranch();return;}
    if(data.cycle_rank!==0){rootStatus.textContent="Hierarchy withheld: graph contains cycles. No tree is fabricated.";renderBranch();return;}
    const adj=new Map();for(const b of branches){for(const [u,v] of [[b.start,b.end],[b.end,b.start]]){if(!adj.has(u))adj.set(u,[]);adj.get(u).push([v,b.id]);}}
    const visited=new Set([id]),queue=[[id,0]],depths=new Map();for(let k=0;k<queue.length;k++){const [u,d]=queue[k];for(const [v,i] of adj.get(u)||[]){if(visited.has(v))continue;visited.add(v);depths.set(i,d);queue.push([v,d+1]);}}
    levels=depths;rootStatus.textContent="Operator-selected root · "+depths.size+" reachable chains · topological depth, not anatomical generations.";renderBranch();
  };
  selector.oninput=renderBranch;
  host.append(el("h3","Branch-chain inspection"),el("p","Choose a branch ID to highlight its measured centerline. EDT diameter is a voxel proxy, not a lumen cross-section."),selector,details,el("h3","Explicit root candidate"),el("p","Candidate terminals: "+terminals.slice(0,80).join(", ")+(terminals.length>80?" …":"")),root,rootButton,rootStatus);
  if(data.topology_inventory?.junction_inventory_truncated)host.append(el("p","Angle inventory limited to first 2048 junctions; remaining junctions are not evaluated in this report."));
  if(!data.topology_inventory)host.append(el("p","Legacy graph: junction angles unavailable until reconstructed."));
  if(branches.length)renderBranch();return;
 }
 if(asset.name==="steady-flow.json"){
  if(data.schema!=="pulmo.steady-network/1"||!Array.isArray(data.edges)||data.edges.length>100000)throw Error("Invalid flow result");
  flow=data;draw();
  const t=el("table"),head=el("tr");for(const s of ["Branch","Flow (L/min)","ΔP (Pa)","Resistance (Pa·s/m³)"])head.append(el("th",s));t.append(head);
  for(const e of data.edges.slice(0,500)){const tr=el("tr");for(const v of [e.id,Number(e.flow_m3_s*60000).toPrecision(4),Number(e.pressure_drop_Pa).toPrecision(4),Number(e.resistance_Pa_s_m3).toPrecision(4)])tr.append(el("td",v));t.append(tr);}host.append(el("p","Steady network · "+data.edges.length+" branches · research review pending"),t);return;
 }
 if(data.schema==="pulmo.transient-trace/1"){
  const t=data.times_s;if(!Array.isArray(t)||t.length<2||t.length>402||!t.every(Number.isFinite))throw Error("Invalid time trace");
  const group=(name,rows,key,units)=>{if(!Array.isArray(rows)||rows.length>8)throw Error("Invalid series");const title=el("h3",name),cv=el("canvas");cv.width=720;cv.height=190;cv.className="trace-chart";host.append(title,cv);const c=cv.getContext("2d"),series=rows.map(r=>{if(!Array.isArray(r[key])||r[key].length!==t.length||!r[key].every(Number.isFinite))throw Error("Invalid trace");return r;});if(!series.length)return;
   const values=series.flatMap(r=>r[key]),lo=Math.min(...values),hi=Math.max(...values),span=Math.max(1e-20,hi-lo),colors=["#9ec7d4","#dbb0a0","#b9bc85","#afaad7","#71bba5","#db8a91","#d9c879","#8da6d0"];c.fillStyle="#a0a7b1";c.font="12px monospace";c.fillText(hi.toPrecision(4)+" "+units,5,14);c.fillText(lo.toPrecision(4),5,166);c.fillText(t.at(-1)+" s",660,185);for(const [i,r] of series.entries()){c.strokeStyle=colors[i];c.beginPath();r[key].forEach((v,j)=>{const x=80+620*(t[j]-t[0])/Math.max(1e-12,t.at(-1)-t[0]),y=20+140*(hi-v)/span;j?c.lineTo(x,y):c.moveTo(x,y);});c.stroke();}host.append(el("p",series.map(r=>"ID "+r.id).join(" · ")+" · "+units+" · display subsample"));};
  group("Pressure waveform",data.nodes,"pressure_Pa","Pa");group("Flow waveform",data.edges,"flow_m3_s","m³/s");return;
 }
 if(data.schema==="pulmo.boundary-face-index/1"){
  if(!Array.isArray(data.centroid_ras_mm)||data.face_count!==data.centroid_ras_mm.length||data.face_count>48000)throw Error("Invalid face index");
  host.append(el("p",data.face_count+" exterior face IDs · mesh "+data.mesh_sha256+" · no assigned boundary conditions."));
  const sel=el("select");for(const [i,name] of ["R","A","S"].entries()){const o=el("option",name+" axis");o.value=String(i);sel.append(o);}
  const lo=el("input"),hi=el("input");lo.type=hi.type="number";lo.placeholder="Minimum mm";hi.placeholder="Maximum mm";lo.step=hi.step="any";
  const b=el("button","Find face IDs"),out=el("pre");b.addEventListener("click",()=>{if(!lo.value||!hi.value||!Number.isFinite(Number(lo.value))||!Number.isFinite(Number(hi.value))||Number(lo.value)>Number(hi.value)){out.textContent="Enter a valid coordinate interval.";return;}const ids=[];data.centroid_ras_mm.forEach((v,i)=>{if(v[Number(sel.value)]>=Number(lo.value)&&v[Number(sel.value)]<=Number(hi.value))ids.push(i);});out.textContent=ids.length+" candidate faces; inspect selection before assigning role.\n"+JSON.stringify(ids);});
  host.append(sel,lo,hi,b,out);return;
 }
 const pre=el("pre",JSON.stringify(data,null,2).slice(0,25000));host.append(pre);
}
function draw(){
 const c=$("graph"),ctx=c.getContext("2d");ctx.clearRect(0,0,c.width,c.height);$("empty-view").hidden=!!graph;if(!graph||!graph.nodes_ras_mm.length)return;
 const points=graph.nodes_ras_mm,lo=[Infinity,Infinity,Infinity],hi=[-Infinity,-Infinity,-Infinity];
 for(const p of points)for(let i=0;i<3;i++){lo[i]=Math.min(lo[i],p[i]);hi[i]=Math.max(hi[i],p[i]);}
 const center=lo.map((v,i)=>(v+hi[i])/2),scale=Math.min(c.width,c.height)*.78/Math.max(1,...hi.map((v,i)=>v-lo[i]));
 const project=p=>{let [x,y,z]=p.map((v,i)=>v-center[i]);let X=x*Math.cos(yaw)-y*Math.sin(yaw),Y=x*Math.sin(yaw)+y*Math.cos(yaw);return [c.width/2+X*scale,c.height/2-(z*Math.cos(pitch)-Y*Math.sin(pitch))*scale];};const projected=points.map(project);
 ctx.strokeStyle="#a6b8c5";ctx.lineWidth=1.5;ctx.beginPath();for(const e of graph.edges){const p=projected[e[0]],q=projected[e[1]];ctx.moveTo(...p);ctx.lineTo(...q);}ctx.stroke();if(unsupportedEdges?.length){ctx.strokeStyle="#ed7776";ctx.lineWidth=2.5;ctx.beginPath();for(const i of unsupportedEdges){const e=graph.edges[i];if(!e)continue;ctx.moveTo(...projected[e[0]]);ctx.lineTo(...projected[e[1]]);}ctx.stroke();}if(branchHighlight?.length>1){ctx.strokeStyle="#efbd72";ctx.lineWidth=3;ctx.beginPath();for(let i=0;i<branchHighlight.length;i++){const p=projected[branchHighlight[i]];if(i)ctx.lineTo(...p);else ctx.moveTo(...p);}ctx.stroke();}
 if(rodPreview?.length>1){ctx.strokeStyle="#66d8ee";ctx.lineWidth=2.5;ctx.beginPath();rodPreview.forEach((v,i)=>{const p=project(v.deformedRASmm);if(i)ctx.lineTo(...p);else ctx.moveTo(...p);});ctx.stroke();for(const v of rodPreview.filter(v=>v.constraintActive)){const p=project(v.deformedRASmm);ctx.fillStyle="#66d8ee";ctx.beginPath();ctx.arc(p[0],p[1],3,0,Math.PI*2);ctx.fill();}}
 // A flow result is displayed in the table; do not paint an unrelated graph.
}
$("graph").addEventListener("pointerdown",e=>{if(!graph)return;drag=[e.clientX,e.clientY];$("graph").setPointerCapture(e.pointerId);});
$("graph").addEventListener("pointermove",e=>{if(!drag)return;yaw+=(e.clientX-drag[0])*.009;pitch=Math.max(-1.5,Math.min(1.5,pitch+(e.clientY-drag[1])*.009));drag=[e.clientX,e.clientY];draw();});
for(const ev of ["pointerup","pointercancel","lostpointercapture"])$("graph").addEventListener(ev,()=>drag=null);
$("signin").addEventListener("submit",e=>{e.preventDefault();if(!caps?.ready||!caps?.research_intake_configured)return;action(async()=>{const password=$("password").value;$("password").value="";await client.signIn($("email").value.trim(),password);await client.list();status("Research account authorized. Select or create an approved research case.");await refresh();});});
$("signout").addEventListener("click",()=>{const done=client.signOut();reset();status("Signed out locally.");done.catch(()=>{});});
function setLayout(name,on){
 const b=document.body,button=$("toggle-"+name);
 b.classList.toggle("layout-"+name,on);
 if(name==="focus"){button.setAttribute("aria-pressed",String(on));button.textContent=on?"Exit focus":"Focus viewer";}
 else{button.setAttribute("aria-expanded",String(!on));button.textContent=(on?"Show ":"Hide ")+name;}
 requestAnimationFrame(()=>window.dispatchEvent(new Event("resize")));
}
for(const name of ["cases","workflow","inspector","focus"]){$("toggle-"+name).addEventListener("click",()=>setLayout(name,!document.body.classList.contains("layout-"+name)));}
$("refresh").addEventListener("click",()=>{checkConnection();if(inspection)void verifyInspection();else refresh();});
$("export-evidence").addEventListener("click",()=>action(async run=>{
 const id=selected,data=await client.evidence(id);if(run!==epoch)return;
 if(data.schema!=="pulmo.case-evidence/1"||data.case_id!==id)throw Error("Invalid case evidence");
 const url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:"application/json"})),link=el("a");link.href=url;link.download="PulmoSIMU-"+id.slice(0,8)+"-evidence.json";link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
 status("Verified case evidence exported. Individual source and derived files remain separate.");
}));
$("retry-anatomy").addEventListener("click",()=>{if(!window.confirm("Retry the failed reconstruction using the same normalized input and model?"))return;action(async run=>{await client.retryAnatomy(selected,record.workflow.normalized.sha256);if(run!==epoch)return;status("Reconstruction requeued.");await refresh();});});
$("close-immersive").addEventListener("click",()=>{closeImmersive();controls();void refresh();});
$("open-immersive").addEventListener("click",()=>action(run=>openCampusViewer(run,"anatomy")));
$("show-atlas").addEventListener("click",()=>action(async run=>{const a=assets.find(x=>x.group==="anatomy"&&x.name==="atlas/quality.json");if(!a)throw Error("Atlas report unavailable");const data=JSON.parse(new TextDecoder().decode(await client.asset(selected,a)));if(run!==epoch)return;await inspect(a,data,run,true);}));
$("show-surface").addEventListener("click",()=>action(async run=>{
 resetView();
 const a=assets.find(a=>a.name==="airway-surface/airway.glb"&&a.group==="anatomy");if(!a)throw Error("Verified surface unavailable");
 status("Loading verified anatomical surface…");
 const loaded=await campusAccess.loadAnatomy(selected);if(run!==epoch)return;
 const bytes=loaded.bytes;
 $("surface-pane").hidden=false;$("graph-pane").hidden=true;
 try{const m=surface.load(bytes);$("result").replaceChildren(el("p","Source-derived airway surface · "+m.vertices.toLocaleString()+" vertices · "+m.triangles.toLocaleString()+" triangles"));$( "result").append(el("p","Case-linked artifact verified · SHA-256 "+loaded.evidence.assetSha256+" · spatial registration not verified · research review pending"));status("Drag to orbit; scroll or use zoom controls.");}
 catch(e){$("surface-pane").hidden=true;$("graph-pane").hidden=false;throw e;}
}));
$("surface-home").addEventListener("click",surface.home);
$("surface-in").addEventListener("click",()=>surface.scale(1.2));
$("surface-out").addEventListener("click",()=>surface.scale(1/1.2));

function appendLinkedNetwork(host,planes,digest,run,id){
 const panel=el("section",undefined,"linked-network"),heading=el("h3","CT-linked network inspection"),load=el("button","Load verified network coordinates"),out=el("div");load.type="button";panel.append(heading,el("p","Compare native voxel slice indices with source-linked network nodes. This is not a segmentation overlay or clinical navigation."),load,out);host.append(panel);
 load.onclick=()=>action(async token=>{
  if(token!==run||selected!==id||record?.workflow?.normalized?.sha256!==digest||!panel.isConnected)return;
  const asset=assets.find(a=>a.group==="anatomy"&&a.name==="atlas/network-graph.json");if(!asset)throw Error("Network artifact unavailable for this case");
  const data=JSON.parse(new TextDecoder("utf-8",{fatal:true}).decode(await client.asset(id,asset)));
  if(token!==epoch||selected!==id||!panel.isConnected)return;
  if(!await campusAccess.revalidate(id,[asset]))throw Error("Network authorization changed");
  if(token!==epoch||selected!==id||!panel.isConnected)return;
  const shape=data.source_shape,aff=data.voxel_to_ras_mm;
  if(data.schema!=="pulmo.atlas-networks/1"||data.ct_sha256!==digest||!Array.isArray(shape)||shape.length!==3||!shape.every(v=>Number.isSafeInteger(v)&&v>0)||!Array.isArray(aff)||aff.length!==4||!aff.every(r=>Array.isArray(r)&&r.length===4&&r.every(Number.isFinite)))throw Error("Network CT identity or affine mismatch");
  for(const p of planes)if(p.index<0||p.index>=shape[p.axis])throw Error("CT slice index outside network source grid");
  const entries=Object.entries(data.networks||{}).filter(([k])=>["airway","artery","vein"].includes(k));
  for(const [k,g] of entries){if(!Array.isArray(g.nodes_ijk)||!Array.isArray(g.nodes_ras_mm)||g.nodes_ijk.length!==g.nodes_ras_mm.length||g.nodes_ijk.length>250000||!Array.isArray(g.edges)||g.edges.length>500000)throw Error("Invalid network coordinate arrays");for(let i=0;i<g.nodes_ijk.length;i++){const p=g.nodes_ijk[i],r=g.nodes_ras_mm[i];if(!Array.isArray(p)||p.length!==3||!p.every((v,j)=>Number.isInteger(v)&&v>=0&&v<shape[j])||!Array.isArray(r)||r.length!==3||!r.every((v,j)=>Number.isFinite(v)&&Math.abs(v-(aff[j][3]+p.reduce((s,x,k)=>s+x*aff[j][k],0)))<.001))throw Error("Network affine coordinate mismatch");}for(const edge of g.edges)if(!Array.isArray(edge)||edge.length!==2||!edge.every(i=>Number.isInteger(i)&&i>=0&&i<g.nodes_ijk.length))throw Error("Invalid network edge");}
  if(!entries.some(([,g])=>g.nodes_ijk.length))throw Error("No usable network nodes");
  out.replaceChildren();const network=el("select"),plane=el("select"),node=el("input"),second=el("input"),choose=el("button","Inspect coordinates"),result=el("pre"),canvas=el("canvas");canvas.width=640;canvas.height=420;canvas.className="field-chart";canvas.setAttribute("aria-label","Independent native voxel network slice projection");
  network.setAttribute("aria-label","Network");plane.setAttribute("aria-label","CT plane");node.type=second.type="number";node.min=second.min="0";node.step=second.step="1";node.value="0";second.placeholder="Optional second node";node.setAttribute("aria-label","First node index");second.setAttribute("aria-label","Second node index");choose.type="button";
  for(const [k,g] of entries){if(!g.nodes_ijk.length)continue;const o=el("option",k+" · "+g.nodes_ijk.length+" nodes");o.value=k;network.append(o);}
  for(const p of planes){const o=el("option","Axis "+["I","J","K"][p.axis]+" · slice "+p.index);o.value=p.axis;plane.append(o);}
  const paint=()=>{if(token!==epoch||selected!==id||!client.valid()||!assets.some(a=>a.asset_id===asset.asset_id&&a.sha256===asset.sha256)){out.replaceChildren(el("p","Network access ended; reload verified coordinates."));return;}const g=data.networks[network.value],p=planes.find(p=>p.axis===Number(plane.value)),axes=[0,1,2].filter(i=>i!==p.axis),ctx=canvas.getContext("2d"),scale=Math.min(570/Math.max(1,shape[axes[0]]-1),350/Math.max(1,shape[axes[1]]-1)),xy=q=>[35+q[axes[0]]*scale,35+q[axes[1]]*scale];ctx.fillStyle="#09121b";ctx.fillRect(0,0,640,420);ctx.fillStyle="#a9c5d6";ctx.font="12px system-ui";ctx.fillText("Native index projection · not registered image overlay",20,18);let count=0;ctx.fillStyle="#74cee6";for(const q of g.nodes_ijk)if(q[p.axis]===p.index){const pos=xy(q);ctx.fillRect(pos[0]-1,pos[1]-1,3,3);count++;}const i=Number(node.value),j=second.value===""?null:Number(second.value);if(node.value===""||!Number.isInteger(i)||i<0||i>=g.nodes_ijk.length||j!==null&&(!Number.isInteger(j)||j<0||j>=g.nodes_ijk.length)){result.textContent="Enter valid zero-based node IDs.";return;}const q=g.nodes_ijk[i],r=g.nodes_ras_mm[i],d=q[p.axis]-p.index;if(d===0){ctx.strokeStyle="#f1bc72";const pos=xy(q);ctx.beginPath();ctx.arc(pos[0],pos[1],6,0,Math.PI*2);ctx.stroke();}const length=j===null?null:Math.hypot(...r.map((v,k)=>v-g.nodes_ras_mm[j][k]));const edge=j!==null&&g.edges.some(e=>e[0]===i&&e[1]===j||e[1]===i&&e[0]===j);result.textContent="Exact slice nodes: "+count+"\nNode "+i+" · IJK "+q.join(", ")+"\nRAS (mm): "+r.map(v=>v.toFixed(3)).join(", ")+"\nSlice offset: "+d+" voxels"+(length===null?"":"\nEuclidean separation: "+length.toFixed(3)+" mm · "+(edge?"direct graph edge":"not a direct graph edge")+" · not path length");};
  network.onchange=()=>{node.value="0";second.value="";paint();};plane.onchange=choose.onclick=paint;out.append(network,plane,el("p","Node IDs · optional second point for Euclidean separation"),node,second,choose,canvas,result);paint();
 });
}

async function loadCt(run,indices=null,mask=null,window=[-600,1500]){
 const digest=record?.workflow?.normalized?.sha256;
 const data=await client.preview(selected,digest,indices,mask,window);
 if(run!==epoch)return;
 if(data.schema!=="pulmo.ct-preview/1"||data.normalized_sha256!==digest||!Array.isArray(data.planes)||data.planes.length!==3)throw Error("Invalid CT overview");
 const host=$("ct-overview"),panels=[];if(data.window_center_hu!==window[0]||data.window_width_hu!==window[1])throw Error("CT window mismatch");if(indices&&data.planes.some(p=>p.index!==indices[p.axis]))throw Error("Requested slice mismatch");if(mask&&(!assets.some(a=>a.asset_id===mask&&a.sha256===data.mask_asset?.sha256)||data.mask_asset?.asset_id!==mask))throw Error("Mask identity mismatch");
 for(const p of data.planes){
  if(!Number.isInteger(p.axis)||p.axis<0||p.axis>2||!Number.isInteger(p.index)||typeof p.png_base64!=="string"||p.png_base64.length>6*1024*1024||!Array.isArray(p.shape)||p.shape.length!==2||!p.shape.every(x=>Number.isInteger(x)&&x>0&&x<=2048)||!Array.isArray(p.spacing_mm)||p.spacing_mm.length!==2||!p.spacing_mm.every(x=>Number.isFinite(x)&&x>0))throw Error("Invalid CT plane");
  const source=mask?p.mask_png_base64:p.png_base64;if(typeof source!=="string"||source.length>24*1024*1024)throw Error("Invalid preview image");const bytes=Uint8Array.from(atob(source),c=>c.charCodeAt(0));
  const image=el("img");image.alt="Normalized native voxel plane "+p.axis;
  const url=URL.createObjectURL(new Blob([bytes],{type:"image/png"}));
  image.onload=image.onerror=()=>URL.revokeObjectURL(url);image.src=url;
  const panel=el("figure");const imageHost=el("div",undefined,"ct-crosshair-image");const axes=[0,1,2].filter(i=>i!==p.axis),sorted=data.planes.slice().sort((a,b)=>a.axis-b.axis).map(x=>x.index);imageHost.style.aspectRatio=String((p.shape[0]*p.spacing_mm[0])/(p.shape[1]*p.spacing_mm[1]));imageHost.style.setProperty("--ct-x",((sorted[axes[0]]+.5)/p.shape[0]*100)+"%");imageHost.style.setProperty("--ct-y",((1-(sorted[axes[1]]+.5)/p.shape[1])*100)+"%");imageHost.append(image);imageHost.onclick=e=>{const r=imageHost.getBoundingClientRect();if(!r.width||!r.height)return;const next=[...sorted];next[axes[0]]=Math.max(0,Math.min(p.shape[0]-1,Math.floor((e.clientX-r.left)/r.width*p.shape[0])));next[axes[1]]=Math.max(0,Math.min(p.shape[1]-1,Math.floor((1-(e.clientY-r.top)/r.height)*p.shape[1])));action(t=>loadCt(t,next,mask,window));};const linkButton=el("button","Highlight plane in 3D");linkButton.type="button";linkButton.dataset.ctAxis=String(p.axis);linkButton.setAttribute("aria-pressed","false");linkButton.onclick=()=>{selectCtLink(p.axis);status("Native plane "+["I","J","K"][p.axis]+" selected · open 3D anatomy to inspect its surface intersection band.");};panel.append(imageHost,el("figcaption","Axis "+["I","J","K"][p.axis]+" · slice "+p.index+" · "+p.shape.join(" × ")),linkButton);if(mask&&Array.isArray(p.mask_slice_metrics)){const names=data.mask_asset?.name==="lung-model/lobes.nii.gz"?["","LUL","LLL","RUL","RML","RLL"]:["","Mask"];panel.append(el("small",p.mask_slice_metrics.filter(q=>q.voxels>0&&Number.isFinite(q.area_mm2)).map(q=>(names[q.label]||"Label "+q.label)+" "+q.area_mm2.toFixed(1)+" mm²").join(" · ")||"No mask voxels on this slice"));}panels.push(panel);
 }
 if(new Set(data.planes.map(p=>p.axis)).size!==3)throw Error("Duplicate CT axes");const prior=currentCtLink();ctLink={id:selected,digest,planes:data.planes.map(({axis,index})=>({axis,index})),axis:prior?.axis??null};const nav=el("div",undefined,"metric-grid");const navigation=el("details",undefined,"ct-navigation");navigation.append(el("summary","Slice and window controls"),nav);const sliders=[];if(Array.isArray(data.source_shape)&&data.source_shape.length===3&&data.source_shape.every(v=>Number.isInteger(v)&&v>=2&&v<=2048)){for(let i=0;i<3;i++){const label=el("label","Axis "+["I","J","K"][i]+" slice index"),input=el("input");input.type="number";input.min="0";input.max=String(data.source_shape[i]-1);input.step="1";input.value=String(data.planes.find(p=>p.axis===i).index);label.append(input);nav.append(label);sliders.push(input);}const masks=el("select");masks.setAttribute("aria-label","Verified segmentation overlay");const off=el("option","No segmentation overlay");off.value="";masks.append(off);for(const a of assets.filter(a=>a.group==="anatomy"&&["airway.nii.gz","atlas/artery-mask.nii.gz","atlas/vein-mask.nii.gz","regions/artery/mask.nii.gz","regions/vein/mask.nii.gz","lung-model/lobes.nii.gz"].includes(a.name))){const o=el("option",a.name);o.value=a.asset_id;masks.append(o);}masks.value=mask||"";const wc=el("input"),ww=el("input"),preset=el("select");wc.type=ww.type="number";wc.min="-2000";wc.max="3000";ww.min="1";ww.max="6000";wc.value=String(window[0]);ww.value=String(window[1]);for(const [v,t] of [["","Custom window"],["-600,1500","Lung"],["40,350","Soft tissue"],["300,1500","Bone"]]){const o=el("option",t);o.value=v;preset.append(o);}preset.onchange=()=>{if(preset.value)[wc.value,ww.value]=preset.value.split(",");};const lc=el("label","Window center (HU)"),lw=el("label","Window width (HU)");lc.append(wc);lw.append(ww);const apply=el("button","Load selected slices");apply.type="button";apply.onclick=()=>action(t=>loadCt(t,sliders.map(i=>Number(i.value)),masks.value||null,[Number(wc.value),Number(ww.value)]));nav.append(masks,preset,lc,lw,apply);}host.replaceChildren(el("h3","Normalized CT · native voxel planes · W "+window[1]+" / C "+window[0]),navigation,...panels);host.hidden=false;atlasViewer?.setPlanes(ctLink.planes);selectCtLink(ctLink.axis);appendLinkedNetwork(host,data.planes,digest,run,selected);
 status(mask?"Verified binary segmentation overlay · native voxel planes.":"Source-verified CT overview loaded. Native voxel planes; not anatomical orientation labels.");
}
$("inspect-ct").addEventListener("click",()=>action(run=>loadCt(run)));
$("upload").addEventListener("click",()=>action(async run=>{status("Transferring original CT…");const r=await client.upload($("source").files[0],$("research").checked,$("hu").checked,caps.research_intake_max_bytes);if(run!==epoch)return;refreshing=false;clearCase();selected=r.case_id;record=r;newCases.add(r.case_id);$("source").value="";$("research").checked=false;$("hu").checked=false;status("Case received; workflow state will update automatically.");await refresh();}));
$("anatomy").addEventListener("click",()=>action(async run=>{await client.anatomy(selected,record.workflow.normalized.sha256);if(run!==epoch)return;$("anatomy-review").checked=false;status("Reconstruction request queued.");await refresh();}));
$("run").addEventListener("click",()=>action(async run=>{const a=assets.find(x=>x.asset_id===$("parent").value),mode=$("mode").value;if(!a)throw Error("Verified parent required");const parameters=JSON.parse($("parameters").value);const queued=await client.experiment(selected,{mode,parent_experiment_id:["cardiopulmonary","transient_airway","linear_solid","hyperelastic_solid","coupled_fsi","fsi_sensitivity"].includes(mode)?a.group:null,parent_sha256:a.sha256,parameters,review_attested:$("experiment-review").checked});if(run!==epoch)return;$("experiment-review").checked=false;const jobId=queued?.experiment_id??queued?.experiment?.experiment_id;if(typeof jobId==="string"){if(queued.reused===false)newRuns.add(runKey(selected,jobId));else if(queued.reused===true)reusedRuns.add(runKey(selected,jobId));}if(respiratoryResults[mode]&&typeof (queued?.experiment_id??queued?.experiment?.experiment_id)==="string"){pendingResult={caseId:selected,experimentId:queued.experiment_id??queued.experiment.experiment_id};if(inspection)resetView();document.dispatchEvent(new Event("pulmo-open-experiments"));}status(queued?.reused===true?"Identical experiment already exists · reusing existing run.":"Experiment queued.");await refresh();}));
$("research-example").addEventListener("click",()=>{
 const mode=$("mode").value;if(!respiratoryResults[mode])return;
 if($("parameters").value.trim()&&!window.confirm("Replace parameter draft with the assumed research example?"))return;
 const lobes=["LUL","LLL","RUL","RML","RLL"],each=x=>Object.fromEntries(lobes.map(l=>[l,{...x}]));
 const mechanics={operator_parameters_attested:true,parameter_source:"ASSUMED_RESEARCH",period_s:4,cycles:3,steps_per_cycle:100,airway_opening_pressure_Pa:0,pleural_pressure_swing_Pa:250,central_resistance_Pa_s_m3:200000,lobes:each({reference_gas_volume_ml:800,compliance_ml_Pa:.5,resistance_Pa_s_m3:800000,regional_effort_factor:1})};
 const coupled={surface_representation:"MASK_DERIVED_DISPLAY",mechanics:{...mechanics,cycles:8,steps_per_cycle:100},inspiration_fraction:.4,boundary:{constraint_profile:"APEX_TO_BASE/1",max_radial_wall_displacement_mm:15,max_diaphragm_displacement_mm:20,max_lateral_displacement_mm:12,max_AP_displacement_mm:10,apical_strain_fraction:.2,lateral_share:.25,anterior_share:.25},feedback:{radius_exponent:1/3,length_exponent:1/3}};
 const cardio={operator_parameters_attested:true,parameter_source:"ASSUMED_RESEARCH",pulmonary_arterial_pressure_Pa:2000,pulmonary_venous_pressure_Pa:600,dry_gas_pressure_mmHg:713,fresh_gas_STPD_per_source_L:.83,inspired_O2_fraction:.21,hemoglobin_g_dL:15,venous_PO2_mmHg:40,venous_PCO2_mmHg:46,venous_CO2_content_ml_dL:52,CO2_slope_ml_dL_mmHg:.6,P50_mmHg:26.8,hill_exponent:2.7,lobes:each({reference_vascular_resistance_Pa_s_m3:84000000,volume_resistance_coefficient:2,fresh_fraction:.7})};
 $("parameters").value=JSON.stringify(mode==="coupled_respiration"?coupled:mode==="cardiopulmonary"?cardio:mechanics,null,2);$("experiment-review").checked=false;controls();
 status("Assumed research example loaded. Review parameters before attesting; not calibrated to the CT.");
});
$("parameter-template").addEventListener("click",()=>{
 const mode=$("mode").value,a=assets.find(x=>x.asset_id===$("parent").value),mesh=assets.find(x=>x.name==="domain/volume-mesh.npz");
 const vascular={selected_branch_ids:[],viscosity_Pa_s:null,density_kg_m3:null,max_gap_mm:null,times_s:[],inlet_node:null,pressure_waveform_Pa:null,flow_waveform_m3_s:null,outlets:{},quadratic_losses_Pa_s2_m6:{},operator_parameters_attested:false};
 const templates={steady_airway:{selected_branch_ids:[],viscosity_Pa_s:null,density_kg_m3:null,max_gap_mm:null,pressures_Pa:{},injections_m3_s:{},operator_selection_attested:false},
 transient_airway:{times_s:[],pressure_waveforms_Pa:{},compliances_m3_Pa:{},initial_pressures_Pa:{},quadratic_losses_Pa_s2_m6:{},injection_waveforms_m3_s:{},operator_parameters_attested:false},
 fluid_fem:{mesh_asset:"volume-mesh.npz",mesh_sha256:mesh?.sha256||null,patches:[{name:"",role:"inlet",face_ids:[],pressure_Pa:null},{name:"",role:"outlet",face_ids:[],pressure_Pa:null}],viscosity_Pa_s:null,density_kg_m3:null,operator_boundary_attested:false}};
 templates.dynamic_respiration={operator_parameters_attested:false,parameter_source:"ASSUMED_RESEARCH",period_s:null,cycles:null,steps_per_cycle:null,airway_opening_pressure_Pa:null,pleural_pressure_swing_Pa:null,central_resistance_Pa_s_m3:null,lobes:Object.fromEntries(["LUL","LLL","RUL","RML","RLL"].map(l=>[l,{reference_gas_volume_ml:null,compliance_ml_Pa:null,resistance_Pa_s_m3:null,regional_effort_factor:null}]))};
 templates.cardiopulmonary=PulmoHostedCardiopulmonary.template();
 templates.coupled_respiration={surface_representation:"MASK_DERIVED_DISPLAY",mechanics:templates.dynamic_respiration,inspiration_fraction:null,boundary:{constraint_profile:"APEX_TO_BASE/1",max_radial_wall_displacement_mm:null,max_diaphragm_displacement_mm:null,max_lateral_displacement_mm:null,max_AP_displacement_mm:null,apical_strain_fraction:null,lateral_share:null,anterior_share:null},feedback:{radius_exponent:null,length_exponent:null}};
 templates.spatial_twin={operator_parameters_attested:false,parameter_source:"ASSUMED_RESEARCH",air_viscosity_Pa_s:null,blood_viscosity_Pa_s:null,airway_inlet_pressure_Pa:null,alveolar_pressure_Pa:null,arterial_pressure_Pa:null,venous_pressure_Pa:null,roots:{airway:null,artery:null,vein:null},terminal_pairs:[{airway:null,artery:null,vein:null,microvascular_resistance_Pa_s_m3:null,fresh_fraction:null}],scenarios:[]};
 templates.regional_twin={operator_parameters_attested:false,parameter_source:"ASSUMED_RESEARCH",air_viscosity_Pa_s:null,airway_inlet_pressure_Pa:null,alveolar_pressure_Pa:null,arterial_pressure_Pa:null,venous_pressure_Pa:null,lobes:Object.fromEntries(["LUL","LLL","RUL","RML","RLL"].map(l=>[l,{airway_length_mm:null,airway_radius_mm:null,fresh_fraction:null,arterial_resistance_Pa_s_m3:null,microvascular_resistance_Pa_s_m3:null,venous_resistance_Pa_s_m3:null}])),perturbations:[]};
 const wall=assets.find(x=>x.name==="regions/airway-wall/mask.nii.gz"),air=assets.find(x=>x.name==="airway.nii.gz");
 const selectedSolid=assets.find(x=>x.group===a?.group&&x.name==="solid/volume-mesh.npz"),selectedFluid=assets.find(x=>x.group===a?.group&&x.name==="fluid/volume-mesh.npz");
 templates.prepare_wall_domains={roi_ijk:[],normalized_sha256:record?.workflow?.normalized?.sha256||null,airway_mask_sha256:air?.sha256||null,wall_mask_sha256:wall?.sha256||null,operator_wall_candidate_attested:false};
 templates.linear_solid={mesh_asset:"volume-mesh.npz",mesh_sha256:selectedSolid?.sha256||null,young_modulus_Pa:null,poisson_ratio:null,constraints:[],tractions:[],body_force_N_m3:[0,0,0],operator_material_and_boundary_attested:false};
 templates.hyperelastic_solid={...templates.linear_solid,load_steps:null};
 templates.coupled_fsi={fluid_mesh_sha256:selectedFluid?.sha256||null,solid_mesh_sha256:selectedSolid?.sha256||null,interface_face_pairs:[],patches:[],viscosity_Pa_s:null,density_kg_m3:null,young_modulus_Pa:null,poisson_ratio:null,constraints:[],relaxation:null,tolerance_mm:null,max_iterations:null,operator_interface_and_material_attested:false};
 templates.fsi_sensitivity={baseline:templates.coupled_fsi,parameter:"",lower:null,upper:null,operator_range_attested:false};
 templates.transient_fem={...templates.fluid_fem,times_s:[],pressure_waveforms_Pa:{},flow_model:"stokes"};
 templates.arterial_haemodynamics=vascular;templates.venous_haemodynamics=vascular;
 if($("parameters").value.trim()&&!window.confirm("Replace current parameter text?"))return;
 $("parameters").value=JSON.stringify(templates[mode],null,2);$("experiment-review").checked=false;controls();
});
for(const [id,key] of [["timing-period","period_s"],["timing-cycles","cycles"],["timing-inspiration","inspiration_fraction"]])$(id).addEventListener("change",()=>{if($("mode").value!=="coupled_respiration")return;const p=JSON.parse($("parameters").value),n=$(id).valueAsNumber;if(key==="inspiration_fraction")p[key]=Number.isFinite(n)?n/100:null;else p.mechanics[key]=Number.isFinite(n)?n:null;$("parameters").value=JSON.stringify(p,null,2);$("experiment-review").checked=false;controls();});
function boundaryFields(){return [["boundary-radial","max_radial_wall_displacement_mm"],["boundary-lateral","max_lateral_displacement_mm"],["boundary-ap","max_AP_displacement_mm"],["boundary-inferior","max_diaphragm_displacement_mm"],["boundary-apical","apical_strain_fraction"]];}
for(const [id,key] of boundaryFields())$(id).addEventListener("change",()=>{if($("mode").value!=="coupled_respiration")return;const p=JSON.parse($("parameters").value),n=$(id).valueAsNumber;if(p.boundary?.constraint_profile!=="APEX_TO_BASE/1")return;p.boundary[key]=Number.isFinite(n)?(key==="apical_strain_fraction"?n/100:n):null;$("parameters").value=JSON.stringify(p,null,2);$("experiment-review").checked=false;controls();});
$("mode").addEventListener("change",()=>{parentOptions();$("parameters").value="";$("experiment-review").checked=false;controls();});
$("parameters").addEventListener("input",()=>{$("experiment-review").checked=false;});
for(const id of ["source","research","hu","anatomy-review","experiment-review","parameters","parent"])$(id).addEventListener("input",controls);
async function verifyViewer(){if(viewerRecheck||!immersiveViewer||!immersiveEvidence)return;const v=immersiveViewer,e=immersiveEvidence,q=campusAccess.snapshot();viewerRecheck=true;try{const required=e.required??q?.assets.filter(a=>a.group==="anatomy"&&["airway-surface/airway.glb","airway-surface/reconstruction.json","anatomy-receipt.json"].includes(a.name));const valid=immersiveValid(e)&&required?.length>0&&(e.kind==="numerical"||e.kind==="rod"||required.length===3)&&await campusAccess.revalidate(e.caseId,required);if(!valid&&immersiveViewer===v){closeImmersive();controls();status("Viewer closed: current case authorization or artifact identity could not be revalidated.");}}finally{viewerRecheck=false;}}
setInterval(()=>{if(!client.valid()&&!$("signout").hidden){reset();status("Session expired. Sign in again.");}else if(immersiveViewer&&immersiveEvidence){if(!immersiveValid(immersiveEvidence)){closeImmersive();controls();}else if(!busy)verifyViewer();}else if(inspection){if(!busy&&!document.hidden)void verifyInspection();}else if(client.valid()&&!busy&&!document.hidden&&!immersiveViewer)refresh();},6000);
document.addEventListener("visibilitychange",()=>{if(!document.hidden&&!busy&&immersiveViewer&&immersiveEvidence)verifyViewer();});
window.addEventListener("pagehide",reset);
render();renderList();
let checking=false;
async function checkConnection(){
 if(!client.configured||checking||busy)return;
 checking=true;
 try{const v=await client.capabilities();if(!v||typeof v.ready!=="boolean")throw Error("Invalid capabilities response");caps=v;$("footer-state").textContent=(v.profile||"Service reachable")+" · "+(v.storage?.ready?"STORAGE READY":"STORAGE UNAVAILABLE")+" · "+(v.model?.ready?"MODEL VERIFIED":"MODEL NOT READY");if(!client.valid())status(!v.ready?"Scientific runtime not ready. Local anatomy remains available.":v.research_intake_configured?"Sign in with an approved research account.":"Scientific runtime reachable; research access is not enabled. Local anatomy remains available.");controls();
 }catch{if(!client.valid()){caps=null;status("Hosted service unavailable. Retrying automatically; local anatomy remains available.");controls();}}
 finally{checking=false;}
}
let reportVerificationEpoch=0;
$("verify-report-file").addEventListener("change",()=>{reportVerificationEpoch++;$("verify-report-status").textContent="No report checked.";});
$("verify-report").addEventListener("click",async()=>{
 const token=++reportVerificationEpoch,file=$("verify-report-file").files[0],out=$("verify-report-status");
 out.textContent="Checking local report digest…";
 try{
  if(!file||file.size>32*1024*1024)throw Error("Select a JSON report within 32 MiB");
  const result=await PulmoScientificReport.verifySeal(JSON.parse(await file.text()));
  if(token===reportVerificationEpoch)out.textContent="Digest matches · "+result.serverCount+" server entries · "+result.localCount+" local entries · SHA-256 "+result.sha256+". Authenticity and solver replay not verified.";
 }catch(e){if(token===reportVerificationEpoch)out.textContent="Rejected: "+String(e.message).slice(0,160);}
});
window.addEventListener("pagehide",()=>{reportVerificationEpoch++;$("verify-report-file").value="";$("verify-report-status").textContent="No report checked.";});
$("retry-connection").addEventListener("click",checkConnection);
if(client.configured){checkConnection();setInterval(()=>{if(!document.hidden)checkConnection();},10000);}
else{status("Hosted processing is not connected. The existing Railway endpoint and private storage must be verified before sign-in or upload. Local anatomy remains available.");controls();}
})();







/* UI03/04: presentation-only docking, existing nodes and event handlers retained. */
(function(){
"use strict";
const $=id=>document.getElementById(id), v=document.querySelector(".viewport"), b=document.body;
const make=(tag,cls)=>{const e=document.createElement(tag);e.className=cls;return e;};
const tools=v.querySelector(".workspace-layout-tools"), heading=v.querySelector(".pane-head"), status=$("notice");
const bar=make("nav","ui-workspaces");bar.setAttribute("aria-label","Case workspaces");
const stage=make("div","ui-stage"), dock=make("section","ui-dock"), workflow=make("div","ui-workflow"), imaging=make("div","ui-imaging"), physiology=make("div","ui-physiology");
const title=make("div","ui-dock-head"), label=make("strong",""), close=make("button","");close.type="button";close.textContent="Close panel ×";title.append(label,close);dock.append(title,workflow,imaging,physiology);
const move=(host,nodes)=>nodes.forEach(n=>{if(n)host.append(n);});
move(workflow,[v.querySelector(".session-local"),$("stages"),$("campus-case-status"),$("campus-stations"),$("reconstruction-status"),$("case-diagnostics-panel")]);
move(imaging,[$("inspect-ct"),$("ct-overview")]);imaging.classList.add("ui-ct-stage");stage.append(imaging);move(physiology,[$("measured-physiology")]);
const result=v.querySelector(".results");
const resultToggle=make("button","");resultToggle.type="button";resultToggle.textContent="Results";resultToggle.setAttribute("aria-expanded","true");resultToggle.onclick=()=>{const hidden=b.classList.toggle("ui-results-hidden");resultToggle.setAttribute("aria-expanded",String(!hidden));};tools.append(resultToggle);
move(stage,[$("immersive-pane"),$("surface-pane"),$("graph-pane"),result]);
v.append(bar,stage);stage.append(dock);
const inspector=document.querySelector(".inspector"), navigator=document.querySelector(".navigator"), sections=[...inspector.querySelectorAll(":scope > section")];
sections.forEach((s,i)=>s.dataset.uiGroup=i===0?"volume":i===sections.length-1?"experiments":"evidence");
const task=make("section","ui-task"),experimentTask=make("div","ui-experiment-task"),evidenceTask=make("div","ui-evidence-task"),anatomyRegistryTask=make("div","ui-anatomy-registry-task"),multiscaleTask=make("div","ui-multiscale-task");anatomyRegistryTask.id="ll-registry-host";anatomyRegistryTask.hidden=true;multiscaleTask.id="ll-multiscale-host";multiscaleTask.hidden=true;
task.hidden=true;experimentTask.hidden=true;evidenceTask.hidden=true;task.append(experimentTask,evidenceTask,anatomyRegistryTask,multiscaleTask);stage.append(task);
const ex=sections.at(-1),form=make("div","ui-setup-card"),history=make("div","ui-history-card"),formTitle=make("h2",""),historyTitle=make("h2","");
formTitle.textContent="New experiment";historyTitle.textContent="Run history";form.append(formTitle);history.append(historyTitle,$("jobs"));
const setupFields=make("div","ui-setup-fields"),presets=make("div","ui-presets"),advanced=make("details","ui-advanced"),advLabel=make("summary","");advLabel.textContent="Advanced solver parameters (JSON)";
advanced.append(advLabel,$("parameters").closest("label"),$("parameter-hint"));
move(setupFields,[$("mode").closest("label"),$("parent").closest("label"),$("parent-readiness")]);
move(presets,[$("research-example"),$("parameter-template")]);setupFields.append(presets,$("coupled-timing"),$("coupled-boundary"),advanced);
const review=make("div","ui-run-review");review.append($("experiment-review").closest("label"),$("run"));
const gates=make("details","ui-advanced ui-gates"),gateLabel=make("summary","");gateLabel.textContent="Queue prerequisites";gates.append(gateLabel,$("experiment-gate"));form.append(setupFields,gates,review);
experimentTask.append(form,history);ex.remove();
const evSections=sections.slice(1,-1),volumeSection=sections[0];
const evidenceTitle=make("h2","");evidenceTitle.textContent="Case evidence";const evHeader=make("div","ui-evidence-header");evHeader.append(evidenceTitle);evidenceTask.append(evHeader);
const evGrid=make("div","ui-evidence-grid");evidenceTask.append(evGrid);
const uploadDetails=make("details","ui-new-case"),uploadSummary=make("summary","");uploadSummary.textContent="+ New research case";uploadDetails.append(uploadSummary);const upload=$("upload-panel");upload.querySelector("h3").hidden=true;upload.before(uploadDetails);uploadDetails.append(upload);
const buttons={}; let mode="anatomy";
const compact=matchMedia("(max-width:1279px)"), single=matchMedia("(max-width:839px)");
let lastPanel="cases";const panelPreferences=new Map();
function setPanel(key,visible){const node=$("toggle-"+key);if(b.classList.contains("layout-"+key)===visible)node.click();}
function open(name){
 if(name==="result"&&!b.classList.contains("experiment-open"))name="anatomy";
 const previous=mode;
 if(previous!==name)panelPreferences.set(previous,["cases","inspector"].filter(k=>!b.classList.contains("layout-"+k)));
 mode=name;b.dataset.uiWorkspace=name;
 if(name!=="anatomy"&&name!=="combined")actionMenu.open=false;
 for(const [k,btn] of Object.entries(buttons)){btn.setAttribute("aria-pressed",String(k===name));if(k==="result")btn.hidden=!b.classList.contains("experiment-open");}
 const isDock=["workflow","physiology"].includes(name);
 dock.hidden=!isDock;workflow.hidden=name!=="workflow";imaging.hidden=!["imaging","combined"].includes(name);physiology.hidden=name!=="physiology";
 label.textContent={workflow:"Case workflow",imaging:"CT source inspection",physiology:"Measured respiratory physiology"}[name]||"";
 if(name==="physiology")$("measured-physiology").open=true;
 task.hidden=!["experiments","evidence","anatomy-registry","multiscale"].includes(name);experimentTask.hidden=name!=="experiments";evidenceTask.hidden=name!=="evidence";anatomyRegistryTask.hidden=name!=="anatomy-registry";multiscaleTask.hidden=name!=="multiscale";for(const child of stage.children)child.inert=(!task.hidden&&child!==task)||(isDock&&child!==dock);
 if(name==="evidence")evHeader.append($("export-evidence"));else if($("export-evidence").parentNode===evHeader)(volumeSection.querySelector(".ui-inspector-content")||volumeSection).append($("export-evidence"));
 for(const sec of evSections){if(name==="evidence"){evGrid.append(sec);const content=sec.querySelector(".ui-inspector-content"),toggle=sec.querySelector(".ui-inspector-toggle");if(content){content.hidden=false;toggle.setAttribute("aria-expanded","true");}}else if(sec.parentNode!==inspector)inspector.append(sec);}
 if(previous!==name){
  const wanted=panelPreferences.get(name)??(name==="anatomy"&&!single.matches?["cases"]:[]);
  for(const key of ["cases","inspector"])setPanel(key,wanted.includes(key));
 }
 if(["imaging","combined"].includes(name)&&$("ct-overview").hidden&&!$("inspect-ct").disabled)$("inspect-ct").click();
 if(name==="workflow"&&b.classList.contains("layout-workflow"))$("toggle-workflow").click();
 if(name==="experiments"&&!["dynamic_respiration","coupled_respiration","cardiopulmonary"].includes($("mode").value))advanced.open=true;
 document.dispatchEvent(new CustomEvent("pulmo-workspace-change",{detail:name}));
 requestAnimationFrame(()=>{revealTab();window.dispatchEvent(new Event("resize"));});
}
function revealTab(){const active=buttons[mode];if(!active||!bar.clientWidth||bar.scrollWidth<=bar.clientWidth)return;const r=active.getBoundingClientRect(),nav=bar.getBoundingClientRect();if(r.left<nav.left)bar.scrollLeft-=nav.left-r.left;else if(r.right>nav.right)bar.scrollLeft+=r.right-nav.right;}
if(typeof ResizeObserver==="function")new ResizeObserver(revealTab).observe(bar);
for(const [key,name] of [["anatomy","3D anatomy"],["anatomy-registry","Anatomy registry"],["multiscale","Multiscale"],["imaging","CT imaging"],["combined","CT + 3D"],["experiments","Experiments"],["result","Simulation"],["physiology","Physiology"],["evidence","Evidence"],["workflow","Workflow"]]){
 const btn=make("button","");btn.type="button";btn.textContent=name;btn.onclick=()=>{if(key==="anatomy"&&b.classList.contains("experiment-open")){v.querySelector(".experiment-close")?.click();}open(key);};buttons[key]=btn;bar.append(btn);
}
document.addEventListener("pulmo-open-result",()=>open("result"));
$("mode").addEventListener("change",()=>{advanced.open=!["dynamic_respiration","coupled_respiration","cardiopulmonary"].includes($("mode").value);});
$("parameter-template").addEventListener("click",()=>{advanced.open=true;});
$("physio-draft").addEventListener("click",()=>{if($("parameters").value.trim()){open("experiments");advanced.open=true;}});
evidenceTask.addEventListener("click",e=>{if(e.target instanceof HTMLButtonElement&&e.target.textContent==="Inspect")open("anatomy");});
document.addEventListener("pulmo-open-experiments",()=>open("experiments"));
document.addEventListener("pulmo-open-anatomy",()=>open("anatomy"));
document.addEventListener("pulmo-open-anatomy-registry",()=>open("anatomy-registry"));
document.addEventListener("pulmo-open-ct",()=>open("imaging"));close.onclick=()=>open(b.classList.contains("experiment-open")?"result":"anatomy");
$("toggle-workflow").hidden=true;

$("show-atlas").addEventListener("click",()=>open("anatomy"));
$("show-surface").addEventListener("click",()=>open("anatomy"));
$("open-immersive").addEventListener("click",()=>open("anatomy"));
$("signout").addEventListener("click",()=>{open("anatomy");for(const key of ["cases","inspector"])if(b.classList.contains("layout-"+key))$("toggle-"+key).click();});
let caseName=heading.textContent;
new MutationObserver(()=>{const n=$("case-title").textContent;if(n!==caseName){caseName=n;open("anatomy");}}).observe($("case-title"),{childList:true,subtree:true,characterData:true});
for(const [pane,key] of [[document.querySelector(".navigator"),"cases"],[inspector,"inspector"]]){
 const sizes=make("div","ui-size"), caption=make("span","");caption.textContent="Panel width";sizes.append(caption);
 for(const [id,txt] of [["narrow","−"],["normal","Default"],["wide","+"]]){
  const btn=make("button","");btn.type="button";btn.textContent=txt;btn.setAttribute("aria-label",key+" panel "+id);btn.onclick=()=>{pane.dataset.width=id;requestAnimationFrame(()=>window.dispatchEvent(new Event("resize")));};sizes.append(btn);
 }
 pane.prepend(sizes);
}

/* T01: master chrome can be reclaimed independently; never remount the viewer. */
const master=make("div","ui-master-strip"),toggleTop=make("button",""),full=make("button",""),restore=make("div","ui-canvas-restore"),exit=make("button",""),native=make("button","");
toggleTop.type=full.type=exit.type=native.type="button";toggleTop.textContent="Collapse top";toggleTop.setAttribute("aria-expanded","true");full.textContent="Maximize canvas";full.setAttribute("aria-pressed","false");exit.textContent="Restore workspace";native.textContent="Browser fullscreen";restore.append(exit,native);master.append(toggleTop,full);tools.append(master);v.append(restore);
const resize=()=>requestAnimationFrame(()=>window.dispatchEvent(new Event("resize")));
function setTop(on){b.classList.toggle("ui-top-collapsed",on);toggleTop.textContent=on?"Expand top":"Collapse top";toggleTop.setAttribute("aria-expanded",String(!on));resize();}
function setCanvas(on){b.classList.toggle("ui-canvas-max",on);full.setAttribute("aria-pressed",String(on));if(on){if(!["imaging","combined","result"].includes(b.dataset.uiWorkspace))open("anatomy");requestAnimationFrame(()=>exit.focus({preventScroll:true}));}else{if(document.fullscreenElement===v)document.exitFullscreen().catch(()=>{});full.focus({preventScroll:true});}resize();}
toggleTop.onclick=()=>setTop(!b.classList.contains("ui-top-collapsed"));full.onclick=()=>setCanvas(true);exit.onclick=()=>setCanvas(false);
native.onclick=async()=>{if(document.fullscreenElement===v){await document.exitFullscreen().catch(()=>{});return;}try{await v.requestFullscreen();}catch{native.textContent="Fullscreen unavailable · workspace maximized";}};
document.addEventListener("fullscreenchange",()=>{native.textContent=document.fullscreenElement===v?"Exit browser fullscreen":"Browser fullscreen";resize();});
document.addEventListener("keydown",e=>{if(e.key==="Escape"&&b.classList.contains("ui-canvas-max")&&!document.fullscreenElement&&!document.querySelector("dialog[open]")){e.preventDefault();setCanvas(false);}});
$("signout").addEventListener("click",()=>{setCanvas(false);setTop(false);});
new MutationObserver(()=>{if(!$("signin").hidden){if(b.classList.contains("ui-canvas-max"))setCanvas(false);if(b.classList.contains("ui-top-collapsed"))setTop(false);}}).observe($("signin"),{attributes:true,attributeFilter:["hidden"]});


/* T01C: consolidate the master area without duplicating scientific actions. */
const layoutMenu=make("details","ui-layout-menu"),layoutSummary=make("summary","");layoutSummary.textContent="Layout";const layoutBody=make("div","ui-layout-menu-body");layoutMenu.append(layoutSummary,layoutBody);
layoutBody.append(toggleTop); // Maximize is the single focus control; a result cannot be hidden independently of its active tab.
$("toggle-focus").hidden=true;resultToggle.hidden=true;
tools.prepend($("toggle-cases"),$("toggle-inspector"),layoutMenu); // direct recovery remains accessible after top collapse
const caseStrip=make("div","ui-case-strip"),actionMenu=make("details","ui-action-menu"),actionSummary=make("summary",""),actionBody=make("div","ui-action-menu-body");actionSummary.textContent="Open anatomy";actionMenu.append(actionSummary,actionBody);
const viewTools=v.querySelector(".case-view-tools");for(const id of ["show-atlas","show-surface","open-immersive"])actionBody.append($(id));viewTools.hidden=true;caseStrip.append(heading,actionMenu,tools);v.insertBefore(caseStrip,status);
const main=document.querySelector("main");main.prepend(caseStrip);
for(const button of actionBody.querySelectorAll("button"))button.addEventListener("click",()=>{actionMenu.open=false;});for(const button of layoutBody.querySelectorAll("button"))button.addEventListener("click",()=>{layoutMenu.open=false;});
const layoutDismiss=e=>{if(!layoutMenu.contains(e.target))layoutMenu.open=false;if(!actionMenu.contains(e.target))actionMenu.open=false;};document.addEventListener("pointerdown",layoutDismiss);
// Responsive panel manager. A single grid owns every dock; compact views replace, rather than cover, the stage.
const panelNodes={cases:navigator,inspector};
const panelBounds={cases:[180,224,340],inspector:[240,320,440]};
const panelWidth={};
const getWidth=k=>{try{return Number(localStorage.getItem("pulmo.ui15.width."+k))||panelBounds[k][1];}catch{return panelBounds[k][1];}};
const updateWidth=(k,n,save=true)=>{
 const [lo,def,hi]=panelBounds[k];n=Math.max(lo,Math.min(hi,Math.round(n)||def));
 panelWidth[k]=n;main.style.setProperty("--dock-"+k,n+"px");
 const separator=$("resize-"+k);if(separator)separator.setAttribute("aria-valuenow",String(n));
 if(save)try{localStorage.setItem("pulmo.ui15.width."+k,String(n));}catch{}
 resize();
};
const isOpen=k=>!b.classList.contains("layout-"+k);
function choosePanel(k){lastPanel=k;if(compact.matches){const other=k==="cases"?"inspector":"cases";setPanel(other,false);}}
for(const k of ["cases","inspector"]){
 const pane=panelNodes[k],toggle=$("toggle-"+k),head=pane.querySelector(".pane-head"),closePanel=make("button","ui-panel-close"),actions=make("div","ui-panel-actions");
 pane.id="dock-"+k;toggle.setAttribute("aria-controls",pane.id);head.querySelector("h2").textContent=k==="cases"?"Cases":"Case details";
 closePanel.type="button";closePanel.textContent="×";closePanel.setAttribute("aria-label","Close "+(k==="cases"?"case list":"case details"));closePanel.title=closePanel.getAttribute("aria-label");
 closePanel.onclick=()=>{setPanel(k,false);toggle.focus({preventScroll:true});};
 if(k==="cases")actions.append($("refresh"));actions.append(closePanel);head.append(actions);
 const sizes=pane.querySelector(".ui-size");sizes.remove();
 toggle.addEventListener("click",()=>{if(!isOpen(k))choosePanel(k);},true);
 const sep=make("div","ui-resize-handle ui-resize-"+k);sep.id="resize-"+k;sep.tabIndex=0;sep.setAttribute("role","separator");sep.setAttribute("aria-orientation","vertical");sep.setAttribute("aria-label","Resize "+(k==="cases"?"case list":"case details"));sep.setAttribute("aria-controls",pane.id);
 sep.setAttribute("aria-valuemin",String(panelBounds[k][0]));sep.setAttribute("aria-valuemax",String(panelBounds[k][2]));main.append(sep);updateWidth(k,getWidth(k),false);
 let drag=null;const direction=k==="cases"?1:-1;
 sep.addEventListener("pointerdown",e=>{if(e.button!==0)return;e.preventDefault();drag={x:e.clientX,width:panelWidth[k]};sep.setPointerCapture(e.pointerId);b.classList.add("ui-resizing");});
 sep.addEventListener("pointermove",e=>{if(drag)updateWidth(k,drag.width+(e.clientX-drag.x)*direction,false);});
 const end=()=>{if(drag){drag=null;updateWidth(k,panelWidth[k]);b.classList.remove("ui-resizing");}};
 for(const ev of ["pointerup","pointercancel","lostpointercapture"])sep.addEventListener(ev,end);
 sep.addEventListener("dblclick",()=>updateWidth(k,panelBounds[k][1]));
 sep.addEventListener("keydown",e=>{let n=panelWidth[k];if(e.key==="ArrowLeft")n-=16*direction;else if(e.key==="ArrowRight")n+=16*direction;else if(e.key==="Home")n=panelBounds[k][0];else if(e.key==="End")n=panelBounds[k][2];else return;e.preventDefault();updateWidth(k,n);});
}
function syncResponsive(){
 if(!$("signin").hidden){if(b.classList.contains("ui-compact-panel"))b.classList.remove("ui-compact-panel");v.inert=false;v.removeAttribute("aria-hidden");return;}
 if(compact.matches&&isOpen("cases")&&isOpen("inspector"))setPanel(lastPanel==="cases"?"inspector":"cases",false);
 const active=single.matches&&!b.classList.contains("ui-canvas-max")&&(isOpen("cases")||isOpen("inspector"));if(b.classList.contains("ui-compact-panel")!==active)b.classList.toggle("ui-compact-panel",active);
 v.inert=b.classList.contains("ui-compact-panel");v.setAttribute("aria-hidden",String(v.inert));
 resize();
}
compact.addEventListener("change",syncResponsive);single.addEventListener("change",syncResponsive);
navigator.addEventListener("click",e=>{if(single.matches&&e.target.closest(".record")){setPanel("cases",false);requestAnimationFrame(()=>buttons.anatomy.focus({preventScroll:true}));}});
const resetLayout=make("button","");resetLayout.type="button";resetLayout.textContent="Reset layout";resetLayout.onclick=()=>{panelPreferences.clear();try{localStorage.removeItem("pulmo.ui16.motionShare");}catch{}document.dispatchEvent(new Event("pulmo-reset-motion-layout"));setTop(false);setCanvas(false);setPanel("cases",!compact.matches&&mode==="anatomy");setPanel("inspector",false);for(const k of ["cases","inspector"])updateWidth(k,panelBounds[k][1]);layoutMenu.open=false;};layoutBody.append(resetLayout);
// A context-aware command reference, using the existing controls rather than duplicate scientific actions.
const shortcutDialog=make("dialog","ui-shortcut-dialog"),shortcutTitle=make("h2",""),shortcutList=make("dl","ui-shortcut-list"),shortcutClose=make("button","");
shortcutTitle.id="shortcut-dialog-title";shortcutTitle.textContent="Keyboard shortcuts";shortcutDialog.setAttribute("aria-labelledby",shortcutTitle.id);shortcutClose.type="button";shortcutClose.textContent="Close";shortcutClose.onclick=()=>shortcutDialog.close();shortcutDialog.append(shortcutTitle,shortcutList,shortcutClose);b.append(shortcutDialog);
const shortcutButton=make("button","");shortcutButton.type="button";shortcutButton.textContent="Keyboard shortcuts";shortcutButton.setAttribute("aria-keyshortcuts","?");layoutBody.append(shortcutButton);
const sharedShortcuts=[["[","Toggle cases"],["]","Toggle case details"],["F","Maximize / restore visual workspace"],["?","Keyboard shortcuts"],["Esc","Close an open panel or restore workspace"]];
const motionShortcuts=[["K / Space","Play or pause"],["J / L","Previous / next frame"],["R","Reset 3D camera"],["+ / −","Zoom 3D view"]];
const atlasShortcuts=[["R","Reset atlas camera (focus canvas first)"],["+ / −","Zoom atlas (focus canvas first)"]];
function showShortcuts(){if(shortcutDialog.open)return;layoutMenu.open=false;actionMenu.open=false;shortcutList.replaceChildren();const items=[...sharedShortcuts,...(mode==="result"&&v.querySelector(".dynamic-respiration")?motionShortcuts:mode==="anatomy"||mode==="combined"?atlasShortcuts:[])];for(const [key,desc] of items){const dt=make("dt",""),kbd=make("kbd",""),dd=make("dd","");kbd.textContent=key;dt.append(kbd);dd.textContent=desc;shortcutList.append(dt,dd);}shortcutDialog.showModal();}
shortcutButton.onclick=showShortcuts;
shortcutDialog.addEventListener("close",()=>{if(!b.classList.contains("ui-canvas-max"))layoutSummary.focus({preventScroll:true});else exit.focus({preventScroll:true});});
$("toggle-cases").setAttribute("aria-keyshortcuts","[");$("toggle-inspector").setAttribute("aria-keyshortcuts","]");full.setAttribute("aria-keyshortcuts","F");exit.setAttribute("aria-keyshortcuts","F");
document.addEventListener("keydown",e=>{
 if(e.defaultPrevented||e.isComposing||e.altKey||e.ctrlKey||e.metaKey||e.repeat||!$("signin").hidden||shortcutDialog.open||!(e.target instanceof Element)||e.target.closest("input,textarea,select,[contenteditable],[role=separator]"))return;
 const key=e.key.toLowerCase(),max=b.classList.contains("ui-canvas-max");
 if(key==="?"){showShortcuts();}
 else if(key==="f"&&(max||(["anatomy","imaging","combined","result"].includes(mode)&&full.getClientRects().length))){setCanvas(!max);}
 else if(!max&&(key==="["||key==="]")){$("toggle-"+(key==="["?"cases":"inspector")).click();}
 else return;e.preventDefault();
});
document.addEventListener("keydown",e=>{
 if(e.key!=="Escape"||e.defaultPrevented||!$("signin").hidden||b.classList.contains("ui-canvas-max")||shortcutDialog.open)return;
 const menus=[layoutMenu,actionMenu,...v.querySelectorAll(".atlas-toolbar-overlay,.atlas-report")].filter(x=>x.open);
 if(menus.length){menus.at(-1).open=false;e.preventDefault();return;}
 // Escape closes a dock only when focus is inside it, or it occupies the compact workspace.
 const k=[lastPanel,lastPanel==="cases"?"inspector":"cases"].find(k=>isOpen(k)&&(single.matches||panelNodes[k].contains(document.activeElement)));
 if(k){setPanel(k,false);$("toggle-"+k).focus({preventScroll:true});e.preventDefault();}
});
document.addEventListener("toggle",e=>{
 const target=e.target;if(!(target instanceof HTMLDetailsElement)||!target.open)return;
 if(target===layoutMenu)actionMenu.open=false;else if(target===actionMenu)layoutMenu.open=false;
 if(target.matches(".atlas-toolbar-overlay,.atlas-report"))for(const peer of v.querySelectorAll(".atlas-toolbar-overlay,.atlas-report"))if(peer!==target)peer.open=false;
},true);
for(const section of sections.slice(0,-1)){const h=section.querySelector("h3");if(!h)continue;const content=make("div","ui-inspector-content"),toggle=make("button","ui-inspector-toggle");toggle.type="button";toggle.textContent=h.textContent;toggle.setAttribute("aria-expanded",String(section.dataset.uiGroup==="volume"));content.hidden=section.dataset.uiGroup!=="volume";for(const child of [...section.childNodes])if(child!==h)content.append(child);h.replaceChildren(toggle);section.append(content);toggle.onclick=()=>{content.hidden=!content.hidden;toggle.setAttribute("aria-expanded",String(!content.hidden));};}
const panelObserver=new MutationObserver(()=>{for(const key of ["cases","inspector"]){const node=$("toggle-"+key),hidden=b.classList.contains("layout-"+key);node.textContent=key==="cases"?"Cases":"Case details";node.setAttribute("aria-expanded",String(!hidden));node.setAttribute("title",(hidden?"Show ":"Hide ")+(key==="cases"?"case list":"case details"));}syncResponsive();if(buttons.result){buttons.result.hidden=!b.classList.contains("experiment-open");if(mode==="result"&&buttons.result.hidden)open("anatomy");}});panelObserver.observe(b,{attributes:true,attributeFilter:["class"]});
let lastSigned=$("signin").hidden;const signInObserver=new MutationObserver(()=>{const signed=$("signin").hidden;if(signed===lastSigned)return;lastSigned=signed;uploadDetails.hidden=!signed;if(!$("signin").hidden){setPanel("cases",true);setPanel("inspector",true);open("anatomy");}else{setPanel("cases",true);setPanel("inspector",false);}syncResponsive();});signInObserver.observe($("signin"),{attributes:true,attributeFilter:["hidden"]});
b.classList.add("ui-docked","ui-workspace-v2");open("anatomy");uploadDetails.hidden=!$("signin").hidden;if($("signin").hidden)setPanel("inspector",false);syncResponsive();
})();
