(function(){
"use strict";
const $=id=>document.getElementById(id),client=PulmoHostedClient.create();
const surface=PulmoHostedSurface.create($("surface"),$("surface-caption"));
let caps=null,rows=[],selected=null,record=null,assets=[],jobs=[],busy=false,epoch=0,refreshing=false,graph=null,flow=null,yaw=.55,pitch=.2,drag=null;
const el=(tag,text,cls)=>{const n=document.createElement(tag);if(text!==undefined)n.textContent=String(text);if(cls)n.className=cls;return n;};
const status=t=>{$("notice").textContent=t;};
const uuid=/^[0-9a-f-]{36}$/;
function controls(){
 const signed=client.valid(),wf=record?.workflow;
 $("inspect-ct").disabled=!signed||busy||!wf?.normalized?.sha256;
 $("show-surface").disabled=!signed||busy||!assets.some(a=>a.name==="airway-surface/airway.glb");
 $("reconstruction-status").textContent=wf?.state==="ANATOMY_RUNNING"?(wf.progress_stage==="GEOMETRY"?"Reconstructing geometry":"CPU airway inference running"):wf?.state==="ANATOMY_FAILED"?"Reconstruction failed · "+(wf.reason||"Unknown reason"):wf?.state==="ANATOMY_WAITING_STORAGE"?"Waiting for workspace capacity":wf?.state==="ANATOMY_QUEUED"?"Reconstruction queued":wf?.state==="ANATOMY_REVIEW_PENDING"?"Derived anatomy ready for review":wf?.normalized?"Normalized volume ready · "+(caps?.anatomy_configured?"Reconstruction available":"Reconstruction unavailable"):"Awaiting normalized input";
 $("signin").hidden=signed;$("signout").hidden=!signed;$("refresh").disabled=!signed||busy;$("upload-panel").hidden=!signed;
 $("login").disabled=!client.configured||!caps?.ready||!caps?.research_intake_configured||busy;
 $("login").title=$("login").disabled?"Waiting for research access and runtime readiness":"Sign in to your research account";
 $("upload").disabled=!signed||busy||!caps?.research_intake_configured||!$("source").files.length||!$("research").checked;
 $("anatomy").disabled=!signed||busy||!caps?.anatomy_configured||wf?.state!=="NORMALIZED_REVIEW_PENDING"||!$("anatomy-review").checked;
 $("run").disabled=!signed||busy||!caps?.physiology_configured||!$("parent").value||!$("experiment-review").checked||!$("parameters").value.trim();
 $("connection").textContent=signed?"CONNECTED":caps?.ready?"RUNTIME READY":caps?"SERVICE REACHABLE":"OFFLINE";
}
function resetView(){surface.clear();$("surface-pane").hidden=true;$("graph-pane").hidden=false;$("ct-overview").replaceChildren();$("ct-overview").hidden=true;graph=null;flow=null;$("result").replaceChildren();draw();}
function clearCase(){selected=null;record=null;assets=[];jobs=[];resetView();$("anatomy-review").checked=false;$("experiment-review").checked=false;$("parameters").value="";render();}
function reset(){epoch++;busy=false;refreshing=false;client.clear();rows=[];$("source").value="";$("password").value="";$("research").checked=false;$("hu").checked=false;clearCase();renderList();}
async function action(fn){
 if(busy)return;busy=true;const token=epoch;controls();
 try{await fn(token);}
 catch(e){if(token===epoch){if(!client.valid()&&!$("signin").hidden)status("Sign-in or service request failed.");else if(!client.valid()){reset();status("Session ended. Sign in again.");}else status(e.message||"Request failed.");}}
 finally{if(token===epoch){busy=false;controls();}}
}
function renderList(){
 const list=$("case-list");list.replaceChildren();
 for(const r of rows){if(!uuid.test(r.case_id))continue;const b=el("button",undefined,"record");b.type="button";b.setAttribute("aria-pressed",String(selected===r.case_id));b.append(el("strong","Case "+r.case_id.slice(0,8)),el("span",(r.workflow?.state||r.state||"").replaceAll("_"," ")));b.addEventListener("click",()=>{if(busy)return;epoch++;epoch++;busy=false;refreshing=false;clearCase();selected=r.case_id;record=r;renderList();render();refresh();});list.append(b);}
}
function stages(state){
 const n=state==="ANATOMY_REVIEW_PENDING"?3:state?.startsWith("ANATOMY_")?2:state==="NORMALIZED_REVIEW_PENDING"?1:state==="NORMALIZING"?1:0;
 $("stages").replaceChildren(...["Receipt","Normalization","Reconstruction","Geometry","Experiments"].map((s,i)=>{const d=el("div",s,"stage");d.dataset.active=String(i<=n||(i===4&&jobs.some(j=>j.state==="RESULT_REVIEW_PENDING")));return d;}));
}
function parentOptions(){
 const previous=$("parent").value,mode=$("mode").value;
 const list=assets.filter(a=>mode==="steady_airway"?a.name==="branches/branch-analysis.json":mode==="fluid_fem"?a.name==="domain/domain.json"&&record?.workflow?.anatomy?.domain?.volume_mesh===true:a.name==="flow-experiment.json"&&a.group!=="anatomy");
 $("parent").replaceChildren(el("option","Select verified parent"));$("parent").firstChild.value="";
 for(const a of list){const op=el("option",a.name+(a.group==="anatomy"?"":" · "+a.group.slice(0,8)));op.value=a.asset_id;$("parent").append(op);}
 if(list.some(a=>a.asset_id===previous))$("parent").value=previous;
 $("parameter-hint").textContent=mode==="steady_airway"?"selected_branch_ids, viscosity_Pa_s, density_kg_m3, max_gap_mm, pressures_Pa, injections_m3_s, operator_selection_attested":mode==="transient_airway"?"times_s, pressure_waveforms_Pa, compliances_m3_Pa, initial_pressures_Pa, quadratic_losses_Pa_s2_m6, injection_waveforms_m3_s, operator_parameters_attested":"mesh_asset, mesh_sha256, patches, viscosity_Pa_s, density_kg_m3, operator_boundary_attested; optional flow_model";
}
function render(){
 const wf=record?.workflow;
 $("case-title").textContent=selected?"Case "+selected.slice(0,8):"No active case";$("case-state").textContent=wf?.state||"—";stages(wf?.state);
 const volume=$("volume");volume.replaceChildren();
 if(wf?.normalized)for(const [k,v] of [["Dimensions",wf.normalized.shape?.join(" × ")],["Spacing (mm)",wf.normalized.spacing_mm?.map(x=>Number(x).toFixed(3)).join(" × ")],["Intensity range (HU)",wf.normalized.intensity_range?.join(" … ")],["SHA-256",wf.normalized.sha256]]){volume.append(el("dt",k),el("dd",v||"—"));}
 $("assets").replaceChildren();
 for(const a of assets){const r=el("div",undefined,"asset-row"),label=el("span",a.name);label.title=a.sha256;r.append(label);
  if(a.name.endsWith("branch-graph.json")||a.name==="steady-flow.json"||a.name.endsWith("quality.json")||a.name.endsWith("experiment.json")||a.name==="geometry.json"){const b=el("button","Inspect");b.addEventListener("click",()=>action(async run=>{const data=JSON.parse(new TextDecoder().decode(await client.asset(selected,a)));if(run!==epoch)return;inspect(a,data);}));r.append(b);}
  const b=el("button","Save");b.addEventListener("click",()=>action(async run=>{const bytes=await client.asset(selected,a);if(run!==epoch)return;const url=URL.createObjectURL(new Blob([bytes],{type:"application/octet-stream"})),link=el("a");link.href=url;link.download=a.name.split("/").pop();link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}));r.append(b);$("assets").append(r);
 }
 $("jobs").replaceChildren(...jobs.map(j=>el("div",(j.mode||"Experiment")+" · "+j.state+" · "+j.experiment_id.slice(0,8),"job")));parentOptions();controls();
}
async function refresh(){
 if(!client.valid()||refreshing)return;refreshing=true;const run=epoch,id=selected;
 try{
  const list=await client.list();if(run!==epoch)return;rows=list.cases||[];renderList();
  if(id){const next=await client.case(id);if(run!==epoch)return;record=next;
   if(next.workflow?.state==="ANATOMY_REVIEW_PENDING"){
    const [a,j]=await Promise.all([client.assets(id),client.jobs(id)]);if(run!==epoch)return;assets=a.assets||[];jobs=j.experiments||[];
   }else{assets=[];jobs=[];}
   render();
  }
 }catch(e){if(run===epoch){if(!client.valid()){reset();status("Session ended. Sign in again.");}else status("Case refresh unavailable: "+e.message);}}
 finally{if(run===epoch)refreshing=false;}
}
function inspect(asset,data){
 const host=$("result");host.replaceChildren();
 if(asset.name.endsWith("branch-graph.json")){
  if(data.schema!=="pulmo.anatomical-branch-graph/1"||!Array.isArray(data.nodes_ras_mm)||data.nodes_ras_mm.length>100000||!data.nodes_ras_mm.every(p=>Array.isArray(p)&&p.length===3&&p.every(Number.isFinite))||!Array.isArray(data.branches)||!Array.isArray(data.edges)||data.edges.length>300000||!data.edges.every(e=>Array.isArray(e)&&e.length===2&&e.every(i=>Number.isInteger(i)&&i>=0&&i<data.nodes_ras_mm.length)))throw Error("Invalid branch graph");
  $("surface-pane").hidden=true;$("graph-pane").hidden=false;graph=data;draw();host.append(el("p","Verified graph · "+data.nodes_ras_mm.length+" nodes · "+data.branches.length+" branches. Drag to rotate."));return;
 }
 if(asset.name==="steady-flow.json"){
  if(data.schema!=="pulmo.steady-network/1"||!Array.isArray(data.edges)||data.edges.length>100000)throw Error("Invalid flow result");
  flow=data;draw();
  const t=el("table"),head=el("tr");for(const s of ["Branch","Flow (L/min)","ΔP (Pa)","Resistance (Pa·s/m³)"])head.append(el("th",s));t.append(head);
  for(const e of data.edges.slice(0,500)){const tr=el("tr");for(const v of [e.id,Number(e.flow_m3_s*60000).toPrecision(4),Number(e.pressure_drop_Pa).toPrecision(4),Number(e.resistance_Pa_s_m3).toPrecision(4)])tr.append(el("td",v));t.append(tr);}host.append(el("p","Steady network · "+data.edges.length+" branches · research review pending"),t);return;
 }
 const pre=el("pre",JSON.stringify(data,null,2).slice(0,25000));host.append(pre);
}
function draw(){
 const c=$("graph"),ctx=c.getContext("2d");ctx.clearRect(0,0,c.width,c.height);$("empty-view").hidden=!!graph;if(!graph||!graph.nodes_ras_mm.length)return;
 const points=graph.nodes_ras_mm,lo=[Infinity,Infinity,Infinity],hi=[-Infinity,-Infinity,-Infinity];
 for(const p of points)for(let i=0;i<3;i++){lo[i]=Math.min(lo[i],p[i]);hi[i]=Math.max(hi[i],p[i]);}
 const center=lo.map((v,i)=>(v+hi[i])/2),scale=Math.min(c.width,c.height)*.78/Math.max(1,...hi.map((v,i)=>v-lo[i]));
 const projected=points.map(p=>{let [x,y,z]=p.map((v,i)=>v-center[i]);let X=x*Math.cos(yaw)-y*Math.sin(yaw),Y=x*Math.sin(yaw)+y*Math.cos(yaw);return [c.width/2+X*scale,c.height/2-(z*Math.cos(pitch)-Y*Math.sin(pitch))*scale];});
 ctx.strokeStyle="#a6b8c5";ctx.lineWidth=1.5;ctx.beginPath();for(const e of graph.edges){const p=projected[e[0]],q=projected[e[1]];ctx.moveTo(...p);ctx.lineTo(...q);}ctx.stroke();
 // A flow result is displayed in the table; do not paint an unrelated graph.
}
$("graph").addEventListener("pointerdown",e=>{if(!graph)return;drag=[e.clientX,e.clientY];$("graph").setPointerCapture(e.pointerId);});
$("graph").addEventListener("pointermove",e=>{if(!drag)return;yaw+=(e.clientX-drag[0])*.009;pitch=Math.max(-1.5,Math.min(1.5,pitch+(e.clientY-drag[1])*.009));drag=[e.clientX,e.clientY];draw();});
for(const ev of ["pointerup","pointercancel","lostpointercapture"])$("graph").addEventListener(ev,()=>drag=null);
$("signin").addEventListener("submit",e=>{e.preventDefault();if(!caps?.ready||!caps?.research_intake_configured)return;action(async()=>{const password=$("password").value;$("password").value="";await client.signIn($("email").value.trim(),password);await client.list();status("Research account authorized. Select or create an approved research case.");await refresh();});});
$("signout").addEventListener("click",()=>{const done=client.signOut();reset();status("Signed out locally.");done.catch(()=>{});});
$("refresh").addEventListener("click",()=>{checkConnection();refresh();});
$("show-surface").addEventListener("click",()=>action(async run=>{
 const a=assets.find(a=>a.name==="airway-surface/airway.glb"&&a.group==="anatomy");if(!a)throw Error("Verified surface unavailable");
 status("Loading verified anatomical surface…");
 const bytes=await client.asset(selected,a);if(run!==epoch)return;
 $("surface-pane").hidden=false;$("graph-pane").hidden=true;
 try{const m=surface.load(bytes);$("result").replaceChildren(el("p","Source-derived airway surface · "+m.vertices.toLocaleString()+" vertices · "+m.triangles.toLocaleString()+" triangles"));status("Drag to orbit; scroll or use zoom controls.");}
 catch(e){$("surface-pane").hidden=true;$("graph-pane").hidden=false;throw e;}
}));
$("surface-home").addEventListener("click",surface.home);
$("surface-in").addEventListener("click",()=>surface.scale(1.2));
$("surface-out").addEventListener("click",()=>surface.scale(1/1.2));
$("inspect-ct").addEventListener("click",()=>action(async run=>{
 const digest=record?.workflow?.normalized?.sha256;
 const data=await client.preview(selected,digest);
 if(run!==epoch)return;
 if(data.schema!=="pulmo.ct-preview/1"||data.normalized_sha256!==digest||!Array.isArray(data.planes)||data.planes.length!==3)throw Error("Invalid CT overview");
 const host=$("ct-overview"),panels=[];
 for(const p of data.planes){
  if(!Number.isInteger(p.axis)||p.axis<0||p.axis>2||!Number.isInteger(p.index)||typeof p.png_base64!=="string"||p.png_base64.length>6*1024*1024||!Array.isArray(p.shape)||p.shape.length!==2||!p.shape.every(x=>Number.isInteger(x)&&x>0&&x<=2048)||!Array.isArray(p.spacing_mm)||p.spacing_mm.length!==2||!p.spacing_mm.every(x=>Number.isFinite(x)&&x>0))throw Error("Invalid CT plane");
  const bytes=Uint8Array.from(atob(p.png_base64),c=>c.charCodeAt(0));
  const image=el("img");image.alt="Normalized native voxel plane "+p.axis;
  const url=URL.createObjectURL(new Blob([bytes],{type:"image/png"}));
  image.onload=image.onerror=()=>URL.revokeObjectURL(url);image.src=url;
  const panel=el("figure");panel.append(image,el("figcaption","Axis "+["I","J","K"][p.axis]+" · slice "+p.index+" · "+p.shape.join(" × ")));panels.push(panel);
 }
 host.replaceChildren(el("h3","Normalized CT · native voxel planes · lung window"),...panels);host.hidden=false;
 status("Source-verified CT overview loaded. Native voxel planes; not anatomical orientation labels.");
}));
$("upload").addEventListener("click",()=>action(async run=>{status("Transferring original CT…");const r=await client.upload($("source").files[0],$("research").checked,$("hu").checked,caps.research_intake_max_bytes);if(run!==epoch)return;refreshing=false;clearCase();selected=r.case_id;record=r;$("source").value="";$("research").checked=false;$("hu").checked=false;status("Case received; workflow state will update automatically.");await refresh();}));
$("anatomy").addEventListener("click",()=>action(async run=>{await client.anatomy(selected,record.workflow.normalized.sha256);if(run!==epoch)return;$("anatomy-review").checked=false;status("Reconstruction request queued.");await refresh();}));
$("run").addEventListener("click",()=>action(async run=>{const a=assets.find(x=>x.asset_id===$("parent").value),mode=$("mode").value;if(!a)throw Error("Verified parent required");const parameters=JSON.parse($("parameters").value);await client.experiment(selected,{mode,parent_experiment_id:mode==="transient_airway"?a.group:null,parent_sha256:a.sha256,parameters,review_attested:$("experiment-review").checked});if(run!==epoch)return;$("experiment-review").checked=false;status("Experiment queued.");await refresh();}));
$("mode").addEventListener("change",()=>{parentOptions();$("parameters").value="";$("experiment-review").checked=false;controls();});
for(const id of ["source","research","hu","anatomy-review","experiment-review","parameters","parent"])$(id).addEventListener("input",controls);
setInterval(()=>{if(!client.valid()&&!$("signout").hidden){reset();status("Session expired. Sign in again.");}else if(client.valid()&&!busy&&!document.hidden)refresh();},6000);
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
$("retry-connection").addEventListener("click",checkConnection);
if(client.configured){checkConnection();setInterval(()=>{if(!document.hidden)checkConnection();},10000);}
else{status("Hosted processing is not connected. The existing Railway endpoint and private storage must be verified before sign-in or upload. Local anatomy remains available.");controls();}
})();
