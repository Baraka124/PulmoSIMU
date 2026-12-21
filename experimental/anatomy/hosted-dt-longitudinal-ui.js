(function(){"use strict";
const D=PulmoDTLongitudinal,C=PulmoDTCalibration,$=s=>document.getElementById(s),fmt=(v,d=3)=>v==null?"—":Number(v).toFixed(d),clone=v=>JSON.parse(JSON.stringify(v));
let input=null,truth=[],journal=null,selection=0,worker=null,serial=0,pending=null;
const status=(message,error=false)=>{$("dl-status").textContent=message;$("dl-status").classList.toggle("dt-error",error);};
const names={BASELINE:"Baseline calibrated",UPDATED:"Updated",UPDATED_PARTIAL_INFORMATION:"Partial information",REJECTED_INNOVATION:"Rejected · innovation",REJECTED_LOCAL_UPDATE:"Rejected · local update"};
const obsName=k=>C.OBS.find(o=>o.key===k)?.label??k;
function populated(id,values){const select=$(id);values.forEach(x=>{const o=document.createElement("option");o.value=x.key;o.textContent=x.label;select.append(o);});}
populated("dl-parameter",C.SPECS);populated("dl-output",C.OBS);
function table(id,head,rows){const t=$(id),h=document.createElement("thead"),tr=document.createElement("tr");head.forEach(v=>{const e=document.createElement("th");e.scope="col";e.textContent=v;tr.append(e);});h.append(tr);const b=document.createElement("tbody");rows.forEach(row=>{const r=document.createElement("tr");row.forEach(v=>{const e=document.createElement("td");e.textContent=v;r.append(e);});b.append(r);});t.replaceChildren(h,b);}
function config(){return D.process({sd_per_sqrt_day:[0,1,2].map(i=>$("dl-q"+i).valueAsNumber),innovation_gate:$("dl-gate").valueAsNumber});}
function setConfig(p){p.sd_per_sqrt_day.forEach((v,i)=>{$("dl-q"+i).value=v;});$("dl-gate").value=p.innovation_gate;}
function currentInput(){return D.validateReplay({...clone(input),process:journal?journal.process:config()});}
function canReplace(){return !journal||confirm("Start a new trajectory? Existing versions are not saved automatically. Export the version journal first if you need it.");}
function reset(d,source){input=d.input;truth=d.truth??[];journal=null;pending=null;selection=0;setConfig(input.process);$("dl-source").textContent=source;$("dl-packet-name").textContent="No packet selected.";render();}
function controls(){const busy=!!worker,n=journal?.entries.length??0,total=input?.events.length??0;
 for(const id of ["dl-generate","dl-import","dl-noise"])$(id).disabled=busy;
 for(const id of ["dl-q0","dl-q1","dl-q2","dl-gate"])$(id).disabled=busy||!!journal;
 $("dl-start").disabled=busy||!input||!!journal;
 $("dl-next").disabled=busy||!journal||n>=total;
 $("dl-run").disabled=busy||!input||n>=total;
 $("dl-run").textContent=journal?"Run remaining visits":"Run all visits";
 $("dl-cancel").disabled=!busy;
 $("dl-export-input").disabled=busy||!input;
 $("dl-export-journal").disabled=busy||!journal;
 $("dl-packet").disabled=busy||!journal||n>=20||n<total;
 $("dl-day").disabled=busy||!pending;
 $("dl-append").disabled=busy||!journal||!pending||n>=20||n<total;
}
function run(type,data,onSuccess){if(worker)return;const id=++serial;try{worker=new Worker("./anatomy/hosted-dt-longitudinal-worker.js?v=QA0204");}catch(e){status(e.message,true);return;}
 const w=worker,finish=()=>{w.terminate();if(worker===w)worker=null;controls();};
 w.onmessage=({data:m})=>{if(m.id!==id||worker!==w)return;if(m.progress){const p=m.progress;status((p.event?"Visit "+p.event+" / "+p.total+" · ":"")+p.stage+(p.evaluations?" · "+p.evaluations+" forward evaluations":""));return;}finish();if(m.error){status(m.error,true);return;}try{onSuccess(m.result);}catch(e){status(e.message,true);}};
 w.onerror=e=>{if(worker!==w)return;finish();status("Worker operation failed: "+e.message,true);};
 controls();status("Starting research operation…");w.postMessage({id,type,...data});
}
function accept(j){journal=j;selection=j.entries.length-1;render();status("Verified trajectory · "+j.entries.length+" version"+(j.entries.length===1?"":"s")+" · "+names[j.entries.at(-1).status]);}
function generate(){if(!canReplace())return;run("demo",{noise:$("dl-noise").checked},d=>{reset(d,"Five synthetic visits · days 0–56");status("Synthetic visits ready · initialize baseline or run all visits.");});}
function safe(f){try{f();}catch(e){status(e.message,true);}}
$("dl-generate").onclick=generate;
$("dl-start").onclick=()=>safe(()=>{const r=currentInput();run("start",{packet:r.events[0].packet,process:r.process},accept);});
$("dl-next").onclick=()=>safe(()=>{const e=input.events[journal.entries.length];run("append",{journal,packet:e.packet,day:e.day},accept);});
$("dl-run").onclick=()=>safe(()=>{const r=currentInput();run(journal?"continue":"replay",{input:r,journal},accept);});
$("dl-cancel").onclick=()=>{if(!worker)return;worker.terminate();worker=null;++serial;controls();status("Operation cancelled · existing verified versions preserved.");};
async function readFile(el,max){const file=el.files[0];el.value="";if(!file)return null;if(file.size>max)throw Error("Research JSON exceeds the allowed size.");return {data:JSON.parse(await file.text()),name:file.name};}
$("dl-import").onchange=async()=>{try{const f=await readFile($("dl-import"),262144);if(!f||worker)return;const r=D.validateReplay(f.data);if(!canReplace())return;reset({input:r},"Imported research replay · "+r.events.length+" visits");status("Replay input verified structurally · compute versions to inspect results.");}catch(e){status(e.message,true);}};
$("dl-packet").onchange=async()=>{try{pending=null;const f=await readFile($("dl-packet"),32768);if(!f)return;pending=C.validatePacket(f.data);$("dl-packet-name").textContent="Research packet validated; choose a later day.";$("dl-day").value=Math.min(3650,journal.entries.at(-1).day+14);status("Observation packet ready for explicit append.");}catch(e){$("dl-packet-name").textContent="No valid packet selected.";status(e.message,true);}finally{controls();}};
$("dl-append").onclick=()=>safe(()=>{const day=$("dl-day").valueAsNumber,packet=pending;const next=D.validateReplay({...D.replayInput(journal),events:[...D.replayInput(journal).events,{day,packet}]});run("append",{journal,packet,day},j=>{input=next;pending=null;$("dl-packet-name").textContent="No packet selected.";accept(j);});});
function download(name,value){const a=document.createElement("a");const url=URL.createObjectURL(new Blob([JSON.stringify(value,null,2)],{type:"application/json"}));a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),2000);}
$("dl-export-input").onclick=()=>safe(()=>download("pulmosimu-dt-longitudinal-replay.json",currentInput()));
$("dl-export-journal").onclick=()=>safe(()=>download("pulmosimu-dt-longitudinal-journal.json",journal));
function timeline(){const box=$("dl-timeline");box.replaceChildren();if(!input)return;input.events.forEach((e,i)=>{const entry=journal?.entries[i],b=document.createElement("button"),title=document.createElement("strong"),small=document.createElement("small");b.type="button";b.setAttribute("aria-pressed",String(i===selection));title.textContent="Day "+e.day;small.textContent=entry?names[entry.status]:"Pending · "+e.packet.observations.filter(o=>o.role==="fit").length+" fit";if(entry?.status.startsWith("REJECTED"))b.classList.add("dl-warning");b.append(title,small);b.onclick=()=>{selection=i;render();};box.append(b);});}
function metrics(e){const data=[["Local measurement rank",e.information.observation_rank+" / 3"],["Practical rank",e.information.practical_rank+" / 3"],["Fit / withheld",e.information.fit_count+" / "+e.information.holdout_count],["Innovation RMS",fmt(e.information.normalized_innovation_RMS,2)],["Forward evaluations",e.optimization.evaluations]];const box=$("dl-metrics");box.replaceChildren();data.forEach(([label,value])=>{const d=document.createElement("div"),s=document.createElement("small"),b=document.createElement("strong");d.className="dt-metric";s.textContent=label;b.textContent=value;d.append(s,b);box.append(d);});}
function render(){controls();timeline();const n=journal?.entries.length??0;$("dl-count").textContent=n+" / "+(input?.events.length??0)+" versions";const visit=input?.events[selection],e=journal?.entries[selection];$("dl-result").hidden=!e;if(!visit){$("dl-visit-note").textContent="";return;}$("dl-visit-note").textContent="Day "+visit.day+" · "+(truth.find(t=>t.day===visit.day)?.kind??"research observation packet")+" · "+(e?names[e.status]:"not yet assimilated");
 table("dl-observations",["Observation","Role","Value","Error scale"],visit.packet.observations.map(o=>[obsName(o.key),o.role,o.value==null?"—":fmt(o.value)+" "+o.unit,fmt(o.sigma)]));
 if(!e)return;let disp=$("dl-disposition");disp.textContent=names[e.status];disp.classList.toggle("dc-warning",e.status.startsWith("REJECTED")||e.status==="UPDATED_PARTIAL_INFORMATION");metrics(e);
 $("dl-reason").textContent=e.reason??(e.status==="UPDATED_PARTIAL_INFORMATION"?"Sparse or weak local measurement information; the estimated state also depends on the earlier prior. Rank is not rescued by the prior.":e.status==="BASELINE"?"Locally informative DT.03 calibration initialized the research trajectory.":"Compatible observation provided a bounded local MAP update.");
 table("dl-parameters",["Effective parameter","Forecast","Estimated state","Conditional 1σ range"],e.posterior.parameters.map((p,i)=>[p.label,e.prior?fmt(e.prior.parameters[i].value)+" "+p.unit:"—",fmt(p.value)+" "+p.unit,p.conditional_1sigma_range.map(v=>fmt(v)).join(" – ")+" "+p.unit+(p.range_truncated?" (bounded)":"")]));
 $("dl-hashes").textContent="Version SHA-256: "+e.version_sha256+"\nParent: "+(e.parent_sha256??"Baseline")+"\nObservation: "+e.packet_sha256+"\nProcess: "+e.config_sha256+(e.source_calibration_sha256?"\nBaseline calibration: "+e.source_calibration_sha256:"");
 table("dl-covariance",["Normalized log state","Airway","Vascular","Barrier"],e.state.covariance.map((r,i)=>[["Airway","Vascular","Barrier"][i],...r.map(v=>fmt(v,6))]));
 table("dl-rows",["Output","Role","Observed","Before update","After update","Residual / σ"],e.rows.map(r=>[obsName(r.key),r.role,r.value==null?"—":fmt(r.value)+" "+r.unit,fmt(r.forecast),fmt(r.after),fmt(r.after_residual_sigma,2)]));draw();
}
function graph(canvas,series,unit){const c=$(canvas),g=c.getContext("2d"),W=c.width,H=c.height,p={l:86,r:27,t:27,b:52},entries=journal.entries,days=entries.map(e=>e.day),end=Math.max(1,...days),values=series.flatMap(s=>s.points.flatMap(t=>t?[t.y,t.lo,t.hi].filter(Number.isFinite):[]));let lo=Math.min(...values),hi=Math.max(...values);if(!(hi>lo)){lo-=.1;hi+=.1;}const pad=(hi-lo)*.12;lo-=pad;hi+=pad;const X=d=>p.l+d/end*(W-p.l-p.r),Y=y=>p.t+(hi-y)/(hi-lo)*(H-p.t-p.b);
 g.clearRect(0,0,W,H);g.fillStyle="#0d1822";g.fillRect(0,0,W,H);g.font="14px system-ui";g.textBaseline="middle";
 for(let i=0;i<5;i++){const y=lo+(hi-lo)*i/4;g.beginPath();g.strokeStyle="#2a4050";g.moveTo(p.l,Y(y));g.lineTo(W-p.r,Y(y));g.stroke();g.fillStyle="#a9c2d0";g.textAlign="right";g.fillText(fmt(y,Math.abs(hi-lo)<1?3:2),p.l-10,Y(y));}
 g.textAlign="left";g.fillText(unit,12,13);g.textAlign="center";const dayLabels=days.length>8?days.filter((_,i)=>i===0||i===days.length-1||i%Math.ceil(days.length/6)===0):days;dayLabels.forEach(d=>g.fillText(String(d),X(d),H-32));g.fillText("Elapsed day",W/2,H-12);
 if(entries[selection]){g.strokeStyle="#809bac";g.setLineDash([4,5]);g.beginPath();g.moveTo(X(days[selection]),p.t);g.lineTo(X(days[selection]),H-p.b);g.stroke();g.setLineDash([]);}
 for(const s of series){g.strokeStyle=s.color;g.fillStyle=s.color;g.lineWidth=2;if(s.band){g.globalAlpha=.16;g.beginPath();s.points.forEach((q,i)=>i?g.lineTo(X(q.day),Y(q.hi)):g.moveTo(X(q.day),Y(q.hi)));s.points.slice().reverse().forEach(q=>g.lineTo(X(q.day),Y(q.lo)));g.closePath();g.fill();g.globalAlpha=1;}
 if(s.line){g.beginPath();let start=true;s.points.forEach(q=>{if(!q){start=true;return;}if(start){g.moveTo(X(q.day),Y(q.y));start=false;}else g.lineTo(X(q.day),Y(q.y));});if(s.dash)g.setLineDash([5,4]);g.stroke();g.setLineDash([]);}
 s.points.forEach(q=>{if(!q)return;const x=X(q.day),y=Y(q.y);if(s.band){g.globalAlpha=.6;g.beginPath();g.moveTo(x,Y(q.lo));g.lineTo(x,Y(q.hi));g.stroke();g.globalAlpha=1;}g.beginPath();if(q.reject){g.strokeStyle="#efb676";g.moveTo(x-6,y-6);g.lineTo(x+6,y+6);g.moveTo(x-6,y+6);g.lineTo(x+6,y-6);g.stroke();g.strokeStyle=s.color;return;}if(s.shape==="diamond"){g.moveTo(x,y-5);g.lineTo(x+5,y);g.lineTo(x,y+5);g.lineTo(x-5,y);g.closePath();}else g.arc(x,y,4.5,0,Math.PI*2);if(s.hollow)g.stroke();else g.fill();});}
}
function draw(){if(!journal||$("dl-result").hidden)return;const entries=journal.entries,i=C.SPECS.findIndex(p=>p.key===$("dl-parameter").value),p=C.SPECS[i],k=$("dl-output").value,o=C.OBS.find(o=>o.key===k);
 graph("dl-chart",[{color:"#82d8e6",line:true,band:true,points:entries.map(e=>{const v=e.posterior.parameters[i];return {day:e.day,y:v.value,lo:v.conditional_1sigma_range[0],hi:v.conditional_1sigma_range[1],reject:e.status.startsWith("REJECTED")};})},{color:"#e0c58f",line:true,dash:true,shape:"diamond",hollow:true,points:entries.map(e=>{const t=truth.find(t=>t.day===e.day);return t?{day:e.day,y:t.values[i]}:null;})}],p.unit);
 const model=(e,prior)=>{const o=(prior?e.prior:e.posterior)?.outputs.find(o=>o.key===k);return o?{day:e.day,y:o.value,lo:o.conditional_1sigma_range[0],hi:o.conditional_1sigma_range[1]}:null;},obs=(e,role)=>{const o=e.packet.observations.find(o=>o.key===k&&o.role===role);return o?{day:e.day,y:o.value}:null;};
 graph("dl-output-chart",[{color:"#82d8e6",line:true,band:true,points:entries.map(e=>model(e,false))},{color:"#a1bae4",line:true,dash:true,hollow:true,points:entries.map(e=>model(e,true))},{color:"#e0c58f",shape:"diamond",points:entries.map(e=>obs(e,"fit"))},{color:"#e4b481",shape:"diamond",hollow:true,points:entries.map(e=>obs(e,"holdout"))}],o.unit);
}
$("dl-parameter").onchange=draw;$("dl-output").onchange=draw;generate();
})();

