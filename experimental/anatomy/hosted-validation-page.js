(function(){
"use strict";
const V=globalThis.PulmoValidation,$=id=>document.getElementById(id),el=(tag,txt)=>{const a=document.createElement(tag);if(txt!==undefined)a.textContent=txt;return a;};
let mode="mask",locked=null,lockSha=null,worker=null,report=null,generation=0;
const notes={
 mask:["Compare two native five-lobe label volumes on the same physical CT grid. Dice, Jaccard, signed volume difference, centroid distance and a six-label confusion matrix are computed from every voxel.","Candidate: PulmoSIMU lung-model/lobes.nii.gz (0 background, 1–5 LUL/LLL/RUL/RML/RLL). Reference: independently labeled, aligned NIfTI-1 .nii or .nii.gz. Explicit millimetre sform and identical grid required; no resampling. Maximum 64 million voxels per mask."],
 landmarks:["Compare predicted landmark positions with independently registered respiratory landmarks at one exact published time frame. No fitted transform, time shift or extrapolation.","Candidate: download the validation candidate from a coupled R6 result. Reference: paired source and observed RAS-mm coordinates with matching CT digest, exact frame index and time. Use the JSON template."],
 flow:["Compare signed whole-lung airflow on a declared time origin. No fitted alignment; missing or gapped reference coverage is explicitly checked.","Candidate: coupled R6 validation candidate. Reference: original processed PhysioNet CPAP seven-column CSV. Cycle t=0 source time, direction, compatible volume basis and coverage must be reviewed. No CPAP pressure comparison."],
 scalar:["Compare one cycle endpoint with an independent, compatible observation. The report retains explicit units and the declared relationship; no normal range or clinical threshold is assumed.","Candidate: coupled or cardiopulmonary R6 validation candidate. Reference: one independently measured endpoint JSON matching metric, region and units. Cardiopulmonary endpoints require a child result and its verified numerical fields."]
};
function field(label,id,{type="number",value="",min,max,step="any",placeholder=""}={}){
 const l=el("label",label),i=el("input");i.id=id;i.type=type;i.value=value;if(type==="number"){i.step=step;if(min!==undefined)i.min=min;if(max!==undefined)i.max=max;}i.placeholder=placeholder;l.append(i);return l;
}
function select(label,id,options){const l=el("label",label),s=el("select");s.id=id;for(const [v,t] of options){const o=el("option",t);o.value=v;s.append(o);}l.append(s);return l;}
function grid(...children){const g=el("div");g.className="val-grid";g.append(...children);return g;}
function setFields(){
 const f=$("mode-fields");f.replaceChildren();if(mode==="mask")f.append(field("Reference labels in LUL, LLL, RUL, RML, RLL order","labels",{type:"text",value:"1,2,3,4,5"}),field("Minimum per-lobe Dice (optional)","tolerance",{min:0,max:1,placeholder:"Descriptive only"}),field("Expected candidate SHA-256 (optional)","expected-mask",{type:"text",placeholder:"From verified mask or validation candidate"}));
 if(mode==="landmarks")f.append(grid(field("Exact model frame index","frame",{min:0,max:200,step:1}),field("Maximum landmark RMSE (mm, optional)","tolerance",{min:0,max:1000,placeholder:"Descriptive only"})));
 if(mode==="flow")f.append(grid(field("Reference time at model t = 0 (s)","origin"),select("Reference flow direction","sign",[["","Select direction"],["1","Same sign"],["-1","Opposite sign"]]),field("Maximum observed gap (s)","gap",{min:.000001,max:120}),field("Minimum coverage fraction (0.5–1)","coverage",{min:.5,max:1}),field("Maximum flow RMSE (L/s, optional)","tolerance",{min:0,max:100,placeholder:"Descriptive only"})));
 if(mode==="scalar"){
  const s=select("Endpoint","metric",Object.entries(V.metrics).map(([v,d])=>[v,d.label+" ("+d.unit+")"])),r=select("Region","region",V.regions.map(v=>[v,v])),t=field("Maximum absolute error (optional)","tolerance",{min:0,max:1e7,placeholder:"Descriptive only"});f.append(s,r,t);
  const update=()=>{const def=V.metrics[$("metric").value];if(!def.regional)$("region").value="Whole lung";$("region").disabled=!def.regional;t.firstChild.textContent="Maximum absolute error ("+def.unit+", optional)";};$("metric").onchange=update;update();
 }
 $("mode-note").textContent=notes[mode][0];$("file-guide").textContent=notes[mode][1];$("candidate-label").firstChild.textContent=mode==="mask"?"Candidate lobar NIfTI":"PulmoSIMU validation candidate JSON";$("reference-label").firstChild.textContent=mode==="mask"?"Independent reference NIfTI":mode==="flow"?"Processed reference CSV":"Independent reference JSON";
 $("candidate").accept=mode==="mask"?".nii,.gz":".json,application/json";$("reference").accept=mode==="mask"?".nii,.gz":mode==="flow"?".csv,text/csv":".json,application/json";$("template").hidden=!["landmarks","scalar"].includes(mode);
 for(const b of document.querySelectorAll("[data-mode]"))b.setAttribute("aria-pressed",String(b.dataset.mode===mode));
}
function invalidate(){report=null;$("results").replaceChildren();$("export").disabled=true;$("run").disabled=!locked||!$("candidate").files.length||!$("reference").files.length||!!worker;}
function reset({keepFields=false}={}){
 generation++;if(worker){worker.terminate();worker=null;}locked=null;lockSha=null;$("protocol-fields").disabled=false;$("file-fields").disabled=true;$("lock").disabled=false;$("save-protocol").disabled=true;$("demo").disabled=false;for(const b of document.querySelectorAll("[data-mode]"))b.disabled=false;$("candidate").value=$("reference").value="";if(!keepFields){HTMLFormElement.prototype.reset.call($("protocol"));setFields();}
 $("protocol-status").textContent="Lock the protocol before selecting candidate and reference files.";$("run-status").textContent="No comparison run.";invalidate();
}
function number(id){const x=$(id);return x.value.trim()===""?null:Number(x.value);}
function gather(){
 const raw={mode,dataset:$("dataset").value.trim(),research_id:$("research-id").value.trim(),reference_method:$("method").value.trim(),relationship:$("relationship").value,approved:$("approved").checked,compatibility_reviewed:$("compatibility").checked};
 if(mode==="mask")Object.assign(raw,{reference_labels:$("labels").value.split(",").map(s=>s.trim()===""?NaN:Number(s)),minimum_dice:number("tolerance"),expected_candidate_sha256:$("expected-mask").value.trim()||null});
 if(mode==="landmarks")Object.assign(raw,{frame_index:number("frame"),maximum_rmse_mm:number("tolerance")});
 if(mode==="flow")Object.assign(raw,{source_start_s:number("origin"),flow_sign:Number($("sign").value),maximum_reference_gap_s:number("gap"),minimum_coverage_fraction:number("coverage"),maximum_rmse_L_s:number("tolerance")});
 if(mode==="scalar")Object.assign(raw,{metric:$("metric").value,region:$("region").value,maximum_absolute_error:number("tolerance")});
 return V.protocol(raw);
}
function download(name,data){const url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:"application/json"})),a=el("a");a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}
$("protocol").onsubmit=async e=>{e.preventDefault();if(locked)return;const token=++generation;try{const p=gather();$("protocol-fields").disabled=true;$("lock").disabled=true;$("demo").disabled=true;for(const b of document.querySelectorAll("[data-mode]"))b.disabled=true;const sha=await V.digest(V.encode(p));if(token!==generation)return;locked=p;lockSha=sha;$("file-fields").disabled=false;$("save-protocol").disabled=false;$("protocol-status").textContent="Locked · SHA-256 "+sha.slice(0,16)+"… · "+p.relationship.replaceAll("-"," ")+". Reset to change.";invalidate();}catch(e){if(token!==generation)return;$("protocol-status").textContent=e.message;$("protocol-fields").disabled=false;$("lock").disabled=false;$("demo").disabled=false;for(const b of document.querySelectorAll("[data-mode]"))b.disabled=false;}};
$("reset-comparison").onclick=()=>reset();$("save-protocol").onclick=()=>{if(locked)download("pulmosimu-validation-protocol.json",{protocol:locked,protocol_sha256:lockSha});};$("export").onclick=()=>{if(report)download("pulmosimu-C05-"+locked.mode+"-"+lockSha.slice(0,12)+".json",report);};
for(const b of document.querySelectorAll("[data-mode]"))b.onclick=()=>{if(!locked&&mode!==b.dataset.mode){reset();mode=b.dataset.mode;setFields();}};
for(const id of ["candidate","reference"])$(id).onchange=()=>{invalidate();$("run-status").textContent="Ready when both files are selected.";};
$("template").onclick=()=>{if(!locked)return;if(mode==="landmarks")download("landmarks-template.json",{schema:"pulmo.validation-landmarks/1",coordinates:"RAS_MM",source_ct_sha256:"REPLACE_WITH_CANDIDATE_CT_SHA256",frame_index:locked.frame_index,frame_time_s:null,points:[{id:"landmark-001",source_ras_mm:[null,null,null],observed_ras_mm:[null,null,null]}]});else if(mode==="scalar")download("observation-template.json",{schema:"pulmo.validation-observation/1",metric:locked.metric,region:locked.region,unit:locked.unit,value:null});};
const fmt=v=>v===null||v===undefined?"Unavailable":typeof v==="number"?(Math.abs(v)>=10000?v.toExponential(3):Number(v.toPrecision(5)).toString()):String(v);
const state=s=>({WITHIN_DECLARED_RESEARCH_TOLERANCE:"Within declared research tolerance",OUTSIDE_DECLARED_RESEARCH_TOLERANCE:"Outside declared research tolerance",DESCRIPTIVE_ONLY:"Descriptive only",INCOMPLETE_LOBAR_COVERAGE:"Incomplete lobar coverage",UNAVAILABLE:"Unavailable"}[s]||s);
function table(headers,rows){const sc=el("div");sc.className="val-table";const t=el("table"),h=el("thead"),tr=el("tr");for(const a of headers){const th=el("th",a);th.scope="col";tr.append(th);}h.append(tr);t.append(h);const b=el("tbody");for(const row of rows){const r=el("tr");for(const v of row)r.append(el("td",fmt(v)));b.append(r);}t.append(b);sc.append(t);return sc;}
function cards(rows){const g=el("div");g.className="val-metrics";for(const [k,v] of rows){const c=el("div");c.className="val-metric";c.append(el("span",k),el("strong",fmt(v)));g.append(c);}return g;}
function plot(rows){
 const c=el("canvas");c.className="val-chart";c.width=800;c.height=280;c.setAttribute("aria-label","Reference and model signed airflow versus time (display samples; report retains all observations)");const ctx=c.getContext("2d");if(!ctx)return c;const stride=Math.max(1,Math.ceil(rows.length/1500)),samples=rows.filter((_,i)=>i%stride===0||i===rows.length-1),lo=Math.min(0,...samples.flatMap(x=>[x.observed_L_s,x.predicted_L_s])),hi=Math.max(0,...samples.flatMap(x=>[x.observed_L_s,x.predicted_L_s])),t0=rows[0].time_s,t1=rows.at(-1).time_s,Y=v=>230-170*(v-lo)/Math.max(1e-8,hi-lo),X=t=>65+710*(t-t0)/(t1-t0);ctx.fillStyle="#aab8c7";ctx.font="14px system-ui";ctx.fillText("Airflow (L/s)",16,22);ctx.fillText(fmt(hi),8,65);ctx.fillText(fmt(lo),8,233);ctx.fillText(fmt(t0)+" s",60,257);ctx.fillText(fmt(t1)+" s",730,257);ctx.strokeStyle="#415264";ctx.beginPath();ctx.moveTo(65,Y(0));ctx.lineTo(775,Y(0));ctx.stroke();
 for(const [key,color,caption,x] of [["observed_L_s","#e7c27c","Reference",400],["predicted_L_s","#70cae4","Model",560]]){ctx.strokeStyle=color;ctx.fillStyle=color;ctx.fillText(caption,x,22);ctx.lineWidth=2;ctx.beginPath();samples.forEach((v,i)=>i?ctx.lineTo(X(v.time_s),Y(v[key])):ctx.moveTo(X(v.time_s),Y(v[key])));ctx.stroke();}return c;
}
function render(r){
 const root=$("results"),q=r.results;root.replaceChildren();root.append(el("h3",state(q.state)));const warning=el("p","Reference relationship: "+r.protocol.relationship.replaceAll("-"," ")+". Independent expert review pending; not clinical acceptance.");warning.className="val-warn";root.append(warning);
 if(mode==="mask"){root.append(cards([["Macro Dice (all five scored)",q.macro_dice],["Physical voxel volume (mL)",q.voxel_ml]]),table(["Lobe","Dice","Jaccard","Reference mL","Model mL","Bias mL","Centroid mm"],q.rows.map(x=>[x.lobe,x.dice,x.jaccard,x.reference_ml,x.predicted_ml,x.volume_bias_ml,x.centroid_error_mm])),el("p","Full confusion matrix and label-wise counts are included in the exported report."));}
 else if(mode==="landmarks"){root.append(cards([["Landmarks",q.metrics.samples],["Model RMSE (mm)",q.metrics.rmse],["Unwarped RMSE (mm)",q.unwarped_reference.rmse],["P95 absolute error (mm)",q.metrics.p95_absolute]]),table(["Landmark","Model error mm","Unwarped error mm"],q.rows.slice(0,40).map(x=>[x.id,x.error_mm,x.unwarped_error_mm])),el("p","All paired coordinates and errors are retained in the report."));}
 else if(mode==="flow"){root.append(cards([["Compared samples",q.metrics.samples],["RMSE (L/s)",q.metrics.rmse],["Bias (L/s)",q.metrics.bias],["Time coverage",fmt(100*q.coverage_fraction)+"%"]]),plot(q.rows),el("p","Display uses at most about 1,500 samples; statistics and exported residuals use every eligible observation."));}
 else root.append(cards([["Reference ("+q.unit+")",q.observed],["Model ("+q.unit+")",q.predicted],["Signed error ("+q.unit+")",q.residual],["Absolute error ("+q.unit+")",q.absolute_error]]));
}
$("run").onclick=()=>{
 if(!locked||worker||!$("candidate").files.length||!$("reference").files.length)return;
 const token=++generation;invalidate();$("file-fields").disabled=true;$("run-status").textContent="Starting local comparison…";
 try{const w=new Worker("./anatomy/hosted-validation-worker.js?v=C05");worker=w;
  const done=()=>{w.terminate();if(worker===w)worker=null;$("file-fields").disabled=false;$("run").disabled=!locked||!$("candidate").files.length||!$("reference").files.length;};
  w.onmessage=({data})=>{if(token!==generation||worker!==w)return;if(data.progress){$("run-status").textContent=data.progress;return;}done();if(data.error){$("run-status").textContent=data.error;return;}if(data.report?.protocol_sha256!==lockSha){$("run-status").textContent="Protocol identity mismatch; result withheld.";return;}report=data.report;render(report);$("run-status").textContent="Comparison completed · exact file SHA-256 digests recorded.";$("export").disabled=false;};
  w.onerror=()=>{if(token!==generation||worker!==w)return;done();$("run-status").textContent="Local comparison worker failed. No report published.";};
  w.postMessage({protocol:locked,candidate:$("candidate").files[0],reference:$("reference").files[0]});
 }catch(e){worker=null;$("file-fields").disabled=false;$("run").disabled=false;$("run-status").textContent=e.message;}
};
// Known artificial measurements, not clinical or external reference material.
function niftiDemo(values){const a=new Uint8Array(352+values.length),d=new DataView(a.buffer);d.setInt32(0,348,true);[3,5,2,2,1,1,1,1].forEach((v,i)=>d.setInt16(40+2*i,v,true));d.setInt16(70,2,true);d.setInt16(72,8,true);d.setFloat32(108,352,true);d.setFloat32(112,1,true);a[123]=2;d.setInt16(254,1,true);[2,0,0,0,0,2,0,0,0,0,2,0].forEach((v,i)=>d.setFloat32(280+4*i,v,true));a.set([110,43,49,0],344);a.set(values,352);return a;}
function demoModel(){
 const knots=Array.from({length:13},(_,i)=>10*i),g={frame:"RAS_MM",knots_superior_mm:knots,transverse_pivot_RA_mm:[0,0],acquisition_half_extent_RA_mm:[100,100]},f=[],vol=Array(5).fill(800);
 for(let i=0;i<41;i++){const t=i/10,flow=.08*Math.sin(2*Math.PI*t/4),q=(1-Math.cos(2*Math.PI*t/4))/2;if(i)for(let j=0;j<5;j++)vol[j]+=1000*flow*(t-f[i-1].time_s);f.push({time_s:t,flow_L_s:Array(5).fill(flow),total_flow_L_s:5*flow,volume_ml:vol.slice(),deformation:{axial_displacement_mm:knots.map(z=>-.05*q*(120-z)),transverse_R_amplitude:.1*q,transverse_A_amplitude:.05*q}});}
 const source={ct_sha256:"a".repeat(64),respiration_sha256:"b".repeat(64),lobes_mask_sha256:"c".repeat(64),cardiopulmonary_sha256:null},d={schema:"pulmo.coupled-respiration-experiment/1",ct_sha256:source.ct_sha256,lobes_mask_sha256:source.lobes_mask_sha256,lobes:V.lobes,source_geometry:g,last_cycle:{frames:f}},c=V.makeCandidate(d,{},source);c.provenance="MANUFACTURED_TEST_ONLY";return c;
}
function attach(id,bytes,name,type){const dt=new DataTransfer();dt.items.add(new File([bytes],name,{type}));$(id).files=dt.files;}
$("demo").onclick=()=>{
 if(locked)return;reset({keepFields:true});setFields();$("dataset").value="Manufactured C.05 software example";$("research-id").value="synthetic-"+mode;$("method").value="Artificial, deliberately perturbed reference for software testing only.";$("relationship").value="manufactured";$("approved").checked=$("compatibility").checked=true;
 if(mode==="mask"){const a=Array.from({length:20},(_,i)=>i%5+1),b=a.slice();b[0]=2;attach("candidate",niftiDemo(a),"manufactured-candidate.nii","application/octet-stream");attach("reference",niftiDemo(b),"manufactured-reference.nii","application/octet-stream");$("tolerance").value=".8";}
 else{const c=demoModel();attach("candidate",JSON.stringify(c),"manufactured-candidate.json","application/json");
  if(mode==="landmarks"){$("frame").value="20";$("tolerance").value="2";const points=[{id:"base",source_ras_mm:[0,0,0],observed_ras_mm:[0,0,-5]},{id:"mid",source_ras_mm:[20,0,60],observed_ras_mm:[21,0,57]},{id:"apex",source_ras_mm:[0,0,120],observed_ras_mm:[0,0,120]}];attach("reference",JSON.stringify({schema:"pulmo.validation-landmarks/1",coordinates:"RAS_MM",source_ct_sha256:c.source.ct_sha256,frame_index:20,frame_time_s:2,points}),"manufactured-landmarks.json","application/json");}
  if(mode==="flow"){$("origin").value="0";$("sign").value="1";$("gap").value=".11";$("coverage").value="1";$("tolerance").value=".02";const csv="Time,Pressure,Flow,V_tidal,InspInd,Chest,Abd\n"+c.frames.map(x=>[x.time_s,0,x.total_flow_L_s+.01,x.volume_ml.reduce((a,b)=>a+b,0)/1000,0,0,0].join(",")).join("\n");attach("reference",csv,"manufactured-flow.csv","text/csv");}
  if(mode==="scalar"){$("metric").value="breath_period";$("metric").onchange();$("tolerance").value=".2";attach("reference",JSON.stringify({schema:"pulmo.validation-observation/1",metric:"breath_period",region:"Whole lung",unit:"s",value:4.1}),"manufactured-observation.json","application/json");}
 }
 $("protocol-status").textContent="Manufactured example ready. Lock protocol, then Run comparison. Not an external benchmark.";
};
setFields();
})();
