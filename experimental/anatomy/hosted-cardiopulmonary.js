/* F40–42: immutable respiratory-result-linked research review. */
(function(root,factory){const api=factory();if(typeof module==="object"&&module.exports)module.exports=api;else root.PulmoHostedCardiopulmonary=api;})(typeof globalThis!=="undefined"?globalThis:this,function(){
 "use strict";
 const lobes=["LUL","LLL","RUL","RML","RLL"], colors=["#69b6cd","#4c83b6","#d8b260","#ca8467","#a88cc6"];
 const source="coupled-respiration-experiment.json",output="cardiopulmonary-experiment.json";
 const finite=(v,n)=>Array.isArray(v)&&v.length===n&&v.every(Number.isFinite);
 const nonneg=x=>Number.isFinite(x)&&x>=0;
 function template(){return {operator_parameters_attested:false,parameter_source:"ASSUMED_RESEARCH",pulmonary_arterial_pressure_Pa:null,pulmonary_venous_pressure_Pa:null,dry_gas_pressure_mmHg:null,fresh_gas_STPD_per_source_L:null,inspired_O2_fraction:null,hemoglobin_g_dL:null,venous_PO2_mmHg:null,venous_PCO2_mmHg:null,venous_CO2_content_ml_dL:null,CO2_slope_ml_dL_mmHg:null,P50_mmHg:null,hill_exponent:null,lobes:Object.fromEntries(lobes.map(l=>[l,{reference_vascular_resistance_Pa_s_m3:null,volume_resistance_coefficient:null,fresh_fraction:null}]))};}
 function validate(data,pub,asset,inventory,ct){
  const req=pub?.request,manifest=pub?.assets?.[output];
  if(data?.schema!=="pulmo.cardiopulmonary-experiment/1"||!ct||data.ct_sha256!==ct||data.review!=="PENDING"||data.clinical_navigation_allowed!==false||JSON.stringify(data.lobes)!==JSON.stringify(lobes)||asset?.name!==output||pub?.schema!=="pulmo.hosted-publication/1"||pub.experiment_id!==asset.group||req?.mode!=="cardiopulmonary"||req.review_attested!==true||req.parent_sha256!==data.parent_manifest_sha256||manifest?.sha256!==asset.sha256||manifest?.bytes!==asset.bytes)throw Error("Cardiopulmonary result identity mismatch");
  const parent=inventory.filter(a=>a.group===req.parent_experiment_id&&a.name===source&&a.sha256===data.parent_manifest_sha256);
  if(parent.length!==1||parent[0].group==="anatomy")throw Error("Coupled respiratory parent unavailable");
  const r=data.results,f=r?.frames;
  if(!Array.isArray(f)||f.length<41||f.length>201||f[0].time_s!==0||f.some((x,i)=>!Number.isFinite(x.time_s)||(i&&x.time_s<=f[i-1].time_s)||!finite(x.regional_perfusion_L_min,5)||!x.regional_perfusion_L_min.every(nonneg)||!nonneg(x.pulmonary_flow_L_min)||Math.abs(x.regional_perfusion_L_min.reduce((s,v)=>s+v,0)-x.pulmonary_flow_L_min)>1e-7*Math.max(1,x.pulmonary_flow_L_min)))throw Error("Invalid perfusion trace");
  const required=["fresh_ventilation_source_L_min","mean_perfusion_L_min","O2_uptake_ml_min","CO2_release_ml_min"];
  for(const l of lobes){const x=r.lobes?.[l];if(!x||required.some(k=>!nonneg(x[k]))||(x.V_Q_source!==null&&!nonneg(x.V_Q_source))||["alveolar_PO2_mmHg","alveolar_PCO2_mmHg"].some(k=>x[k]!==null&&!nonneg(x[k])))throw Error("Invalid regional gas balance");}
  const t=r.totals;if(!t||!nonneg(t.mean_pulmonary_flow_L_min)||t.mean_pulmonary_flow_L_min<=0||!nonneg(t.oxygen_delivery_proxy_ml_min)||!nonneg(t.O2_uptake_ml_min)||!nonneg(t.CO2_release_ml_min)||!nonneg(t.equivalent_arterial_saturation_fraction)||t.equivalent_arterial_saturation_fraction>1)throw Error("Invalid coupled totals");
  return parent[0];
 }
 function mount(host,data){
  const el=(tag,text)=>{const a=document.createElement(tag);if(text!==undefined)a.textContent=text;return a;};
  const r=data.results,t=r.totals,fmt=x=>x==null?"—":Number(x).toFixed(3);
  host.append(el("h3","R6 · Cardiopulmonary research"),el("p","Verified coupled respiration parent · cycle-mean gas exchange · assumed parameters, not clinical measurements."));
  const metrics=el("dl");metrics.className="metric-grid";
  for(const [key,val,u] of [["Mean pulmonary flow",t.mean_pulmonary_flow_L_min,"L/min"],["Fresh ventilation",t.fresh_ventilation_source_L_min,"L/min"],["Mixed arterial oxygen content",t.mixed_arterial_O2_ml_dL,"mL/dL"],["Oxygen delivery proxy",t.oxygen_delivery_proxy_ml_min,"mL/min"],["Oxygen uptake",t.O2_uptake_ml_min,"mL/min"],["CO₂ release",t.CO2_release_ml_min,"mL/min"],["Oxygen mixing residual",t.O2_mixing_residual_ml_min,"mL/min"],["CO₂ mixing residual",t.CO2_mixing_residual_ml_min,"mL/min"]])metrics.append(el("dt",key),el("dd",fmt(val)+" "+u));
  host.append(metrics,el("h3","Time-varying pulmonary perfusion"));
  const c=el("canvas");c.width=800;c.height=340;c.className="trace-chart";c.setAttribute("aria-label","Five lobar perfusion traces over the respiratory cycle");
  const key=el("p");for(const [i,l] of lobes.entries()){const sw=el("span","● "+l+"  ");sw.style.color=colors[i];key.append(sw);}
  const range=el("input");range.type="range";range.min="0";range.max=String(r.frames.length-1);range.step="1";range.value="0";range.setAttribute("aria-label","Respiratory frame");
  const detail=el("p"),ctx=c.getContext("2d");host.append(c,key,range,detail);
  const paint=()=>{const f=r.frames,idx=Number(range.value),w=c.width,h=c.height,last=f.at(-1).time_s,max=Math.max(.001,...f.flatMap(x=>x.regional_perfusion_L_min));const x=t=>58+(w-80)*t/last,y=q=>h-42-(h-70)*q/max;
   if(ctx){ctx.fillStyle="#151c25";ctx.fillRect(0,0,w,h);ctx.font="13px sans-serif";ctx.fillStyle="#b9c9d8";ctx.fillText("L/min",12,20);ctx.fillText("s",w-20,h-12);ctx.strokeStyle="#657587";for(let i=0;i<=4;i++){const q=max*i/4;ctx.beginPath();ctx.moveTo(58,y(q));ctx.lineTo(w-22,y(q));ctx.stroke();ctx.fillText(q.toFixed(2),5,y(q)+4);ctx.fillText((last*i/4).toFixed(1),x(last*i/4)-8,h-16);}
    for(let i=0;i<5;i++){ctx.strokeStyle=colors[i];ctx.lineWidth=2;ctx.beginPath();f.forEach((v,j)=>j?ctx.lineTo(x(v.time_s),y(v.regional_perfusion_L_min[i])):ctx.moveTo(x(v.time_s),y(v.regional_perfusion_L_min[i])));ctx.stroke();}
    ctx.strokeStyle="#fff";ctx.beginPath();ctx.moveTo(x(f[idx].time_s),24);ctx.lineTo(x(f[idx].time_s),h-42);ctx.stroke();}
   detail.textContent=fmt(f[idx].time_s)+" s · total pulmonary flow "+fmt(f[idx].pulmonary_flow_L_min)+" L/min · "+lobes.map((l,i)=>l+" "+fmt(f[idx].regional_perfusion_L_min[i])).join(" · ");};
  range.oninput=paint;paint();
  const table=el("table"),head=el("thead"),tr=el("tr");for(const h of ["Lobe","Fresh V (L/min)","Mean Q (L/min)","V/Q","PAO₂ (mmHg)","PACO₂ (mmHg)","O₂ uptake (mL/min)","CO₂ release (mL/min)"])tr.append(el("th",h));head.append(tr);table.append(head);
  const body=el("tbody");for(const l of lobes){const row=el("tr"),v=r.lobes[l];row.append(el("th",l));for(const k of ["fresh_ventilation_source_L_min","mean_perfusion_L_min","V_Q_source","alveolar_PO2_mmHg","alveolar_PCO2_mmHg","O2_uptake_ml_min","CO2_release_ml_min"])row.append(el("td",fmt(v[k])));body.append(row);}table.append(body);const section=el("div");section.className="table-scroll";section.append(table);host.append(el("h3","Cycle-mean regional gas exchange"),section);
  const limitations=el("details");limitations.append(el("summary","Model limitations and assumptions"));for(const s of data.limitations||[])limitations.append(el("p",s));host.append(limitations);
 }
 return {template,validate,mount};
});
