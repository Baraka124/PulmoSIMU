/* LL.11–15: read-only functional physiology; consumes verified R6 publications.
 * No inferred branch flows, voxel perfusion or dynamic gas concentrations.
 * Source-volume ventilation and dry STPD exchange remain separate.
 */
(function(root,factory){const api=factory();if(typeof module==="object"&&module.exports)module.exports=api;else root.PulmoFunctionalPhysiology=api;})(globalThis,function(){
"use strict";
const L=["LUL","LLL","RUL","RML","RLL"],ink=["#63c7e5","#497cbb","#e3bb6a","#cf806a","#bb8ecf"];
const sum=a=>a.reduce((s,v)=>s+v,0),maxAbs=a=>Math.max(0,...a.map(Math.abs)),nonneg=v=>Number.isFinite(v)&&v>=0,finite5=a=>Array.isArray(a)&&a.length===5&&a.every(Number.isFinite),fmt=v=>v===null||!Number.isFinite(v)?"—":Math.abs(v)>=10000?v.toExponential(2):v.toFixed(3);
const fail=(ok,message)=>{if(!ok)throw Error(message);};
const near=(a,b,tol=1e-7)=>Number.isFinite(a)&&Number.isFinite(b)&&Math.abs(a-b)<=tol*Math.max(1,Math.abs(a),Math.abs(b));
const avg=(rows,times)=>sum(rows.slice(1).map((v,i)=>v*(times[i+1]-times[i])))/(times.at(-1)-times[0]);
const palette={neutral:[.76,.80,.83],negative:[.94,.48,.21],positive:[.20,.69,.83],low:[.15,.22,.33],high:[.99,.74,.24],undefined:[.38,.42,.49],unbounded:[.75,.39,.87]};
const mix=(a,b,x)=>a.map((v,i)=>v+(b[i]-v)*Math.max(0,Math.min(1,x)));
function build(breath,cardio=null){
 const f=breath?.last_cycle?.frames;fail(Array.isArray(f)&&f.length>=41&&f.length<=201&&JSON.stringify(breath.lobes)===JSON.stringify(L),"Respiratory frame contract unavailable");
 const times=f.map(x=>x.time_s);fail(times[0]===0&&times.every((v,i)=>Number.isFinite(v)&&(!i||v>times[i-1])),"Invalid physiology time grid");
 const duration=times.at(-1);fail(duration>0&&duration<=120,"Invalid respiratory period");
 let flowError=0,volumeError=0,pressureError=0,hasR=f.every(x=>finite5(x.effective_resistance_Pa_s_m3)&&x.effective_resistance_Pa_s_m3.every(v=>v>0));
 fail(f.every(x=>x.effective_resistance_Pa_s_m3===undefined||finite5(x.effective_resistance_Pa_s_m3)&&x.effective_resistance_Pa_s_m3.every(v=>v>0)),"Invalid regional airway resistance");
 f.forEach((x,i)=>{
  fail(finite5(x.flow_L_s)&&finite5(x.volume_ml)&&x.volume_ml.every(v=>v>0)&&finite5(x.alveolar_pressure_Pa)&&finite5(x.pleural_pressure_Pa)&&Number.isFinite(x.pressure_trachea_Pa)&&Number.isFinite(x.total_flow_L_s),"Incomplete respiratory fields");
  flowError=Math.max(flowError,Math.abs(sum(x.flow_L_s)-x.total_flow_L_s));
  if(i)volumeError=Math.max(volumeError,...x.volume_ml.map((v,j)=>Math.abs(v-f[i-1].volume_ml[j]-1000*x.flow_L_s[j]*(times[i]-times[i-1]))));
  if(x.effective_resistance_Pa_s_m3){const drops=x.flow_L_s.map((v,j)=>x.effective_resistance_Pa_s_m3[j]*v/1000),error=Math.max(...drops.map((v,j)=>Math.abs(x.pressure_trachea_Pa-x.alveolar_pressure_Pa[j]-v))),scale=Math.max(1,Math.abs(breath.parameters?.mechanics?.airway_opening_pressure_Pa||0),...drops.map(Math.abs),...x.alveolar_pressure_Pa.map(Math.abs));fail(error<=2e-5*scale+1e-7,"Respiratory pressure-flow balance failed");pressureError=Math.max(pressureError,error);}
  fail(flowError<=1e-9&&volumeError<=1e-6,"Respiratory flow sum or discrete gas balance failed");
 });
 const regional=L.map((l,j)=>({lobe:l,inspired_L_min:60*avg(f.map(x=>Math.max(0,x.flow_L_s[j])),times),expired_L_min:60*avg(f.map(x=>Math.max(0,-x.flow_L_s[j])),times),gas_excursion_ml:Math.max(...f.map(x=>x.volume_ml[j]))-Math.min(...f.map(x=>x.volume_ml[j])),net_gas_change_ml:f.at(-1).volume_ml[j]-f[0].volume_ml[j]}));
 const full=breath.parameters?.mechanics?.lobes&&breath.parameters?.feedback&&Number.isInteger(breath.parameters?.mechanics?.steps_per_cycle),primary=full&&globalThis.PulmoHostedTemporalAudit?globalThis.PulmoHostedTemporalAudit.primaryAudit(breath):null;
 const checks={max_airway_flow_sum_error_L_s:flowError,max_discrete_gas_error_ml:volumeError,max_airway_pressure_error_Pa:hasR?pressureError:null};
 const fields={},add=(id,label,unit,values,{mean=false,diverge=false,ratio=false}={})=>{
  const flat=mean?values:values.flat(),max=Math.max(.000001,...flat.filter(Number.isFinite).map(Math.abs));
  fields[id]={id,label,unit,values,mean,diverge,ratio,max:ratio?Math.max(1,max):max};
 };
 add("flow","Lobar airflow","L/s",f.map(x=>x.flow_L_s),{diverge:true});
 add("alveolar","Alveolar pressure","Pa",f.map(x=>x.alveolar_pressure_Pa),{diverge:true});
 add("pleural","Pleural pressure","Pa",f.map(x=>x.pleural_pressure_Pa),{diverge:true});
 if(hasR)add("airway-resistance","Airway resistance","Pa·s/m³",f.map(x=>x.effective_resistance_Pa_s_m3));
 add("inspired","Inspired ventilation","L/min",regional.map(x=>x.inspired_L_min),{mean:true});
 let gas=null,cardioError=null;
 if(cardio)try{
  const c=cardio.results,p=cardio.parameters,cf=c?.frames,t=c?.totals;
  fail(cardio.schema==="pulmo.cardiopulmonary-experiment/1"&&cardio.review==="PENDING"&&cardio.clinical_navigation_allowed===false&&cardio.ct_sha256===breath.ct_sha256&&JSON.stringify(cardio.lobes)===JSON.stringify(L)&&p?.parameter_source==="ASSUMED_RESEARCH"&&p.operator_parameters_attested===true,"Cardiopulmonary source / assumptions mismatch");
  fail(Array.isArray(cf)&&cf.length===f.length&&cf.every((x,i)=>x.time_s===times[i]&&finite5(x.regional_perfusion_L_min)&&x.regional_perfusion_L_min.every(nonneg)&&nonneg(x.pulmonary_flow_L_min)&&finite5(x.vascular_resistance_Pa_s_m3)&&x.vascular_resistance_Pa_s_m3.every(v=>v>0)&&finite5(x.effective_downstream_pressure_Pa)&&finite5(x.pressure_balance_residual_Pa)),"Incomplete or misaligned pulmonary circuit");
  fail(Number.isFinite(p.pulmonary_arterial_pressure_Pa)&&Number.isFinite(p.pulmonary_venous_pressure_Pa)&&p.pulmonary_arterial_pressure_Pa>p.pulmonary_venous_pressure_Pa&&p.fresh_gas_STPD_per_source_L>0,"Invalid circuit inputs");
  const bounds={pulmonary_arterial_pressure_Pa:[-1000,20000],pulmonary_venous_pressure_Pa:[-2000,15000],dry_gas_pressure_mmHg:[100,1000],fresh_gas_STPD_per_source_L:[.1,2],inspired_O2_fraction:[.1,1],hemoglobin_g_dL:[1,30],venous_PO2_mmHg:[1,100],venous_PCO2_mmHg:[1,150],venous_CO2_content_ml_dL:[1,100],CO2_slope_ml_dL_mmHg:[.001,2],P50_mmHg:[10,60],hill_exponent:[1,5]},within=(v,a,b)=>Number.isFinite(v)&&v>=a&&v<=b;
  fail(Object.entries(bounds).every(([k,[lo,hi]])=>within(p[k],lo,hi))&&p.venous_PO2_mmHg<p.inspired_O2_fraction*p.dry_gas_pressure_mmHg&&p.venous_PCO2_mmHg<p.dry_gas_pressure_mmHg&&p.CO2_slope_ml_dL_mmHg*p.venous_PCO2_mmHg<=p.venous_CO2_content_ml_dL&&L.every(l=>{const r=p.lobes?.[l];return r&&within(r.reference_vascular_resistance_Pa_s_m3,1e5,1e12)&&within(r.volume_resistance_coefficient,0,10)&&within(r.fresh_fraction,0,1);}),"Declared cardiopulmonary parameter domain mismatch");
  let qsum=0,vascular=0,meanError=0,mixing=0,gasBalance=0,vascularLaw=0,vascularResidual=0;
  cf.forEach((x,i)=>{qsum=Math.max(qsum,Math.abs(sum(x.regional_perfusion_L_min)-x.pulmonary_flow_L_min));for(let j=0;j<5;j++){const downstream=Math.max(f[i].alveolar_pressure_Pa[j],p.pulmonary_venous_pressure_Pa),head=Math.max(0,p.pulmonary_arterial_pressure_Pa-downstream);fail(near(x.effective_downstream_pressure_Pa[j],downstream),"Published effective downstream pressure mismatch");const v=p.lobes[L[j]],mapped=f[i].deformation?.achieved_voxel_center_volume_fraction?.[j];fail(v.volume_resistance_coefficient===0||within(mapped,-.999,10),"Volume-dependent vascular resistance lacks mapped source fraction");const expected=v.reference_vascular_resistance_Pa_s_m3*(v.volume_resistance_coefficient===0?1:1+v.volume_resistance_coefficient*Math.log1p(mapped)**2);fail(near(expected,x.vascular_resistance_Pa_s_m3[j]),"Vascular volume-resistance law mismatch");vascularLaw=Math.max(vascularLaw,Math.abs(expected-x.vascular_resistance_Pa_s_m3[j]));const residual=Math.abs(x.regional_perfusion_L_min[j]/60000*x.vascular_resistance_Pa_s_m3[j]-head);fail(near(residual,x.pressure_balance_residual_Pa[j])&&x.pressure_balance_residual_Pa[j]>=0,"Published vascular pressure residual mismatch");vascularResidual=Math.max(vascularResidual,Math.abs(residual-x.pressure_balance_residual_Pa[j]));vascular=Math.max(vascular,residual);}});
  const req=["inspired_ventilation_L_min","fresh_ventilation_source_L_min","fresh_ventilation_STPD_L_min","mean_perfusion_L_min","O2_uptake_ml_min","CO2_release_ml_min"];
  const rows=L.map((l,j)=>{
   const a=c.lobes?.[l],lp=p.lobes?.[l];fail(a&&req.every(k=>nonneg(a[k]))&&lp&&nonneg(lp.fresh_fraction)&&lp.fresh_fraction<=1,"Incomplete regional gas balance");
   const q=avg(cf.map(x=>x.regional_perfusion_L_min[j]),times),fresh=regional[j].inspired_L_min*lp.fresh_fraction,ratio=q?a.fresh_ventilation_source_L_min/q:null;
   fail(near(a.inspired_ventilation_L_min,regional[j].inspired_L_min)&&near(a.mean_perfusion_L_min,q)&&near(a.fresh_ventilation_source_L_min,fresh)&&near(a.fresh_ventilation_STPD_L_min,fresh*p.fresh_gas_STPD_per_source_L)&&(ratio===null?a.V_Q_source===null:near(a.V_Q_source,ratio)),"Regional ventilation, perfusion or ratio mismatch");
   meanError=Math.max(meanError,Math.abs(a.mean_perfusion_L_min-q),Math.abs(a.fresh_ventilation_source_L_min-fresh));
   const inactive=a.mean_perfusion_L_min===0&&a.fresh_ventilation_source_L_min===0;
   fail(["alveolar_PO2_mmHg","alveolar_PCO2_mmHg","end_capillary_O2_ml_dL","end_capillary_CO2_ml_dL"].every(k=>inactive?a[k]===null:nonneg(a[k])),"Invalid gas pressure/content domain");
   fail(Number.isFinite(a.O2_balance_residual_ml_min)&&Number.isFinite(a.CO2_balance_residual_ml_min),"Missing published gas residual");
   // Re-evaluate the independent dilute-gas exchange from the same declared inputs.
   const dry=p.dry_gas_pressure_mmHg,pi=p.inspired_O2_fraction*dry,k=a.fresh_ventilation_STPD_L_min*1000/dry;
   fail(Number.isFinite(dry)&&dry>0&&Number.isFinite(pi)&&pi>0&&pi<=dry&&(!inactive&&a.alveolar_PO2_mmHg+a.alveolar_PCO2_mmHg<=dry+1e-7||inactive),"Invalid dry gas domain");
   const o=inactive?0:k*(pi-a.alveolar_PO2_mmHg)-a.O2_uptake_ml_min,co=inactive?0:k*a.alveolar_PCO2_mmHg-a.CO2_release_ml_min;
   const oc=po=>1.34*p.hemoglobin_g_dL*(po>0?1/(1+(p.P50_mmHg/po)**p.hill_exponent):0)+.003*po;
   const cv=oc(p.venous_PO2_mmHg),ccv=p.venous_CO2_content_ml_dL,slope=p.CO2_slope_ml_dL_mmHg;
   fail(Number.isFinite(cv)&&Number.isFinite(ccv)&&Number.isFinite(slope)&&slope>0,"Invalid blood content inputs");
   fail(near(o,a.O2_balance_residual_ml_min)&&near(co,a.CO2_balance_residual_ml_min),"Published gas residual mismatch");
   if(inactive)fail(a.O2_uptake_ml_min===0&&a.CO2_release_ml_min===0,"Inactive compartment has nonzero exchange");
   else {fail(within(a.alveolar_PO2_mmHg,p.venous_PO2_mmHg-1e-7,pi+1e-7)&&within(a.alveolar_PCO2_mmHg,0,p.venous_PCO2_mmHg+1e-7)&&near(a.end_capillary_O2_ml_dL,oc(a.alveolar_PO2_mmHg))&&near(a.end_capillary_CO2_ml_dL,ccv+slope*(a.alveolar_PCO2_mmHg-p.venous_PCO2_mmHg)),"Gas-to-blood content mismatch");gasBalance=Math.max(gasBalance,Math.abs(10*q*(a.end_capillary_O2_ml_dL-cv)-a.O2_uptake_ml_min),Math.abs(10*q*(ccv-a.end_capillary_CO2_ml_dL)-a.CO2_release_ml_min));}
   gasBalance=Math.max(gasBalance,Math.abs(o),Math.abs(co),Math.abs(a.O2_balance_residual_ml_min),Math.abs(a.CO2_balance_residual_ml_min));
   return {...a,lobe:l,ratio_state:q>0?"finite":fresh>0?"unbounded":"undefined"};
  });
  const V=sum(rows.map(x=>x.fresh_ventilation_source_L_min)),Q=sum(rows.map(x=>x.mean_perfusion_L_min)),O=sum(rows.map(x=>x.O2_uptake_ml_min)),C=sum(rows.map(x=>x.CO2_release_ml_min));
  fail(Q>0&&near(V,t.fresh_ventilation_source_L_min)&&near(Q,t.mean_pulmonary_flow_L_min)&&near(O,t.O2_uptake_ml_min)&&near(C,t.CO2_release_ml_min)&&near(V/Q,t.V_Q_source),"Inconsistent whole-lung totals");
  for(const [key,out] of [["end_capillary_O2_ml_dL","mixed_arterial_O2_ml_dL"],["end_capillary_CO2_ml_dL","mixed_arterial_CO2_ml_dL"]]){
   const mixed=sum(rows.filter(x=>x.mean_perfusion_L_min>0).map(x=>x[key]*x.mean_perfusion_L_min))/Q;fail(near(mixed,t[out]),"Perfusion-weighted blood content mismatch");mixing=Math.max(mixing,Math.abs(mixed-t[out]));
  }
  fail(Number.isFinite(t.O2_mixing_residual_ml_min)&&Number.isFinite(t.CO2_mixing_residual_ml_min),"Missing mixing residual");
  const sat=po=>po>0?1/(1+(p.P50_mmHg/po)**p.hill_exponent):0,ca=t.mixed_arterial_O2_ml_dL,cc=t.mixed_arterial_CO2_ml_dL,po=t.equivalent_arterial_PO2_mmHg;
  const cv=1.34*p.hemoglobin_g_dL*sat(p.venous_PO2_mmHg)+.003*p.venous_PO2_mmHg;
  fail(within(po,p.venous_PO2_mmHg-1e-7,p.inspired_O2_fraction*p.dry_gas_pressure_mmHg+1e-7)&&near(ca,1.34*p.hemoglobin_g_dL*sat(po)+.003*po)&&near(t.equivalent_arterial_saturation_fraction,sat(po))&&near(t.oxygen_delivery_proxy_ml_min,10*Q*ca)&&near(t.O2_mixing_residual_ml_min,O-10*Q*(ca-cv))&&near(t.CO2_mixing_residual_ml_min,C-10*Q*(p.venous_CO2_content_ml_dL-cc)),"Whole-lung oxygen content, equivalent saturation, delivery or mixing residual mismatch");
  const gasTol=1e-7*Math.max(1,O,C);fail(qsum<=1e-7*Math.max(1,...cf.map(x=>x.pulmonary_flow_L_min))&&vascular<=1e-7*Math.max(1,Math.abs(p.pulmonary_arterial_pressure_Pa),Math.abs(p.pulmonary_venous_pressure_Pa))&&gasBalance<=gasTol&&Math.max(Math.abs(t.O2_mixing_residual_ml_min),Math.abs(t.CO2_mixing_residual_ml_min))<=gasTol,"Pulmonary circuit or gas balance failed");
  const enriched=rows.map(x=>({...x,ventilation_share_pct:V?100*x.fresh_ventilation_source_L_min/V:null,perfusion_share_pct:100*x.mean_perfusion_L_min/Q,share_difference_pp:V?100*(x.fresh_ventilation_source_L_min/V-x.mean_perfusion_L_min/Q):null}));
  gas={frames:cf,rows:enriched,totals:t,parameters:p,limitations:Array.isArray(cardio.limitations)?cardio.limitations.filter(x=>typeof x==="string"):[],checks:{max_perfusion_sum_error_L_min:qsum,max_vascular_pressure_error_Pa:vascular,max_vascular_resistance_law_error_Pa_s_m3:vascularLaw,max_vascular_residual_discrepancy_Pa:vascularResidual,max_mean_error_L_min:meanError,max_gas_balance_error_ml_min:gasBalance,max_mixed_content_error_ml_dL:mixing,max_published_mixing_residual_ml_min:Math.max(Math.abs(t.O2_mixing_residual_ml_min),Math.abs(t.CO2_mixing_residual_ml_min))}};
  add("perfusion","Pulmonary perfusion","L/min",cf.map(x=>x.regional_perfusion_L_min));
  add("vascular-resistance","Pulmonary vascular resistance","Pa·s/m³",cf.map(x=>x.vascular_resistance_Pa_s_m3));
  add("fresh","Fresh ventilation (source basis)","L/min",rows.map(x=>x.fresh_ventilation_source_L_min),{mean:true});
  add("mean-perfusion","Mean pulmonary perfusion","L/min",rows.map(x=>x.mean_perfusion_L_min),{mean:true});
  add("vq","V/Q (source basis)","",rows.map(x=>x.V_Q_source),{mean:true,ratio:true});
  for(const [id,label,unit,key] of [["po2","Alveolar PO₂","mmHg","alveolar_PO2_mmHg"],["pco2","Alveolar PCO₂","mmHg","alveolar_PCO2_mmHg"],["uptake","O₂ uptake","mL/min","O2_uptake_ml_min"],["release","CO₂ release","mL/min","CO2_release_ml_min"]])add(id,label,unit,rows.map(x=>x[key]),{mean:true});
 }catch(e){cardioError=e.message;}
 return {times,frames:f,regional,fields,gas,cardioError,checks,hasR,primary};
}
function field(model,id,index){
 const def=model?.fields[id];if(!def)return null;
 const values=def.mean?def.values:def.values[index];
 const states=def.ratio?model.gas.rows.map(x=>x.ratio_state):values.map(v=>v===null?"undefined":"finite");
 const colors=values.map((v,j)=>states[j]==="undefined"?palette.undefined:states[j]==="unbounded"?palette.unbounded:def.ratio?(v<=1?mix(palette.neutral,palette.negative,1-v):mix(palette.neutral,palette.positive,(v-1)/Math.max(.000001,def.max-1))):def.diverge?mix(palette.neutral,v<0?palette.negative:palette.positive,Math.abs(v)/def.max):mix(palette.low,palette.high,v/def.max));
 const range=def.ratio?"0 orange · 1 neutral · "+fmt(def.max)+" teal · purple: no Q with V · gray: neither V nor Q":def.diverge?"−"+fmt(def.max)+" orange · 0 neutral · +"+fmt(def.max)+" teal":"0 dark · "+fmt(def.max)+" amber · gray: unavailable";
 return {...def,values,states,colors,caption:(def.mean?"Cycle mean":"Exact frame")+" · "+def.label+(def.unit?" ("+def.unit+")":"")+" · "+range+" · constant within each lobe; scale fixed for this result."};
}
function textValue(v,state){return state==="unbounded"?"Unbounded":state==="undefined"?"Undefined":fmt(v);}
const traceCache=new WeakMap();
function paint(ctx,m,{W,H,index,l=-1,mode}){
 const fs=m.frames,cf=m.gas?.frames,f=fs[index],sel=l<0?L.map((_,j)=>j):[l],left=64,right=Math.max(left+10,W-13),time=m.times.at(-1),X=t=>left+(right-left)*t/time;
 ctx.fillStyle="#101821";ctx.fillRect(0,0,W,H);ctx.font="12px system-ui";
 if(mode==="pressure-volume"){
  const low=Math.min(...sel.flatMap(j=>fs.map(x=>x.volume_ml[j]))),high=Math.max(...sel.flatMap(j=>fs.map(x=>x.volume_ml[j]))),ps=sel.flatMap(j=>fs.map(x=>x.pressure_trachea_Pa-x.pleural_pressure_Pa[j])),p0=Math.min(0,...ps),p1=Math.max(0,...ps),xmin=left,xmax=right,ymin=50,ymax=Math.max(55,H-44);
  const x=v=>xmin+(v-low)/Math.max(1e-8,high-low)*(xmax-xmin),y=v=>ymax-(v-p0)/Math.max(1e-8,p1-p0)*(ymax-ymin);
  ctx.strokeStyle="#34495b";ctx.lineWidth=1;for(let i=0;i<=4;i++){const pv=p0+(p1-p0)*i/4,v=low+(high-low)*i/4;ctx.beginPath();ctx.moveTo(xmin,y(pv));ctx.lineTo(xmax,y(pv));ctx.stroke();ctx.fillStyle="#a5becd";ctx.fillText(fmt(pv),4,y(pv)+4,left-9);ctx.fillText(fmt(v),Math.min(xmax-35,x(v)),H-23,45);}
  ctx.fillStyle="#d1dce5";ctx.fillText("Model tracheal − pleural pressure (Pa)",12,17,W-24);ctx.fillText("Model lobar gas volume (mL)",left,H-5,W-left-10);
  for(const [k,j] of sel.entries()){const pts=fs.map(v=>[x(v.volume_ml[j]),y(v.pressure_trachea_Pa-v.pleural_pressure_Pa[j])]);ctx.lineWidth=1.6;ctx.strokeStyle=ink[j];ctx.beginPath();pts.forEach(([u,v],n)=>n?ctx.lineTo(u,v):ctx.moveTo(u,v));ctx.stroke();ctx.fillStyle=ink[j];ctx.beginPath();ctx.arc(...pts[index],4,0,Math.PI*2);ctx.fill();ctx.fillText(L[j],12+k*(W-24)/sel.length,35,(W-24)/sel.length-4);}
  return;
 }
 const key=mode+":"+l,prior=traceCache.get(m),plots=prior?.key===key?prior.plots:[];
 const add=(label,series)=>plots.push({label,series});
 const trace=(rows,key)=>sel.map(j=>({name:L[j],color:ink[j],values:rows.map(x=>x[key][j])}));
 if(mode==="airflow"){
  if(!plots.length){add("Signed lobar flow · L/s",trace(fs,"flow_L_s"));add("Alveolar pressure · Pa",trace(fs,"alveolar_pressure_Pa"));add("Pleural pressure · Pa",trace(fs,"pleural_pressure_Pa"));if(m.hasR)add("Effective airway resistance · Pa·s/m³",trace(fs,"effective_resistance_Pa_s_m3"));}
 }else if(mode==="haemodynamics"&&cf){
  if(!plots.length){add("Regional pulmonary flow · L/min",trace(cf,"regional_perfusion_L_min"));add("Pulmonary resistance · Pa·s/m³",trace(cf,"vascular_resistance_Pa_s_m3"));add("Effective downstream pressure · Pa",trace(cf,"effective_downstream_pressure_Pa"));}
 }else if((mode==="vq-distribution"||mode==="gas-exchange")&&m.gas){
  const rs=m.gas.rows,rows=mode==="vq-distribution"?[["Fresh ventilation share (%)","ventilation_share_pct"],["Perfusion share (%)","perfusion_share_pct"],["V/Q source basis","V_Q_source"]]:[["Alveolar PO₂ (mmHg)","alveolar_PO2_mmHg"],["Alveolar PCO₂ (mmHg)","alveolar_PCO2_mmHg"],["O₂ uptake (mL/min)","O2_uptake_ml_min"],["CO₂ release (mL/min)","CO2_release_ml_min"]];
  const rowH=(H-12)/rows.length;rows.forEach(([label,key],i)=>{const top=5+i*rowH,y=top+32,bottom=top+rowH-8,v=rs.map(x=>x[key]),max=Math.max(.001,...v.filter(Number.isFinite)),slot=(W-22)/5;ctx.fillStyle="#c8d8e4";ctx.fillText(label+" · cycle mean",12,top+14,W-24);
   for(let j=0;j<5;j++){const x=11+j*slot,w=Math.max(2,slot-7),val=v[j],state=key==="V_Q_source"?rs[j].ratio_state:val===null?"undefined":"finite";ctx.globalAlpha=l<0||l===j?1:.35;ctx.fillStyle=ink[j];if(Number.isFinite(val))ctx.fillRect(x,bottom-(bottom-y)*val/max,w,Math.max(1,(bottom-y)*val/max));ctx.fillStyle="#dbe5ed";ctx.fillText(L[j],x,top+27,w);ctx.fillText(state==="unbounded"?"No Q":state==="undefined"?"—":fmt(val),x,bottom-3,w);ctx.globalAlpha=1;}
  });return;
 }
 if(!plots.length){ctx.fillStyle="#b9c9d8";ctx.fillText("No verified cardiopulmonary field for this result.",10,26,W-20);return;}
 if(prior?.key!==key){for(const p of plots){const v=p.series.flatMap(s=>s.values);p.lo=Math.min(0,...v);p.hi=Math.max(0,...v);}traceCache.set(m,{key,plots});}
 const rowH=(H-12)/plots.length;
 plots.forEach(({label,series:ss,lo,hi},i)=>{const top=5+i*rowH,y0=top+31,y1=Math.max(y0+2,top+rowH-10),Y=v=>y1-(v-lo)/Math.max(1e-12,hi-lo)*(y1-y0);
  ctx.fillStyle="#d1dce5";ctx.font="12px system-ui";ctx.fillText(label,10,top+12,W-20);ctx.font="10px system-ui";ctx.fillStyle="#9fb4c4";ctx.fillText(fmt(hi),4,y0+4,left-9);ctx.fillText(fmt(lo),4,y1,left-9);ctx.strokeStyle="#34495b";ctx.beginPath();ctx.moveTo(left,Y(0));ctx.lineTo(right,Y(0));ctx.stroke();
  const slot=(W-20)/ss.length;ss.forEach((s,j)=>{ctx.fillStyle=s.color;ctx.fillText(s.name+" "+fmt(s.values[index]),10+j*slot,top+25,slot-4);ctx.strokeStyle=s.color;ctx.lineWidth=1.6;ctx.beginPath();s.values.forEach((v,k)=>k?ctx.lineTo(X(m.times[k]),Y(v)):ctx.moveTo(X(m.times[k]),Y(v)));ctx.stroke();});
  ctx.strokeStyle="#e8eef2";ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(X(f.time_s),y0);ctx.lineTo(X(f.time_s),y1);ctx.stroke();
 });ctx.fillStyle="#9fb4c4";ctx.fillText("0 s",left,H-2);ctx.textAlign="right";ctx.fillText(fmt(time)+" s",right,H-2);ctx.textAlign="left";
}
function mountEvidence(host,m,{acinarSource=null,valid=()=>true,revalidateSource=null,onScenarioMap=null,loadMicroSource=null,revalidateMicroSource=null}={}){
 const e=(tag,t)=>{const n=document.createElement(tag);if(t!==undefined)n.textContent=t;return n;};
 const table=(heads,rows)=>{const box=e("div");box.className="dynamic-metrics";const tbl=e("table"),head=e("tr");heads.forEach(h=>head.append(e("th",h)));tbl.append(head);rows.forEach(a=>{const tr=e("tr");a.forEach((v,j)=>tr.append(e(j?"td":"th",String(v))));tbl.append(tr);});box.append(tbl);return box;};
 host.append(e("summary","Functional physiology · LL.11–15"),e("p","Published model fields, not observed regional physiology. The fixed lobar color map is a visualization of compartment values, not a CT voxel field. Right-endpoint integration matches the R6 time discretization; gas pressure and exchange are cycle means."));
 host.append(table(["Lobe","Inspired L/min","Expired L/min","Gas excursion mL","Net gas change mL"],m.regional.map(x=>[x.lobe,fmt(x.inspired_L_min),fmt(x.expired_L_min),fmt(x.gas_excursion_ml),fmt(x.net_gas_change_ml)])));
 if(m.gas){const g=m.gas;host.append(e("h4","Ventilation–perfusion distribution"),table(["Lobe","Fresh V L/min","Q L/min","V/Q","V share %","Q share %","V − Q share pp"],g.rows.map(x=>[x.lobe,fmt(x.fresh_ventilation_source_L_min),fmt(x.mean_perfusion_L_min),textValue(x.V_Q_source,x.ratio_state),fmt(x.ventilation_share_pct),fmt(x.perfusion_share_pct),fmt(x.share_difference_pp)])));
 host.append(e("p","V/Q uses source fresh-gas L/min, not dry STPD. No Q with positive V is unbounded; neither V nor Q is undefined. Share differences are descriptive, not a shunt or dead-space fraction."));
 host.append(table(["Lobe","Fresh dry STPD L/min","PAO₂ mmHg","PACO₂ mmHg","O₂ mL/min","CO₂ mL/min"],g.rows.map(x=>[x.lobe,fmt(x.fresh_ventilation_STPD_L_min),fmt(x.alveolar_PO2_mmHg),fmt(x.alveolar_PCO2_mmHg),fmt(x.O2_uptake_ml_min),fmt(x.CO2_release_ml_min)])));
 const totals=g.totals;host.append(e("h4","Whole-lung cycle averages"),table(["Model output","Value"],[["Fresh ventilation (source L/min)",fmt(totals.fresh_ventilation_source_L_min)],["Pulmonary perfusion (L/min)",fmt(totals.mean_pulmonary_flow_L_min)],["V/Q source basis",fmt(totals.V_Q_source)],["O₂ uptake (mL/min)",fmt(totals.O2_uptake_ml_min)],["CO₂ release (mL/min)",fmt(totals.CO2_release_ml_min)],["Mixed arterial O₂ content (mL/dL)",fmt(totals.mixed_arterial_O2_ml_dL)],["Mixed arterial CO₂ content (mL/dL)",fmt(totals.mixed_arterial_CO2_ml_dL)],["Equivalent arterial PO₂ (mmHg)",fmt(totals.equivalent_arterial_PO2_mmHg)],["Equivalent saturation (%)",fmt(100*totals.equivalent_arterial_saturation_fraction)],["O₂ delivery proxy (mL/min)",fmt(totals.oxygen_delivery_proxy_ml_min)]]));
 const inputs=e("details");inputs.append(e("summary","Explicit cardiopulmonary parameters"),e("pre",JSON.stringify(g.parameters,null,2)));host.append(inputs,e("p","Pulmonary circuit only; no systemic bronchial circulation, pulsatile blood flow, diffusion limitation, or oxygen feedback to breathing. Mixed arterial gas content is a model output, not measured blood gas."),...g.limitations.map(x=>e("p",x)));
 if(acinarSource&&globalThis.PulmoMultiscaleUI&&globalThis.PulmoAcinarModel){const micro=e("details");micro.append(e("summary","Open acinar-scale transfer model"));let mounted=false;micro.ontoggle=()=>{if(micro.open&&!mounted&&valid()){mounted=true;try{globalThis.PulmoMultiscaleUI.mountAcinar(micro,{boundaries:g,source:acinarSource,valid,embedded:true});}catch(err){micro.append(e("p","Acinar boundary unavailable: "+err.message));}}};host.append(micro);}
 if(acinarSource&&globalThis.PulmoMicroUI&&globalThis.PulmoMicrocirculation){const micro=e("details");micro.append(e("summary","Open pulmonary microcirculation"));let mounted=false;micro.ontoggle=()=>{if(micro.open&&!mounted&&valid()){mounted=true;try{const boundaries=PulmoMicrocirculation.fromR6(m,acinarSource);let gasBoundary=null;try{if(globalThis.PulmoMicroGas)gasBoundary=PulmoMicroGas.fromR6(m,acinarSource);}catch(_){/* Preserve vascular access when gas inputs cannot be verified. */}(globalThis.PulmoMicroLab||PulmoMicroUI).mount(micro,{boundaries,gasBoundary,loadSource:loadMicroSource,valid,onExport:revalidateMicroSource??revalidateSource,embedded:true});}catch(err){micro.append(e("p","Microvascular boundary unavailable: "+err.message));}}};host.append(micro);}
 if(acinarSource&&globalThis.PulmoExperimentUI){const path=e("details");path.append(e("summary","Open regional perturbation laboratory"));let mounted=false;path.ontoggle=()=>{if(path.open&&!mounted&&valid()){mounted=true;try{globalThis.PulmoExperimentUI.mountScenario(path,{boundaries:g,source:acinarSource,valid,onExport:revalidateSource,onMap:onScenarioMap});}catch(err){path.append(e("p","Regional boundary unavailable: "+err.message));}}};host.append(path);}
 }else host.append(e("p",m.cardioError?"Cardiopulmonary fields unavailable: "+m.cardioError:"No verified cardiopulmonary child in this result. Queue R6 Perfusion and gas exchange to unlock pulmonary perfusion, V/Q and gas exchange."));
 if(m.primary){const p=m.primary.energy;host.append(e("h4","Modeled mechanical energy balance · C.03"),e("p","Right-endpoint discrete pressure–volume work, joules per published cycle. Elastic storage change may be signed; implicit-step loss is numerical, not tissue dissipation. This is not measured respiratory muscle work."),table(["Contribution","J / cycle"],Object.entries(p).filter(([k,v])=>Number.isFinite(v)).map(([k,v])=>[k.replaceAll("_J","").replaceAll("_"," "),v.toExponential(4)])),table(["Lobe","Pleural drive J","Regional resistance J","Elastic change J","Implicit step J"],p.lobes.map(x=>[x.lobe,...[x.pleural_drive_J,x.regional_resistive_J,x.elastic_change_J,x.implicit_step_J].map(v=>v.toExponential(4))])));}else host.append(e("p","Full coupled equation and energy audit unavailable for this legacy or incomplete parameter contract; basic respiratory conservation checked."));
 const checks={...m.checks,...m.gas?.checks};host.append(e("h4","Recomputed numerical discrepancies"),table(["Check","Absolute maximum"],Object.entries(checks).map(([k,v])=>[k.replaceAll("_"," "),v===null?"Unavailable":v.toExponential(3)])),e("p","Discrepancies describe numerical consistency, not accuracy or clinical validation."));
}
return {build,field,paint,mountEvidence,textValue};
});
