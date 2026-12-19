/* R6 dynamic model review. Source mask voxels, not a medical surface renderer. */
(function(root,factory){const api=factory();if(typeof module==="object"&&module.exports)module.exports=api;else root.PulmoHostedDynamic=api;})(typeof globalThis!=="undefined"?globalThis:this,function(){
 const lobes=["LUL","LLL","RUL","RML","RLL"],colors=["#63c7e5","#497cbb","#e3bb6a","#cf806a","#bb8ecf"];
 const finite=(v,n)=>Array.isArray(v)&&v.length===n&&v.every(Number.isFinite);
 function displacement(z,knots,u){
  if(z<=knots[0])return u[0];if(z>=knots.at(-1))return u.at(-1);
  let i=0;while(z>knots[i+1])i++;
  return u[i]+(u[i+1]-u[i])*(z-knots[i])/(knots[i+1]-knots[i]);
 }
 function validate(d,assets,ct){
  const match=(name,sha)=>typeof sha==="string"&&assets.some(a=>a.group==="anatomy"&&a.name===name&&a.sha256===sha);
  if(d.schema!=="pulmo.dynamic-respiration-experiment/1"||!ct||ct!==d.ct_sha256||d.review!=="PENDING"||d.clinical_navigation_allowed!==false||!match("atlas/territories.json",d.territories_sha256)||!match("atlas/quality.json",d.atlas_quality_sha256)||!match("lung-model/lobes.nii.gz",d.lobes_mask_sha256)||JSON.stringify(d.lobes)!==JSON.stringify(lobes))throw Error("Dynamic model source identity mismatch");
  const g=d.source_geometry,k=g?.knots_superior_mm,f=d.last_cycle?.frames;
  if(g?.frame!=="RAS_MM"||!finite(k,13)||k.some((x,i)=>i&&x<=k[i-1])||!Array.isArray(f)||f.length<41||f.length>201)throw Error("Invalid motion geometry/time grid");
  for(const l of lobes){const s=g.source_mask_samples_ras_mm?.[l];if(!Array.isArray(s)||!s.length||s.length>600||s.some(p=>!finite(p,3)||p[2]<k[0]||p[2]>k.at(-1)))throw Error("Invalid source mask samples");}
  const last=d.last_cycle;if(!Number.isFinite(last.total_inspired_ml)||!Number.isFinite(last.total_expired_ml)||!Number.isFinite(last.net_volume_drift_ml)||!Number.isInteger(last.limited_frame_count)||last.limited_frame_count<0||last.limited_frame_count>f.length||lobes.some(l=>!Number.isFinite(last.summary?.[l]?.inspired_ml)))throw Error("Invalid cycle summary");
  for(let i=0;i<f.length;i++){const x=f[i],m=x.deformation;if(!Number.isFinite(x.time_s)||(i&&x.time_s<=f[i-1].time_s)||!Number.isFinite(x.total_flow_L_s)||!Number.isFinite(x.pressure_trachea_Pa)||!finite(x.flow_L_s,5)||!finite(x.volume_ml,5)||x.volume_ml.some(v=>v<=0)||!Number.isFinite(x.pressure_balance_residual_Pa)||!Number.isFinite(m?.max_abs_residual_fraction)||!finite(x.pleural_pressure_Pa,5)||!finite(x.alveolar_pressure_Pa,5)||!finite(m?.axial_displacement_mm,13)||!finite(m?.axial_strain,12)||!finite(m?.target_volume_fraction,5)||!finite(m?.achieved_voxel_center_volume_fraction,5)||!finite(m?.residual_fraction,5)||m.axial_displacement_mm.at(-1)!==0||m.axial_strain.some(s=>Math.abs(s)>.3500001)||!Number.isFinite(m.jacobian_min)||!Number.isFinite(m.jacobian_max)||m.jacobian_min<=0)throw Error("Invalid deformation frame");for(let j=0;j<12;j++){if(Math.abs((m.axial_displacement_mm[j+1]-m.axial_displacement_mm[j])/(k[j+1]-k[j])-m.axial_strain[j])>1e-6)throw Error("Inconsistent continuous displacement");}}
  return true;
 }
 function mount(host,d,valid,{surfaceFactory=null,cardiopulmonary=null}={}){
  const e=(tag,text)=>{const a=document.createElement(tag);if(text!==undefined)a.textContent=text;return a;};
  const wrap=e("section");wrap.className="dynamic-respiration";host.append(wrap);
  const isDisplay=d.surface_representation==="MASK_DERIVED_DISPLAY";
  const title=e("h3",cardiopulmonary?"Cardiopulmonary motion · research candidate":surfaceFactory?"Coupled 3D respiratory model · research candidate":"Dynamic respiratory model · research candidate"),note=e("p",surfaceFactory?(isDisplay?"Smoothed source-mask display surfaces follow the native-voxel-derived 3D motion map. Motion, tissue color and physiology are modeled or illustrative, not measured.":"Native lobar surfaces under a continuous 3D kinematic map. Motion and resistance are modeled, not measured."):"Native lobar mask samples under a continuous axial map. Not a registered breathing scan or deformed surface.");
  const controls=e("div");controls.className="dynamic-controls";
  const play=e("button","Play cycle"),reset=e("button","Reset view"),slider=e("input"),choice=e("select"),time=e("span");play.type=reset.type="button";slider.type="range";slider.min=0;slider.max=d.last_cycle.frames.length-1;slider.value=0;slider.setAttribute("aria-label","Cycle time frame");choice.setAttribute("aria-label","Selected lobe");for(const [i,l] of ["All lobes",...lobes].entries()){const o=e("option",l);o.value=i-1;choice.append(o);}const material=e("select"),zoomIn=e("button","Zoom +"),zoomOut=e("button","Zoom −");zoomIn.type=zoomOut.type="button";material.setAttribute("aria-label","Surface appearance");
  for(const [v,t] of [["tissue","Illustrative tissue"],["lobes","Lobar colors"]]){const o=e("option",t);o.value=v;material.append(o);}
  controls.append(play,reset,zoomIn,zoomOut,choice);if(surfaceFactory)controls.append(material);controls.append(slider,time);const baselineButton=e("button","Show source shape");baselineButton.type="button";baselineButton.setAttribute("aria-pressed","false");if(surfaceFactory)controls.append(baselineButton);
  const grid=e("div");grid.className="dynamic-grid";
  const anatomy=e("canvas"),trace=e("canvas");anatomy.width=720;anatomy.height=500;trace.width=720;trace.height=cardiopulmonary?650:500;
  for(const [cv,label] of [[anatomy,"Orbitable source lobar samples; selected frame"],[trace,"Last-cycle flow, pressure and volume traces"]]){cv.className="dynamic-canvas";cv.setAttribute("aria-label",label);grid.append(cv);}
  anatomy.classList.add("dynamic-orbit");if(surfaceFactory)anatomy.setAttribute("aria-label","Modeled lobar surface; drag to orbit, wheel to zoom");
  const legend=e("p");for(const [i,l] of lobes.entries()){const item=e("span","● "+l+"  ");item.className="dynamic-lobe-"+i;legend.append(item);}
  const metrics=e("div"),details=e("details");metrics.className="dynamic-metrics";details.append(e("summary","Model inputs, conservation and limitations"));
  const pre=e("pre",JSON.stringify(d.parameters,null,2));pre.className="dynamic-inputs";
  details.append(pre,...d.limitations.map(x=>e("p",x)));wrap.append(title,note,controls,grid,legend,metrics,details);
  const frames=d.last_cycle.frames,knots=d.source_geometry.knots_superior_mm,samples=d.source_geometry.source_mask_samples_ras_mm;
  const points=lobes.flatMap((l,i)=>samples[l].map(p=>({p,i}))),center=[0,1,2].map(j=>(Math.min(...points.map(q=>q.p[j]))+Math.max(...points.map(q=>q.p[j])))/2);
  const radius=Math.max(1,...points.map(q=>Math.hypot(...q.p.map((x,j)=>x-center[j]))))+Math.max(...frames.flatMap(f=>f.deformation.axial_displacement_mm.map(Math.abs)));
  let yaw=0,pitch=0,zoom=1,baseline=false,playing=false,raf=0,start=null,startIndex=0,drag=null;let surface=null;try{surface=surfaceFactory?surfaceFactory(anatomy):null;}catch(e){wrap.remove();throw e;}
  const fmt=v=>Number.isFinite(v)?v.toFixed(3):"—";
  function paint(){
   const i=Number(slider.value),f=frames[i],m=f.deformation,u=m.axial_displacement_mm,l=Number(choice.value);legend.hidden=!!surface&&material.value!=="lobes";time.textContent=fmt(f.time_s)+" s / "+fmt(frames.at(-1).time_s)+" s"+(m.fit_state==="LIMITED"?" · geometry fit limited":"");
   if(surface){surface.paint(f,l,yaw,pitch,zoom,baseline,material.value);}else{const c=anatomy.getContext("2d");c.fillStyle="#101821";c.fillRect(0,0,720,500);c.font="15px system-ui";c.fillStyle="#c1d9e7";c.fillText("RAS source samples · drag to orbit",18,26);
   const scale=210*zoom/radius,projected=[];
   for(const q of points){if(l>=0&&q.i!==l)continue;const [x,y,z]=q.p.map((p,j)=>p-center[j]);const zz=z+displacement(q.p[2],knots,u),xx=x*Math.cos(yaw)-y*Math.sin(yaw),yy=x*Math.sin(yaw)+y*Math.cos(yaw);projected.push([360+xx*scale,255-(zz*Math.cos(pitch)-yy*Math.sin(pitch))*scale,yy*Math.cos(pitch)+zz*Math.sin(pitch),q.i]);}
   projected.sort((a,b)=>a[2]-b[2]);for(const p of projected){c.fillStyle=colors[p[3]];c.globalAlpha=.72;c.fillRect(p[0]-1.5,p[1]-1.5,3,3);}c.globalAlpha=1;c.fillStyle="#a5becd";c.fillText("S superior · axial displacement only",18,478);}
   const t=trace.getContext("2d");t.fillStyle="#101821";t.fillRect(0,0,720,trace.height);t.font="14px system-ui";const duration=frames.at(-1).time_s;
   function plot(top,label,get,ink,zero=true){const v=frames.map(get),lo=zero?Math.min(...v,0):Math.min(...v),hi=zero?Math.max(...v,0):Math.max(...v),span=Math.max(1e-12,hi-lo),Y=x=>top+128-(x-lo)/span*102;
    t.fillStyle="#b6cfdd";t.fillText(label,18,top+14);t.fillText(fmt(hi),18,top+32);t.fillText(fmt(lo),18,top+132);t.strokeStyle="#304755";if(zero){t.beginPath();t.moveTo(90,Y(0));t.lineTo(690,Y(0));t.stroke();}t.strokeStyle=ink;t.lineWidth=2;t.beginPath();v.forEach((x,j)=>{const X=90+600*frames[j].time_s/duration;j?t.lineTo(X,Y(x)):t.moveTo(X,Y(x));});t.stroke();t.strokeStyle="#f0f3f5";t.lineWidth=1;t.beginPath();const X=90+600*f.time_s/duration;t.moveTo(X,top+20);t.lineTo(X,top+133);t.stroke();}
   const getFlow=x=>l<0?x.total_flow_L_s:x.flow_L_s[l],getVol=x=>l<0?x.volume_ml.reduce((a,b)=>a+b,0):x.volume_ml[l];
   const getPressure=x=>l<0?x.pressure_trachea_Pa:x.alveolar_pressure_Pa[l];const pressureLabel=l<0?"Tracheal pressure (Pa)":"Alveolar pressure (Pa)";
   plot(12,"Bulk flow (L/s) · "+fmt(getFlow(f)),getFlow,"#57bddc");plot(166,pressureLabel+" · "+fmt(getPressure(f)),getPressure,"#ba9fea");plot(320,"Model gas volume (mL) · "+fmt(getVol(f)),getVol,"#e4b56d",false);if(cardiopulmonary){const getQ=x=>{const row=cardiopulmonary.results.frames[frames.indexOf(x)];return l<0?row.pulmonary_flow_L_min:row.regional_perfusion_L_min[l];};plot(474,"Pulmonary perfusion (L/min) · "+fmt(getQ(f)),getQ,"#8ac3ba",false);}
   t.fillStyle="#a5becd";t.fillText("0 s",90,trace.height-15);t.fillText(fmt(duration)+" s",630,trace.height-15);
   const table=e("table"),tr=e("tr");for(const h of ["Lobe","Flow L/s","Gas mL","Target Δ%","Mapped Δ%","Residual pp","Inspired mL",...(surface?["Resistance ratio"]:[])])tr.append(e("th",h));table.append(tr);
   for(const [j,name] of lobes.entries()){if(l>=0&&l!==j)continue;const row=e("tr");for(const v of [name,fmt(f.flow_L_s[j]),fmt(f.volume_ml[j]),fmt(100*m.target_volume_fraction[j]),fmt(100*m.achieved_voxel_center_volume_fraction[j]),fmt(100*m.residual_fraction[j]),fmt(d.last_cycle.summary[name].inspired_ml),...(surface?[fmt(f.resistance_ratio[j])]:[])])row.append(e("td",v));table.append(row);}
   metrics.replaceChildren(e("p","Jacobian "+fmt(m.jacobian_min)+"–"+fmt(m.jacobian_max)+" · max fit residual "+fmt(100*m.max_abs_residual_fraction)+" pp · pressure residual "+fmt(f.pressure_balance_residual_Pa)+" Pa"),table,e("p","Last cycle: inspired "+fmt(d.last_cycle.total_inspired_ml)+" mL · expired "+fmt(d.last_cycle.total_expired_ml)+" mL · net drift "+fmt(d.last_cycle.net_volume_drift_ml)+" mL · limited frames "+d.last_cycle.limited_frame_count+"/"+frames.length));
   if(cardiopulmonary){const row=cardiopulmonary.results.frames[i],mean=l<0?cardiopulmonary.results.totals:cardiopulmonary.results.lobes[lobes[l]];metrics.prepend(e("p","Instantaneous perfusion "+fmt(l<0?row.pulmonary_flow_L_min:row.regional_perfusion_L_min[l])+" L/min · cycle-mean V/Q "+fmt(mean.V_Q_source)+" · cycle-mean O₂ uptake "+fmt(mean.O2_uptake_ml_min)+" mL/min · CO₂ release "+fmt(mean.CO2_release_ml_min)+" mL/min"));}
   if(surface)metrics.prepend(e("p","Coupling iterations "+f.coupling_iterations+" · radial displacement bound "+fmt(m.radial_wall_bound_mm)+" mm · inferior displacement "+fmt(m.inferior_displacement_mm)+" mm"+(baseline?" · source shape displayed; numerical values still selected modeled frame":"")));
  }
  function stop(){playing=false;cancelAnimationFrame(raf);play.textContent="Play cycle";start=null;}
  function tick(now){if(!playing||!wrap.isConnected||!valid()){stop();return;}if(start===null)start=now;const elapsed=(now-start)/1000+frames[startIndex].time_s;const duration=frames.at(-1).time_s;const next=Math.min(frames.length-1,Math.floor(elapsed/duration*(frames.length-1)));if(Number(slider.value)!==next){slider.value=next;paint();}if(elapsed>=duration){stop();return;}raf=requestAnimationFrame(tick);}
  play.onclick=()=>{if(playing){stop();return;}if(Number(slider.value)===frames.length-1)slider.value=0;startIndex=Number(slider.value);playing=true;play.textContent="Pause";raf=requestAnimationFrame(tick);};
  slider.oninput=()=>{stop();paint();};choice.onchange=paint;material.onchange=paint;zoomIn.onclick=()=>{zoom=Math.min(3,zoom*1.25);paint();};zoomOut.onclick=()=>{zoom=Math.max(.4,zoom/1.25);paint();};reset.onclick=()=>{yaw=pitch=0;zoom=1;paint();};baselineButton.onclick=()=>{baseline=!baseline;baselineButton.setAttribute("aria-pressed",String(baseline));baselineButton.textContent=baseline?"Show modeled shape":"Show source shape";paint();};anatomy.onwheel=x=>{x.preventDefault();zoom=Math.max(.4,Math.min(3,zoom*Math.exp(-x.deltaY*.001)));paint();};
  anatomy.onpointerdown=x=>{drag=[x.clientX,x.clientY];anatomy.setPointerCapture(x.pointerId);};anatomy.onpointermove=x=>{if(!drag)return;yaw+=(x.clientX-drag[0])*.009;pitch=Math.max(-1.5,Math.min(1.5,pitch+(x.clientY-drag[1])*.009));drag=[x.clientX,x.clientY];paint();};anatomy.onpointerup=anatomy.onpointercancel=anatomy.onlostpointercapture=()=>{drag=null;};const resized=()=>{if(wrap.isConnected&&valid())paint();};window.addEventListener("resize",resized);const observer=new MutationObserver(()=>{if(!wrap.isConnected){stop();surface?.clear();window.removeEventListener("resize",resized);observer.disconnect();}});observer.observe(host,{childList:true});paint();
 }
 return {displacement,validate,mount};
});

