/* DT.08.6 reference playback. Geometry is an explicit compartment schematic.
   All quantities are sampled from the accepted DT.08.5 solver, never CT. */
import {referenceLobes,deformLobe} from './dt08-reference-anatomy.mjs';
import {LOBES,PROFILE} from './dt08-coupled-network.mjs';
const need=(ok,msg)=>{if(!ok)throw Error(msg)};
const finite=Number.isFinite;
const fields=['lung_volume_L','airflow_L_s','pleural_cmH2O','PA_mmHg','SA_mmHg','RV_ml','LV_ml','PaO2_mmHg','PaCO2_mmHg','cardiac_output_L_min'];
const regional=['gas_volume_L','airflow_L_s','capillary_blood_ml','perfusion_L_min','arterial_inflow_L_min','alveolar_PO2_mmHg','alveolar_PCO2_mmHg','capillary_PO2_mmHg','capillary_PCO2_mmHg','recruitment'];
export function acceptedSeries(r){
 need(r?.profile===PROFILE&&r.origin==='MANUFACTURED_REFERENCE_ONLY'&&r.numerical_acceptance===true&&r.source_graph_used===false&&r.clinical_validated===false,'Accepted manufactured reference required');
 const out={};
 for(const k of ['baseline','perturbation']){
  const pair=r[k],fine=pair?.fine,frames=fine?.frames;
  need(pair?.step_converged&&pair?.cycle_stable&&Array.isArray(frames)&&frames.length>=2&&frames.length<=1000&&fine.step_s===.001,'Verified fine reference frames required');
  need(frames[0].time_s===0&&Math.abs(frames.at(-1).time_s-fine.display_duration_s)<1e-8,'Invalid time coverage');
  frames.forEach((f,i)=>{
   need(finite(f.time_s)&&(!i||f.time_s>frames[i-1].time_s)&&fields.every(x=>finite(f[x]))&&f.lung_volume_L>0,'Invalid global frame');
   need(Array.isArray(f.lobes)&&f.lobes.length===5&&f.lobes.every((l,j)=>l.lobe===LOBES[j]&&regional.every(x=>finite(l[x]))&&l.gas_volume_L>0&&l.capillary_blood_ml>0),'Invalid regional frame');
   need(Math.abs(f.lobes.reduce((s,l)=>s+l.gas_volume_L,0)-f.lung_volume_L)<1e-7&&Math.abs(f.lobes.reduce((s,l)=>s+l.airflow_L_s,0)-f.airflow_L_s)<1e-7,'Regional frame closure failed');
  });
  out[k]=frames;
 }
 need(out.baseline.length===out.perturbation.length&&out.baseline.every((f,i)=>Math.abs(f.time_s-out.perturbation[i].time_s)<1e-9),'Mismatched reference clocks');
 return out;
}
export function frameIndex(frames,t){
 need(finite(t)&&frames.length>0,'Invalid playback time');
 let lo=0,hi=frames.length-1;
 while(lo<hi){const m=Math.ceil((lo+hi)/2);if(frames[m].time_s<=t)lo=m;else hi=m-1;}
 return lo;
}
const el=(tag,text)=>{const e=document.createElement(tag);if(text!==undefined)e.textContent=text;return e};
const select=(label,items)=>{const l=el('label',label+' '),s=el('select');s.setAttribute('aria-label',label);for(const [v,t] of items){const o=el('option',t);o.value=v;s.append(o);}l.append(s);return [l,s]};
const button=t=>{const b=el('button',t);b.type='button';return b};
const fmt=(x,d=2)=>x.toFixed(d);
// Orthographic projection of dimensionless five-compartment ellipsoids. This
// is a 3D schematic, not reconstructed lung, motion field or vascular geometry.
const centers=[[-.95,.65,0],[-.95,-.57,.02],[.95,.82,0],[1.02,-.04,.10],[.95,-.90,0]];
const radii=[[.73,.69,.48],[.78,.72,.56],[.73,.59,.48],[.65,.32,.49],[.79,.65,.56]];
const TAU=Math.PI*2;
function point(c,r,u,v,s){return [c[0]+s*r[0]*Math.sin(u)*Math.cos(v),c[1]+s*r[1]*Math.cos(u),c[2]+s*r[2]*Math.sin(u)*Math.sin(v)];}
function renderSchematic(canvas,frame,initial,angle,mode,focus,scales,shape){
 const ctx=canvas.getContext('2d');if(!ctx)return;
 const w=canvas.width,h=canvas.height,scale=Math.min(w/5.9,h/4.5),ca=Math.cos(angle),sa=Math.sin(angle),pitch=.19;
 const project=p=>{const x=p[0]*ca+p[2]*sa,z=-p[0]*sa+p[2]*ca,y=p[1]*Math.cos(pitch)-z*Math.sin(pitch);return [w/2+x*scale,h*.52-y*scale,p[1]*Math.sin(pitch)+z*Math.cos(pitch)]};
 ctx.fillStyle='#161b1f';ctx.fillRect(0,0,w,h);
 const faces=[],anatomical=shape==='anatomical',anchors=anatomical?referenceLobes.map(l=>l.center):centers;
 const field={air:'airflow_L_s',artery:'arterial_inflow_L_min',blood:'perfusion_L_min',gas:'alveolar_PO2_mmHg'}[mode],values=frame.lobes.map(l=>l[field]);
 const max=scales[field];
 frame.lobes.forEach((l,i)=>{
  const growth=Math.cbrt(l.gas_volume_L/initial.lobes[i].gas_volume_L);
  const c=centers[i],r=radii[i],v=values[i],frac=Math.min(1,Math.abs(v)/max);
  const rgb=mode==='air'?(v>=0?[73,167,168]:[192,134,88]):mode==='artery'?[105,142,201]:mode==='blood'?[184,80,89]:[92,157,184];
  if(anatomical){
   const geom=referenceLobes[i],vertices=deformLobe(geom,l.gas_volume_L/initial.lobes[i].gas_volume_L);
   for(const ids of geom.faces){
    const q=ids.map(j=>project(vertices[j])),[a,b,c]=q,ux=b[0]-a[0],uy=b[1]-a[1],uz=(b[2]-a[2])*scale,vx=c[0]-a[0],vy=c[1]-a[1],vz=(c[2]-a[2])*scale;
    const nx=uy*vz-uz*vy,ny=uz*vx-ux*vz,nz=ux*vy-uy*vx,mag=Math.hypot(nx,ny,nz)||1,light=.62+.36*Math.abs((-.25*nx-.3*ny+.918*nz)/mag),color=rgb.map(x=>Math.round(x*light*(.55+.45*frac)));
    faces.push({q,depth:q.reduce((s,p)=>s+p[2],0)/3,color,selected:i===focus});
   }
   return;
  }
  for(let a=0;a<14;a++)for(let b=0;b<24;b++){
   const q=[[a,b],[a+1,b],[a+1,b+1],[a,b+1]].map(([u,v])=>project(point(c,r,u*Math.PI/14,v*TAU/24,growth)));
   const depth=q.reduce((s,p)=>s+p[2],0)/4,light=.62+.28*(1-a/14)+.13*Math.cos(b*TAU/24+angle);
   const color=rgb.map(x=>Math.round(Math.max(0,Math.min(255,x*light*(.55+.45*frac)))));
   faces.push({q,depth,color,selected:i===focus});
  }
 });
 faces.sort((a,b)=>a.depth-b.depth);
 for(const {q,color,selected} of faces){ctx.beginPath();q.forEach((p,i)=>i?ctx.lineTo(p[0],p[1]):ctx.moveTo(p[0],p[1]));ctx.closePath();ctx.fillStyle='rgb('+color.join(',')+')';ctx.fill();ctx.strokeStyle=selected?'rgba(234,232,218,.22)':'rgba(255,255,255,.025)';ctx.lineWidth=.5;ctx.stroke();}
 // The tree lines are a schematic projection of common trunk/terminal
 // values; no anatomical branch locations or resolved velocity are claimed.
 if(mode!=='gas'){
  const root=project([0,1.9,.45]),junction=project([0,1.4,.36]);
  const color=mode==='air'?'#9ecec6':mode==='artery'?'#82a9e3':'#e69a9d';
  function segment(a,b,v){
   ctx.strokeStyle=color;ctx.fillStyle=color;ctx.globalAlpha=.72;ctx.lineWidth=1+3*Math.min(1,Math.abs(v)/max);ctx.beginPath();ctx.moveTo(a[0],a[1]);ctx.lineTo(b[0],b[1]);ctx.stroke();
   if(Math.abs(v)>1e-8){const dx=b[0]-a[0],dy=b[1]-a[1],f=v>0?1:-1,ang=Math.atan2(dy*f,dx*f),x=(a[0]+b[0])/2,y=(a[1]+b[1])/2;ctx.beginPath();ctx.moveTo(x+7*Math.cos(ang),y+7*Math.sin(ang));ctx.lineTo(x-4*Math.cos(ang-.65),y-4*Math.sin(ang-.65));ctx.lineTo(x-4*Math.cos(ang+.65),y-4*Math.sin(ang+.65));ctx.closePath();ctx.fill();}ctx.globalAlpha=1;
  }
  const sign=mode==='blood'?-1:1;
  segment(root,junction,sign*values.reduce((s,v)=>s+v,0));
  anchors.forEach((c,i)=>segment(junction,project([c[0]*.72,c[1]+.15,c[2]+.57]),sign*values[i]));
 }
 ctx.font='600 14px system-ui';ctx.textAlign='center';
 for(let i=0;i<5;i++){const p=project(anchors[i]);ctx.fillStyle='#f8f3e8';ctx.fillText(LOBES[i],p[0],p[1]);ctx.font='12px system-ui';ctx.fillText(fmt(values[i],2),p[0],p[1]+17);ctx.font='600 14px system-ui';}
 ctx.textAlign='left';ctx.fillStyle='#d5dadb';ctx.font='13px system-ui';ctx.fillText((anatomical?'Manufactured lobar envelopes · ':'Manufactured compartments · ')+(mode==='air'?'signed airflow (L/s)':mode==='artery'?'signed arterial inflow (L/min)':mode==='blood'?'signed venous outflow (L/min)':'alveolar PO₂ (mmHg)'),16,24);
}
export function mountLivingPlayback(host,r,active=()=>true){
 const data=acceptedSeries(r),scales=Object.fromEntries(['airflow_L_s','arterial_inflow_L_min','perfusion_L_min','alveolar_PO2_mmHg'].map(k=>[k,Math.max(.001,...[...data.baseline,...data.perturbation].flatMap(f=>f.lobes.map(l=>Math.abs(l[k]))))])),panel=el('section');panel.className='dt08-living-playback';host.append(panel);
 panel.append(el('h4','DT.08.6 · Living reference playback'),el('p','Five manufactured lobar envelopes with schematic fissures; switch to ellipsoidal compartments for comparison. Anisotropic visual scaling preserves each solver gas-volume ratio, not tissue mechanics or fissure contact. Colour scales are shared across runs. Arrows are schematic terminal flow, not resolved CFD or patient deformation.'));
 const [caseLabel,which]=select('Playback scenario',[['baseline','Baseline'],['perturbation','Perturbation']]);
 const [modeLabel,mode]=select('Regional field',[['air','Airflow (signed)'],['artery','Arterial inflow'],['blood','Venous outflow'],['gas','Alveolar PO₂']]);
 const [shapeLabel,shape]=select('Geometry',[['anatomical','Lobar envelope'],['compartments','Compartments']]);
 const [focusLabel,focus]=select('Inspect lobe',LOBES.map((l,i)=>[i,l]));focus.value=String(LOBES.indexOf(r.config.lobe));
 const play=button('Play'),range=el('input');range.type='range';range.min='0';range.max=String(data.baseline.length-1);range.step='1';range.value='0';range.setAttribute('aria-label','Simulation frame');
 const [speedLabel,speed]=select('Playback speed',[[.5,'0.5×'],[1,'1×'],[2,'2×']]);speed.value='1';
 const orbit=el('input');orbit.type='range';orbit.min='-180';orbit.max='180';orbit.value='0';orbit.step='1';orbit.setAttribute('aria-label','Orbit angle');
 const orbitLabel=el('label','Orbit ');orbitLabel.append(orbit);
 const clock=el('output'),cv=el('canvas'),trace=el('canvas');cv.width=720;cv.height=470;cv.className='dynamic-canvas';cv.setAttribute('aria-label','3D reference compartment projection');trace.width=720;trace.height=124;trace.className='dynamic-canvas';trace.setAttribute('aria-label','Lung volume and synchronized time marker');
 const details=el('p'),regional=el('p'),control=el('div');control.append(caseLabel,modeLabel,shapeLabel,focusLabel,play,range,clock,speedLabel,orbitLabel);panel.append(control,cv,trace,details,regional);
 let animation=0,previous=0,elapsed=0,playing=false;
 const series=()=>data[which.value],alive=()=>panel.isConnected&&active();
 function draw(){
  if(!alive()){stop();return;}
  const frames=series(),i=Number(range.value),f=frames[i],j=Number(focus.value),l=f.lobes[j];
  clock.textContent=fmt(f.time_s)+' / '+fmt(frames.at(-1).time_s)+' s';
  renderSchematic(cv,f,data.baseline[0],Number(orbit.value)*Math.PI/180,mode.value,j,scales,shape.value);
  details.textContent='Lung volume '+fmt(f.lung_volume_L,3)+' L · PA '+fmt(f.PA_mmHg)+' mmHg · PaO₂ '+fmt(f.PaO2_mmHg)+' mmHg · PaCO₂ '+fmt(f.PaCO2_mmHg)+' mmHg · LV outflow (instantaneous) '+fmt(f.cardiac_output_L_min)+' L/min equivalent · Mean cardiac output '+fmt(r[which.value].fine.summary.mean_cardiac_output_L_min)+' L/min';
  regional.textContent=l.lobe+' · Gas volume '+fmt(l.gas_volume_L,3)+' L · Airflow '+fmt(l.airflow_L_s,3)+' L/s · Capillary blood '+fmt(l.capillary_blood_ml)+' mL · Arterial inflow '+fmt(l.arterial_inflow_L_min)+' L/min · Venous outflow '+fmt(l.perfusion_L_min)+' L/min · Alveolar PO₂ '+fmt(l.alveolar_PO2_mmHg)+' mmHg';
  const c=trace.getContext('2d');if(c){const w=trace.width,h=trace.height,tmax=frames.at(-1).time_s,all=[...data.baseline,...data.perturbation].map(x=>x.lung_volume_L),min=Math.min(...all),span=Math.max(1e-9,Math.max(...all)-min),x=t=>14+t/tmax*(w-28),y=v=>h-18-(v-min)/span*(h-42);c.fillStyle='#161b1f';c.fillRect(0,0,w,h);for(const [series,color] of [[data.baseline,'#a4b2b4'],[data.perturbation,'#df9f70']]){c.beginPath();series.forEach((f,i)=>i?c.lineTo(x(f.time_s),y(f.lung_volume_L)):c.moveTo(x(f.time_s),y(f.lung_volume_L)));c.strokeStyle=color;c.lineWidth=1.6;c.stroke();}c.strokeStyle='#f8f3e8';c.beginPath();c.moveTo(x(f.time_s),20);c.lineTo(x(f.time_s),h-10);c.stroke();c.fillStyle='#e3e3df';c.font='12px system-ui';c.fillText('Volume (L) · baseline grey / perturbation amber',14,14);}
 }
 function stop(){playing=false;if(animation)cancelAnimationFrame(animation);animation=0;play.textContent='Play';}
 function tick(ts){if(!playing||!alive()){stop();return;}elapsed+=previous?Math.min(.25,(ts-previous)/1000)*Number(speed.value):0;previous=ts;const frames=series();range.value=String(frameIndex(frames,elapsed));draw();if(elapsed>=frames.at(-1).time_s){stop();return;}animation=requestAnimationFrame(tick);}
 play.onclick=()=>{if(playing){stop();return;}if(Number(range.value)===series().length-1)range.value='0';elapsed=series()[Number(range.value)].time_s;previous=0;playing=true;play.textContent='Pause';animation=requestAnimationFrame(tick);};
 range.oninput=()=>{stop();draw();};which.onchange=()=>{stop();draw();};shape.onchange=mode.onchange=focus.onchange=orbit.oninput=draw;
 draw();return {stop};
}
