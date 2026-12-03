/* Shared authored floor plan in the existing procedural renderer.
 * Reference-only campus. No second renderer, private case transfer or XR session.
 */
(function(root){"use strict";
const registry={"schema":"pulmo.xr-laboratory-framework/1","version":"2.0-draft","units":"m","frame":{"up":"+Y","floorY":0,"right":"+X","rear":"-Z","scale":1},"bounds":{"x":[-8,8],"z":[-8,8]},"ceilingM":2.85,"clearanceM":0.35,"portalWidthM":1.8,"entry":"entrance","hub":"hub","spaces":[{"id":"hub","name":"Central scientific hub","bounds":{"x":[-8,8],"z":[-1.5,1.5]},"functions":["case selection","research workflow navigation","session status"],"stations":[{"id":"hub","position":[0,0,0]},{"id":"entrance","position":[-7,0,0]}]},{"id":"anatomy","name":"Anatomical sciences","bounds":{"x":[-8,-0.5],"z":[-8,-1.5]},"portal":{"center":[-4.25,0,-1.5],"axis":"z"},"station":{"id":"anatomy","position":[-4.25,0,-3.25]},"functions":["CT sections","source-bound anatomy","morphometry","segmentation review"]},{"id":"physiology","name":"Computational physiology","bounds":{"x":[0.5,8],"z":[-8,-1.5]},"portal":{"center":[4.25,0,-1.5],"axis":"z"},"station":{"id":"physiology","position":[4.25,0,-3.25]},"functions":["airflow","haemodynamics","solid mechanics","fluid-structure interaction","numerical evidence"]},{"id":"intervention","name":"Interventional sciences","bounds":{"x":[-8,-0.5],"z":[1.5,8]},"portal":{"center":[-4.25,0,1.5],"axis":"z"},"station":{"id":"intervention","position":[-4.25,0,3.25]},"functions":["bronchoscopy","EBUS","procedural research"]},{"id":"engineering","name":"Biomedical engineering","bounds":{"x":[0.5,8],"z":[1.5,8]},"portal":{"center":[4.25,0,1.5],"axis":"z"},"station":{"id":"engineering","position":[4.25,0,3.25]},"functions":["instrument calibration","contact mechanics","device simulation","hardware integration"]}],"navigation":{"nodes":[{"id":"entrance","position":[-7,0,0]},{"id":"hub","position":[0,0,0]},{"id":"west-junction","position":[-4.25,0,0]},{"id":"east-junction","position":[4.25,0,0]},{"id":"anatomy","position":[-4.25,0,-3.25]},{"id":"physiology","position":[4.25,0,-3.25]},{"id":"intervention","position":[-4.25,0,3.25]},{"id":"engineering","position":[4.25,0,3.25]}],"edges":[["entrance","west-junction"],["west-junction","hub"],["hub","east-junction"],["west-junction","anatomy"],["west-junction","intervention"],["east-junction","physiology"],["east-junction","engineering"]]},"constraints":{"noDecorativeDoors":true,"stationPlacement":"inside assigned space; outside reserved circulation clearance","physics":"explicit author-reviewed virtual boundaries; never substitute for physical guardian","caseData":"authenticated and hash-bound; no case payloads in URLs or static assets","presentation":{"vr":"authored laboratory","mr":"local anchored workbench, never full opaque virtual shell","desktop":"same scientific case and workflow"}}};
// EQ01: equipment envelopes are contained by existing collision-registered benches.
const equipmentSpecs=Object.freeze({
 anatomy:{id:"ANAT-01",label:"ANATOMICAL REVIEW",kind:"dual-display",width:1.65,depth:.54},
 physiology:{id:"PHYS-01",label:"R3 PHYSIOLOGY",kind:"monitor-array",width:1.65,depth:.54},
 engineering:{id:"ENG-01",label:"MECHANICAL BENCHMARKS",kind:"test-bench",width:1.65,depth:.54},
 intervention:{id:"INT-01",label:"PROCEDURE CONSOLE",kind:"procedure-terminal",width:1.65,depth:.54}
});
function equipmentPlan(G){
 const ids=new Set();
 return G.furniture.map(b=>{
  const s=equipmentSpecs[b.zone];
  if(!s||ids.has(s.id)||![b.x,b.z,b.w,b.d,b.h].every(Number.isFinite)||s.width>b.w||s.depth>b.d)throw Error("Invalid equipment envelope");
  ids.add(s.id);
  return Object.freeze({...s,zone:b.zone,x:b.x,z:b.z,y:b.h,facing:b.z<0?0:Math.PI,source:"REFERENCE_STATION",interactive:false});
 });
}
// EQ02: only source-derived reference measurements; no fabricated CT.
function anatomyRows(q){
 if(!q||q.source!=="SYNTHETIC_REFERENCE"||q.clinicalValidated!==false||![q.lengthMm,q.proximalDiameterMm,q.distalDiameterMm,q.generation,q.children].every(Number.isFinite))return [["REFERENCE ANATOMY","Measurements unavailable"],["IMAGE REVIEW","No authenticated CT loaded"]];
 return [[String(q.name),"Generation "+q.generation,"Centreline  "+q.lengthMm.toFixed(2)+" mm","Proximal  "+q.proximalDiameterMm.toFixed(2)+" mm","Distal  "+q.distalDiameterMm.toFixed(2)+" mm"],["SOURCE GEOMETRY","Child branches  "+q.children,"Authored reference scale","No authenticated CT loaded"]];
}
// EQ03: sampled solver history, never generated waveform data.
function physiologyHistory(previous,q,limit=120){
 if(!q||q.source!=="ASSUMED_R3_LINEAR_RC"||q.clinicalValidated!==false||![q.timeS,q.pressurePa,q.flowLs,q.volumeMl,q.residualLs].every(Number.isFinite)||q.timeS<0)return [];
 const sample={timeS:q.timeS,pressurePa:q.pressurePa,flowLs:q.flowLs,volumeMl:q.volumeMl,residualLs:q.residualLs};
 const last=previous[previous.length-1];
 const base=last&&sample.timeS<last.timeS?[]:last&&sample.timeS===last.timeS?previous.slice(0,-1):previous;
 return [...base,sample].slice(-limit);
}
// EQ04: read-only manufactured benchmark results, never device calibration.
function engineeringRows(q){
 const names={linear:"LINEAR FEM",normal:"NORMAL CONTACT",friction:"FRICTION",elastica:"NONLINEAR ELASTICA",channel:"CURVED CHANNEL"};
 if(!q||q.source!=="MANUFACTURED_BENCHMARK"||q.clinicalValidated!==false||q.hardwareCommand!==false||!Object.hasOwn(names,q.kind)||!Array.isArray(q.rows)||q.rows.length!==3||!q.rows.every(r=>Array.isArray(r)&&r.length===2&&r.every(v=>typeof v==="string")))return ["MECHANICAL BENCHMARKS","Select a benchmark in the room console","No measured device properties"];
 return [names[q.kind],...q.rows.map(([k,v])=>k+"  "+v),"Manufactured mathematical fixture"];
}
// EQ05: only a fresh, successfully restored endoscopy render may be displayed.
function interventionState(q){
 const enabled=Boolean(q&&q.active===true&&q.zone==="intervention"&&q.mode==="procedure"&&q.tracking===true);
 const primaryOnly=enabled&&q.primaryMonitorOnly===true;
 const live=enabled&&!primaryOnly&&q.fresh===true&&q.status==="live"&&Number.isInteger(q.frames)&&q.frames>0;
 return {live,status:!enabled?"PROCEDURE INACTIVE":primaryOnly?"PRIMARY ENDOSCOPY MONITOR":live?"LIVE REFERENCE ENDOSCOPY":q.status==="unavailable"?"VIDEO UNAVAILABLE":"AWAITING FRESH FRAME",patient:enabled&&q.patient===true?"REFERENCE PATIENT ACTIVE":"REFERENCE PATIENT NOT ACTIVE",shaft:enabled&&typeof q.shaft==="string"?q.shaft:"UNAVAILABLE"};
}
// EQ06: wall-mounted hub terminal; no new floor obstruction or private data.
const hubTerminal=Object.freeze({id:"HUB-01",zone:"hub",kind:"wall-directory",x:0,y:1.55,z:-1.40,width:.94,height:.72,facing:0});
function hubRows(q){
 const active=Boolean(q&&q.active===true&&q.tracking===true);
 const zone=active&&registry.spaces.some(s=>s.id===q.zone)?q.zone:null;
 const count=active&&Number.isInteger(q.transfers)&&q.transfers>=0?q.transfers:null;
 return {directory:registry.spaces.filter(s=>s.id!=="hub").map(s=>({id:s.id,name:s.name})),status:active?"REFERENCE SESSION ACTIVE":"SESSION UNAVAILABLE",zone:zone||"Unavailable",transfers:count,caseStatus:"Authenticated case selection not connected"};
}
// EQ07: explicit zone-scoped pointer controls; all computation remains in original dispatcher.
const equipmentActions=Object.freeze({
 anatomy:[["morph-prev","PREVIOUS BRANCH"],["morph-next","NEXT BRANCH"]],
 physiology:[["physics-reset","RESET R3"]],
 engineering:[["bench-linear","LINEAR FEM"],["bench-normal","CONTACT"],["bench-friction","FRICTION"],["bench-elastica","ELASTICA"],["bench-channel","CURVED CHANNEL"]],
 intervention:[["procedure","OPEN BRONCHOSCOPY"]],
 hub:registry.spaces.filter(s=>s.id!=="hub").map(s=>["campus-"+s.id,s.name])
});
function equipmentAllowed(zone,action,context){
 return Boolean(context&&context.active===true&&context.tracking===true&&context.pending===false&&context.mode==="anatomy"&&equipmentActions[zone]?.some(a=>a[0]===action));
}
function equipmentRegions(zone){
 const actions=equipmentActions[zone]||[];
 if(zone==="hub")return actions.map(([id,label],i)=>({id,label,u:35/1024,v:(100+i*95)/784,w:954/1024,h:72/784}));
 return actions.map(([id,label],i)=>({id,label,u:(i+.05)/actions.length,v:.08,w:.9/actions.length,h:.84}));
}
function create(T,parent){
 const G=root.PulmoLaboratoryLayout.make(registry),group=new T.Group();group.name="Shared reference campus";group.visible=false;parent.add(group);
 const mat=c=>new T.MeshStandardMaterial({color:c,roughness:.85}),wall=mat(0xb5bec3),floor=mat(0x7b858a),ceiling=mat(0xa4adb1),bench=mat(0x46545c),top=mat(0x929fa6),trim=mat(0x465e6b),light=new T.MeshBasicMaterial({color:0xe7edf0});
 const unit=new T.BoxGeometry(1,1,1),batches=new Map(),hostedLabels=[];
 function box(m,x,y,z,w,h,d){if(!batches.has(m))batches.set(m,[]);batches.get(m).push([x,y,z,w,h,d]);}
 function sign(text,x,y,z,rot,w=2.4,h=.28){const c=document.createElement("canvas");c.width=1024;c.height=160;const g=c.getContext("2d");g.fillStyle="#26343c";g.fillRect(0,0,1024,160);g.fillStyle="#ecf2f5";g.font="500 46px system-ui";g.textAlign="center";g.textBaseline="middle";g.fillText(text,512,80,980);const tex=new T.CanvasTexture(c);tex.encoding=T.sRGBEncoding;const o=new T.Mesh(new T.PlaneGeometry(w,h),new T.MeshBasicMaterial({map:tex}));o.position.set(x,y,z);o.rotation.y=rot;group.add(o);return o;}
 for(const b of G.walls)box(b.kind==="lintel"?trim:wall,b.x,b.y,b.z,b.w,b.h,b.d);
 for(const s of registry.spaces){const {x,z}=s.bounds,cx=(x[0]+x[1])/2,cz=(z[0]+z[1])/2,w=x[1]-x[0],d=z[1]-z[0];box(floor,cx,-.05,cz,w,.1,d);box(ceiling,cx,registry.ceilingM+.04,cz,w,.08,d);box(light,cx,registry.ceilingM-.03,cz,w*.6,.035,.15);if(s.portal){const p=s.portal.center;sign(s.name,p[0],2.47,p[2]+(p[2]<0?.09:-.09),p[2]<0?0:Math.PI);}}
 for(const b of G.furniture){box(bench,b.x,.4,b.z,b.w,.8,b.d);box(top,b.x,.84,b.z,b.w,.06,b.d);const s=registry.spaces.find(s=>s.id===b.zone);sign(s.name,b.x,1.65,b.z+(b.z<0?.45:-.45),b.z<0?0:Math.PI,2.9,.32);const label=sign(s.id==="intervention"?"REFERENCE BRONCHOSCOPY":s.id==="anatomy"?"REFERENCE ANATOMY":s.id==="physiology"?"REFERENCE PHYSIOLOGY TOOLS":"REFERENCE INSTRUMENT TOOLS",b.x,1.28,b.z+(b.z<0?.45:-.45),b.z<0?0:Math.PI,2.9,.23),caseLabel=sign(s.id==="intervention"?"INDEPENDENT REFERENCE ONLY":"CASE-LINKED RESEARCH",b.x,1.28,b.z+(b.z<0?.45:-.45),b.z<0?0:Math.PI,2.9,.23);caseLabel.visible=false;hostedLabels.push([label,caseLabel]);}
 sign("PulmoSIMU  /  Scientific hub",0,2.35,-1.35,0,3.2,.32);
 const equipment=equipmentPlan(G),anatomyScreens=[],physScreens=[],engScreens=[],intScreens=[],controls=[];let hostedMode=false,hostedKey=null;
 let hubKey=null;
 const hc=document.createElement('canvas');hc.width=1024;hc.height=784;const hg=hc.getContext('2d'),ht=new T.CanvasTexture(hc);ht.encoding=T.sRGBEncoding;
 box(bench,hubTerminal.x,hubTerminal.y,-1.455,.98,.76,.05);
 const hm=new T.Mesh(new T.PlaneGeometry(hubTerminal.width,hubTerminal.height),new T.MeshBasicMaterial({map:ht}));hm.name='HUB-01 scientific directory';hm.position.set(hubTerminal.x,hubTerminal.y,hubTerminal.z);group.add(hm);controls.push({object:hm,zone:'hub',actions:equipmentRegions('hub')});
 function updateHub(q){const v=hubRows(q),key=JSON.stringify(v);if(key===hubKey)return;hubKey=key;hg.fillStyle='#101b23';hg.fillRect(0,0,1024,784);hg.fillStyle='#91c8e3';hg.font='600 42px system-ui';hg.fillText('HUB-01 / SCIENTIFIC DIRECTORY',35,64,954);hg.font='32px system-ui';v.directory.forEach((d,i)=>{const y=140+i*95;hg.fillStyle='#22343f';hg.fillRect(35,y-40,954,72);hg.fillStyle='#e8eff4';hg.fillText(d.name,55,y+5,910);});hg.fillStyle='#91c8e3';hg.font='28px system-ui';hg.fillText(v.status,35,550,954);hg.fillStyle='#e8eff4';hg.fillText('Zone: '+v.zone+'  /  Transfers: '+(v.transfers??'—'),35,600,954);hg.fillText(v.caseStatus,35,650,954);hg.fillStyle='#8fa7b6';hg.fillText('Point and select a laboratory',35,733,954);ht.needsUpdate=true;}
 updateHub(null);

 let intKey=null;
 function updateIntervention(q,material){const state=interventionState(q),key=JSON.stringify(state);for(const {video,g,tex} of intScreens){video.visible=state.live&&Boolean(material);if(video.visible)video.material=material;if(key===intKey)continue;g.fillStyle='#101b23';g.fillRect(0,0,640,360);g.fillStyle='#91c8e3';g.font='600 28px system-ui';g.fillText(state.status,20,48,600);g.fillStyle='#e8eff4';g.font='24px system-ui';g.fillText(state.patient,20,125,600);g.fillText('Shaft: '+state.shaft,20,180,600);g.fillStyle='#8fa7b6';g.font='18px system-ui';g.fillText('REFERENCE / TRACHEAL ENTRY ONLY',20,338);tex.needsUpdate=true;}intKey=key;}

 let engKey=null;
 function updateEngineering(q){const rows=engineeringRows(q),key=JSON.stringify(rows);if(key===engKey)return;engKey=key;engScreens.forEach(({g,tex})=>{g.fillStyle='#101b23';g.fillRect(0,0,640,360);g.fillStyle='#91c8e3';g.font='600 30px system-ui';g.fillText(rows[0],20,42,600);g.fillStyle='#e8eff4';g.font='24px system-ui';rows.slice(1).forEach((v,j)=>g.fillText(v,20,94+j*48,600));g.fillStyle='#8fa7b6';g.font='18px system-ui';g.fillText('REFERENCE / NO HARDWARE OUTPUT',20,338);tex.needsUpdate=true;});}

 let physHistory=[],physKey=null;
 function updatePhysiology(q){physHistory=physiologyHistory(physHistory,q);const key=JSON.stringify(physHistory);if(key===physKey)return;physKey=key;const last=physHistory.at(-1);physScreens.forEach(({c,g,tex},i)=>{g.fillStyle='#101b23';g.fillRect(0,0,640,360);g.fillStyle='#91c8e3';g.font='600 28px system-ui';g.fillText(i===0?'R3 / LINEAR RC NETWORK':'SAMPLED SOLVER HISTORY',20,38);g.font='22px system-ui';g.fillStyle='#e8eff4';if(!last){g.fillText('Solver output unavailable',20,100);}else if(i===0){['Time  '+last.timeS.toFixed(2)+' s','Pressure  '+last.pressurePa.toFixed(2)+' Pa','Flow  '+last.flowLs.toFixed(3)+' L/s','Net volume  '+last.volumeMl.toFixed(2)+' mL','Residual  '+last.residualLs.toExponential(2)+' L/s'].forEach((v,j)=>g.fillText(v,20,85+j*43,600));}else{const fields=[['pressurePa','Pressure (Pa)','#91c8e3'],['flowLs','Flow (L/s)','#e4bd82'],['volumeMl','Net volume (mL)','#c3c9ee']];fields.forEach(([field,label,color],j)=>{const y=66+j*83,vals=physHistory.map(p=>p[field]),lo=Math.min(...vals),hi=Math.max(...vals),span=hi-lo||1,t0=physHistory[0].timeS,dt=last.timeS-t0||1;g.fillStyle=color;g.font='17px system-ui';g.fillText(label+'  '+lo.toPrecision(3)+' / '+hi.toPrecision(3),20,y);g.strokeStyle=color;g.beginPath();physHistory.forEach((p,k)=>{const x=20+590*(p.timeS-t0)/dt,py=y+62-45*(p[field]-lo)/span;k?g.lineTo(x,py):g.moveTo(x,py);if(physHistory.length===1)g.lineTo(x+2,py);});g.stroke();});}g.fillStyle='#8fa7b6';g.font='17px system-ui';g.fillText('REFERENCE / NOT CFD / NOT PATIENT DATA',20,342);tex.needsUpdate=true;});}

 let anatomyKey=null;
 function updateAnatomy(q){const rows=anatomyRows(q),key=JSON.stringify(rows);if(key===anatomyKey)return;anatomyKey=key;anatomyScreens.forEach(({c,g,tex},i)=>{g.fillStyle='#101b23';g.fillRect(0,0,c.width,c.height);g.fillStyle='#91c8e3';g.font='600 32px system-ui';g.fillText(rows[i][0],24,48,592);g.fillStyle='#e8eff4';g.font='26px system-ui';rows[i].slice(1).forEach((v,j)=>g.fillText(v,24,100+j*45,592));g.fillStyle='#8fa7b6';g.font='20px system-ui';g.fillText('REFERENCE / NOT PATIENT DATA',24,326);tex.needsUpdate=true;});}

 for(const e of equipment){
  box(trim,e.x,e.y+.035,e.z,e.width,.07,e.depth);
  const actions=equipmentRegions(e.zone),cc=document.createElement("canvas");cc.width=1536;cc.height=192;const cg=cc.getContext("2d");cg.fillStyle="#101b23";cg.fillRect(0,0,1536,192);
  for(const a of actions){cg.fillStyle="#344b59";cg.fillRect(a.u*1536,a.v*192,a.w*1536,a.h*192);cg.fillStyle="#edf4f7";cg.font="600 34px system-ui";cg.textAlign="center";cg.textBaseline="middle";cg.fillText(a.label,(a.u+a.w/2)*1536,96,a.w*1536-16);}
  const ct=new T.CanvasTexture(cc);ct.encoding=T.sRGBEncoding;const strip=new T.Mesh(new T.PlaneGeometry(e.width,.21),new T.MeshBasicMaterial({map:ct}));strip.name=e.id+" controls";strip.position.set(e.x,e.y+.075,e.z+(e.z<0?.38:-.38));strip.rotation.y=e.facing;group.add(strip);controls.push({object:strip,zone:e.zone,actions,referenceActions:actions,cg,ct});

  const label=sign(e.id+" / "+e.label,e.x,e.y+.19,e.z+(e.z<0?.29:-.29),e.facing,e.width,.20);const caseLabel=sign(e.id+" / CASE EVIDENCE",e.x,e.y+.19,e.z+(e.z<0?.29:-.29),e.facing,e.width,.20);caseLabel.visible=false;hostedLabels.push([label,caseLabel]);
  if(e.zone==="intervention"){
   const x=e.x,z=e.z,y=e.y;
   // Fixed bench terminal, separate from the existing movable procedure tower.
   box(bench,x,y+.18,z+.07,.40,.22,.32);
   box(bench,x,y+.58,z+.07,1.48,.91,.10);
   const c=document.createElement("canvas");c.width=640;c.height=360;const g=c.getContext("2d"),tex=new T.CanvasTexture(c);tex.encoding=T.sRGBEncoding;
   const status=new T.Mesh(new T.PlaneGeometry(1.36,.765),new T.MeshBasicMaterial({map:tex}));status.position.set(x,y+.58,z+.014);status.rotation.y=Math.PI;group.add(status);
   const video=new T.Mesh(new T.PlaneGeometry(1.36,.765),new T.MeshBasicMaterial({color:0x101b23}));video.position.set(x,y+.58,z+.009);video.rotation.y=Math.PI;video.visible=false;group.add(video);
   intScreens.push({video,g,tex});updateIntervention(null);
  }
  if(e.zone==="engineering"){
   // Authored apparatus shell, not a measured test rig or animated solver geometry.
   const x=e.x,z=e.z,y=e.y;
   box(bench,x-.43,y+.12,z,.72,.10,.42);
   for(const dx of [-.73,-.13])box(trim,x+dx,y+.29,z,.07,.34,.26);
   box(trim,x-.43,y+.47,z,.67,.05,.12);
   box(bench,x+.42,y+.16,z+.07,.28,.18,.25);
   box(bench,x+.42,y+.46,z+.07,.76,.46,.08);
   const c=document.createElement("canvas");c.width=640;c.height=360;
   const g=c.getContext("2d"),tex=new T.CanvasTexture(c);tex.encoding=T.sRGBEncoding;
   const screen=new T.Mesh(new T.PlaneGeometry(.72,.405),new T.MeshBasicMaterial({map:tex}));
   screen.position.set(x+.42,y+.46,z+.022);screen.rotation.y=Math.PI;group.add(screen);engScreens.push({g,tex});updateEngineering(null);
  }
  if(e.zone==="anatomy"||e.zone==="physiology"){for(const dx of [-.40,.40]){box(bench,e.x+dx,e.y+.16,e.z-.07,.28,.18,.25);box(bench,e.x+dx,e.y+.46,e.z-.07,.76,.46,.08);const c=document.createElement("canvas");c.width=640;c.height=360;const g=c.getContext("2d"),tex=new T.CanvasTexture(c);tex.encoding=T.sRGBEncoding;const screen=new T.Mesh(new T.PlaneGeometry(.72,.405),new T.MeshBasicMaterial({map:tex}));screen.position.set(e.x+dx,e.y+.46,e.z-.022);group.add(screen);(e.zone==='anatomy'?anatomyScreens:physScreens).push({c,g,tex});}if(e.zone==='anatomy')updateAnatomy(null);else updatePhysiology(null);}
 }
 function updateHosted(context,field){
  const hosted=Boolean(context),key=JSON.stringify([context,field]);if(key===hostedKey)return;hostedKey=key;
  if(!hosted){if(hostedMode){hostedMode=false;for(const [a,b] of hostedLabels){a.visible=true;b.visible=false;}for(const p of controls){if(!p.referenceActions)continue;p.actions=p.referenceActions;drawStrip(p);}anatomyKey=physKey=engKey=intKey=hubKey=null;updateAnatomy(null);updatePhysiology(null);updateEngineering(null);updateIntervention(null);updateHub(null);}return;}
  hostedMode=true;for(const [a,b] of hostedLabels){a.visible=false;b.visible=true;}
  const api=root.PulmoHostedCampus;if(!api)return;
  for(const p of controls){if(!p.referenceActions)continue;const state=api.roomState(context,p.zone,field);p.actions=state.available?[{id:"hosted-room-open",label:"OPEN CASE EVIDENCE",u:.05,v:.08,w:.9,h:.84}]:[];drawStrip(p);}
  const paint=(screens,zone)=>{const state=api.roomState(context,zone,field);for(const {g,tex,video} of screens){if(video)video.visible=false;g.fillStyle="#101b23";g.fillRect(0,0,640,360);g.fillStyle="#91c8e3";g.font="600 27px system-ui";g.fillText(zone.toUpperCase()+" / CASE EVIDENCE",20,42,600);g.font="23px system-ui";g.fillStyle="#e8eff4";state.rows.slice(0,5).forEach((v,i)=>g.fillText(v,20,90+i*42,600));g.fillStyle="#8fa7b6";g.font="18px system-ui";g.fillText("RESEARCH ONLY / NO REGISTERED OVERLAY",20,338,600);tex.needsUpdate=true;}};
  paint(anatomyScreens,"anatomy");paint(physScreens,"physiology");paint(engScreens,"engineering");paint(intScreens,"intervention");
  hg.fillStyle="#101b23";hg.fillRect(0,0,1024,784);hg.font="600 42px system-ui";hg.fillStyle="#91c8e3";hg.fillText("HUB-01 / CASE DIRECTORY",35,64,954);hg.font="32px system-ui";registry.spaces.filter(s=>s.id!=="hub").forEach((d,i)=>{const y=140+i*95,state=api.roomState(context,d.id,field);hg.fillStyle="#22343f";hg.fillRect(35,y-40,954,72);hg.fillStyle="#e8eff4";hg.fillText(d.name+" · "+(d.id==="intervention"?"reference only":state.available+" routes"),55,y+5,910);});hg.fillStyle="#91c8e3";hg.font="28px system-ui";hg.fillText("Case "+String(context.caseId).slice(0,8),35,550,954);hg.fillStyle="#e8eff4";hg.fillText("Select a laboratory, then open its evidence",35,650,954);ht.needsUpdate=true;
 }
 function drawStrip(p){const {cg,ct,actions}=p;cg.fillStyle="#101b23";cg.fillRect(0,0,1536,192);for(const a of actions){cg.fillStyle="#344b59";cg.fillRect(a.u*1536,a.v*192,a.w*1536,a.h*192);cg.fillStyle="#edf4f7";cg.font="600 34px system-ui";cg.textAlign="center";cg.textBaseline="middle";cg.fillText(a.label,(a.u+a.w/2)*1536,96,a.w*1536-16);}if(!actions.length){cg.fillStyle="#a5b6c0";cg.font="600 34px system-ui";cg.textAlign="center";cg.textBaseline="middle";cg.fillText("NO CASE ACTION AVAILABLE",768,96,1450);}ct.needsUpdate=true;}
 const dummy=new T.Object3D();for(const [m,records] of batches){const mesh=new T.InstancedMesh(unit,m,records.length);records.forEach(([x,y,z,w,h,d],i)=>{dummy.position.set(x,y,z);dummy.scale.set(w,h,d);dummy.updateMatrix();mesh.setMatrixAt(i,dummy.matrix);});group.add(mesh);}
 return {group,G,registry,equipment,updateAnatomy,updatePhysiology,updateEngineering,updateIntervention,updateHub,updateHosted,hubTerminal,controls};
}
function transfer(G,start,id){const target=registry.navigation.nodes.find(n=>n.id===id);if(!target||!["hub","anatomy","physiology","intervention","engineering"].includes(id)||!G.valid(start))return null;const p=[target.position[0],start[1],target.position[2]];return G.valid(p)?p:null;}
function motion(G,start,forward,right,command){if(!G.valid(start))return null;if(command==="turn-left"||command==="turn-right")return {target:start.slice(),yaw:(command==="turn-left"?1:-1)*Math.PI/6};const axis=command==="forward"?forward:command==="back"?forward.map(x=>-x):command==="right"?right:command==="left"?right.map(x=>-x):null;if(!axis)return null;const p=G.step(start,axis[0]*.35,axis[2]*.35);return Math.hypot(p[0]-start[0],p[2]-start[2])>1e-6?{target:p,yaw:0}:null;}
function procedureAllowed(G,p){return G.valid(p)&&G.zone(p)==="intervention";}
root.PulmoReferenceCampus={registry,create,transfer,motion,procedureAllowed,equipmentPlan,anatomyRows,physiologyHistory,engineeringRows,interventionState,hubRows,hubTerminal,equipmentAllowed,equipmentRegions};if(typeof module!=="undefined")module.exports=root.PulmoReferenceCampus;
})(globalThis);