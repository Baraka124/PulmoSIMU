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
function create(T,parent){
 const G=root.PulmoLaboratoryLayout.make(registry),group=new T.Group();group.name="Shared reference campus";group.visible=false;parent.add(group);
 const mat=c=>new T.MeshStandardMaterial({color:c,roughness:.85}),wall=mat(0xb5bec3),floor=mat(0x7b858a),ceiling=mat(0xa4adb1),bench=mat(0x46545c),top=mat(0x929fa6),trim=mat(0x465e6b),light=new T.MeshBasicMaterial({color:0xe7edf0});
 const unit=new T.BoxGeometry(1,1,1),batches=new Map();
 function box(m,x,y,z,w,h,d){if(!batches.has(m))batches.set(m,[]);batches.get(m).push([x,y,z,w,h,d]);}
 function sign(text,x,y,z,rot,w=2.4,h=.28){const c=document.createElement("canvas");c.width=1024;c.height=160;const g=c.getContext("2d");g.fillStyle="#26343c";g.fillRect(0,0,1024,160);g.fillStyle="#ecf2f5";g.font="500 46px system-ui";g.textAlign="center";g.textBaseline="middle";g.fillText(text,512,80,980);const tex=new T.CanvasTexture(c);tex.encoding=T.sRGBEncoding;const o=new T.Mesh(new T.PlaneGeometry(w,h),new T.MeshBasicMaterial({map:tex}));o.position.set(x,y,z);o.rotation.y=rot;group.add(o);}
 for(const b of G.walls)box(b.kind==="lintel"?trim:wall,b.x,b.y,b.z,b.w,b.h,b.d);
 for(const s of registry.spaces){const {x,z}=s.bounds,cx=(x[0]+x[1])/2,cz=(z[0]+z[1])/2,w=x[1]-x[0],d=z[1]-z[0];box(floor,cx,-.05,cz,w,.1,d);box(ceiling,cx,registry.ceilingM+.04,cz,w,.08,d);box(light,cx,registry.ceilingM-.03,cz,w*.6,.035,.15);if(s.portal){const p=s.portal.center;sign(s.name,p[0],2.47,p[2]+(p[2]<0?.09:-.09),p[2]<0?0:Math.PI);}}
 for(const b of G.furniture){box(bench,b.x,.4,b.z,b.w,.8,b.d);box(top,b.x,.84,b.z,b.w,.06,b.d);const s=registry.spaces.find(s=>s.id===b.zone);sign(s.name,b.x,1.65,b.z+(b.z<0?.45:-.45),b.z<0?0:Math.PI,2.9,.32);sign(s.id==="intervention"?"REFERENCE BRONCHOSCOPY":s.id==="anatomy"?"REFERENCE ANATOMY":s.id==="physiology"?"REFERENCE PHYSIOLOGY TOOLS":"REFERENCE INSTRUMENT TOOLS",b.x,1.28,b.z+(b.z<0?.45:-.45),b.z<0?0:Math.PI,2.9,.23);}
 sign("PulmoSIMU  /  Scientific hub",0,2.35,-1.35,0,3.2,.32);
 const equipment=equipmentPlan(G),anatomyScreens=[];
 let anatomyKey=null;
 function updateAnatomy(q){const rows=anatomyRows(q),key=JSON.stringify(rows);if(key===anatomyKey)return;anatomyKey=key;anatomyScreens.forEach(({c,g,tex},i)=>{g.fillStyle='#101b23';g.fillRect(0,0,c.width,c.height);g.fillStyle='#91c8e3';g.font='600 32px system-ui';g.fillText(rows[i][0],24,48,592);g.fillStyle='#e8eff4';g.font='26px system-ui';rows[i].slice(1).forEach((v,j)=>g.fillText(v,24,100+j*45,592));g.fillStyle='#8fa7b6';g.font='20px system-ui';g.fillText('REFERENCE / NOT PATIENT DATA',24,326);tex.needsUpdate=true;});}

 for(const e of equipment){
  box(trim,e.x,e.y+.035,e.z,e.width,.07,e.depth);
  sign(e.id+" / "+e.label,e.x,e.y+.19,e.z+(e.z<0?.29:-.29),e.facing,e.width,.20);
  if(e.zone==="anatomy"){for(const dx of [-.40,.40]){box(bench,e.x+dx,e.y+.16,e.z-.07,.28,.18,.25);box(bench,e.x+dx,e.y+.46,e.z-.07,.76,.46,.08);const c=document.createElement("canvas");c.width=640;c.height=360;const g=c.getContext("2d"),tex=new T.CanvasTexture(c);tex.encoding=T.sRGBEncoding;const screen=new T.Mesh(new T.PlaneGeometry(.72,.405),new T.MeshBasicMaterial({map:tex}));screen.position.set(e.x+dx,e.y+.46,e.z-.022);group.add(screen);anatomyScreens.push({c,g,tex});}updateAnatomy(null);}
 }
 const dummy=new T.Object3D();for(const [m,records] of batches){const mesh=new T.InstancedMesh(unit,m,records.length);records.forEach(([x,y,z,w,h,d],i)=>{dummy.position.set(x,y,z);dummy.scale.set(w,h,d);dummy.updateMatrix();mesh.setMatrixAt(i,dummy.matrix);});group.add(mesh);}
 return {group,G,registry,equipment,updateAnatomy};
}
function transfer(G,start,id){const target=registry.navigation.nodes.find(n=>n.id===id);if(!target||!["hub","anatomy","physiology","intervention","engineering"].includes(id)||!G.valid(start))return null;const p=[target.position[0],start[1],target.position[2]];return G.valid(p)?p:null;}
function motion(G,start,forward,right,command){if(!G.valid(start))return null;if(command==="turn-left"||command==="turn-right")return {target:start.slice(),yaw:(command==="turn-left"?1:-1)*Math.PI/6};const axis=command==="forward"?forward:command==="back"?forward.map(x=>-x):command==="right"?right:command==="left"?right.map(x=>-x):null;if(!axis)return null;const p=G.step(start,axis[0]*.35,axis[2]*.35);return Math.hypot(p[0]-start[0],p[2]-start[2])>1e-6?{target:p,yaw:0}:null;}
function procedureAllowed(G,p){return G.valid(p)&&G.zone(p)==="intervention";}
root.PulmoReferenceCampus={registry,create,transfer,motion,procedureAllowed,equipmentPlan,anatomyRows};if(typeof module!=="undefined")module.exports=root.PulmoReferenceCampus;
})(globalThis);