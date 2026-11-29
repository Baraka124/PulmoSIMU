/* R2-M02 authored laboratory. No private case data in this architectural scene. */
(async function(){
"use strict";
const $=id=>document.getElementById(id),T=window.THREE;
if(!T){$("status").textContent="3D engine unavailable";return;}
const res=await fetch("./xr/laboratory-framework.json",{cache:"no-cache",credentials:"same-origin"});if(!res.ok)throw Error("Registry unavailable");
const L=await res.json(),G=PulmoLaboratoryLayout.make(L),scene=new T.Scene(),camera=new T.PerspectiveCamera(65,1,.05,70);
scene.background=new T.Color(0x303940);
const renderer=new T.WebGLRenderer({antialias:true,powerPreference:"high-performance"});renderer.setPixelRatio(Math.min(devicePixelRatio,1.5));renderer.outputEncoding=T.sRGBEncoding;renderer.xr.enabled=true;renderer.xr.setReferenceSpaceType("local-floor");$("viewport").append(renderer.domElement);
const world=new T.Group();scene.add(world);
const mat=(color,roughness=.88,metalness=0)=>new T.MeshStandardMaterial({color,roughness,metalness});
const M={wall:mat(0xb9c0c3),floor:mat(0x747d81),ceiling:mat(0x9ca6ab),bench:mat(0x363f45),top:mat(0x8999a0,.5,.18),trim:mat(0x46565e),light:new T.MeshBasicMaterial({color:0xe0edf1}),door:mat(0x526b78)};
const unit=new T.BoxGeometry(1,1,1),batches=new Map();
function box(material,x,y,z,w,h,d){if(!batches.has(material))batches.set(material,[]);batches.get(material).push([x,y,z,w,h,d]);}
for(const w of G.walls)box(w.kind==="lintel"?M.door:M.wall,w.x,w.y,w.z,w.w,w.h,w.d);
for(const s of L.spaces){const {x,z}=s.bounds,cx=(x[0]+x[1])/2,cz=(z[0]+z[1])/2,w=x[1]-x[0],d=z[1]-z[0];
 box(M.floor,cx,-.05,cz,w,.1,d);box(M.ceiling,cx,L.ceilingM+.04,cz,w,.08,d);
 box(M.light,cx,L.ceilingM-.028,cz,w*.60,.035,.17);
 if(s.portal){const p=s.portal.center,sign=s.id.toUpperCase();box(M.door,p[0]-L.portalWidthM/2-.035,1.1,p[2],.07,2.2,.17);box(M.door,p[0]+L.portalWidthM/2+.035,1.1,p[2],.07,2.2,.17);label(s.name,p[0],2.48,p[2]+(p[2]<0?.09:-.09),p[2]<0?0:Math.PI,2.0,.26);}
}
for(const b of G.furniture){box(M.bench,b.x,.4,b.z,b.w,.8,b.d);box(M.top,b.x,.84,b.z,b.w+.04,.06,b.d+.04);const s=L.spaces.find(x=>x.id===b.zone),north=b.z<0;
 label(s.name,b.x,1.65,b.z+(north?.45:-.45),north?0:Math.PI,2.75,.42);
 label(s.functions.slice(0,3).join("  /  "),b.x,1.25,b.z+(north?.45:-.45),north?0:Math.PI,2.9,.22);
}
label("PulmoSIMU  /  Central scientific hub",-.1,2.3,-1.37,0,3.4,.35);
function label(text,x,y,z,rot,w,h){const c=document.createElement("canvas");c.width=1024;c.height=160;const g=c.getContext("2d");g.fillStyle="#253039";g.fillRect(0,0,1024,160);g.font="500 44px system-ui";g.fillStyle="#eff4f6";g.textAlign="center";g.textBaseline="middle";g.fillText(text,512,80,975);const tx=new T.CanvasTexture(c);tx.encoding=T.sRGBEncoding;const mesh=new T.Mesh(new T.PlaneGeometry(w,h),new T.MeshBasicMaterial({map:tx}));mesh.position.set(x,y,z);mesh.rotation.y=rot;world.add(mesh);}
const dummy=new T.Object3D();for(const [material,records] of batches){const mesh=new T.InstancedMesh(unit,material,records.length);records.forEach(([x,y,z,w,h,d],i)=>{dummy.position.set(x,y,z);dummy.scale.set(w,h,d);dummy.updateMatrix();mesh.setMatrixAt(i,dummy.matrix);});world.add(mesh);}
scene.add(new T.HemisphereLight(0xe2edf4,0x7d8385,1.25));const sun=new T.DirectionalLight(0xffffff,.65);sun.position.set(2,6,3);scene.add(sun);
const science=PulmoLaboratoryScience.create(T,scene,L,launchReference);const raycaster=new T.Raycaster();
const entry=L.navigation.nodes.find(n=>n.id===L.entry).position;camera.position.set(entry[0],1.65,entry[2]);let yaw=-Math.PI/2,pitch=0,drag=null,session=null,base=null,spawn=false,last=0,turnArmed=true,aim=null,lastZone=null;
const keys=new Set();const target=new T.Vector3(),direction=new T.Vector3(),up=new T.Vector3(0,1,0),quat=new T.Quaternion(),euler=new T.Euler(0,0,0,"YXZ");
const ring=new T.Mesh(new T.RingGeometry(.18,.24,40).rotateX(-Math.PI/2),new T.MeshBasicMaterial({color:0xc1dbe6,side:T.DoubleSide}));ring.visible=false;scene.add(ring);
const controllers=[0,1].map(i=>{const c=renderer.xr.getController(i);scene.add(c);return c;});
let trackedHead=null;let panelAim=null;let sourceMap=new Map();controllers.forEach((c,i)=>{c.addEventListener("connected",e=>sourceMap.set(i,e.data));c.addEventListener("disconnected",()=>sourceMap.delete(i));c.addEventListener("select",()=>{if(!session||!trackedHead)return;if(panelAim?.index===i){science.ray(panelAim.ray,G.zone(trackedHead),true);panelAim=null;return;}if(!aim||aim.index!==i)return;const head=trackedHead;if(G.valid(aim.point)&&G.path(head,aim.point))apply(head,[aim.point[0],head[1],aim.point[2]],0);});});
async function launchReference(p){const immersive=!!session;if(immersive){try{await session.end();}catch{return;}}science.clearAll();location.assign(PulmoLaboratoryBridge.url(p,immersive));}
function apply(head,target,theta){const o=G.offset(head,target,theta),ref=renderer.xr.getReferenceSpace();renderer.xr.setReferenceSpace(ref.getOffsetReferenceSpace(new XRRigidTransform({x:o.x,y:o.y,z:o.z},{x:0,y:Math.sin(theta/2),z:0,w:Math.cos(theta/2)})));}
function rotate(){camera.rotation.set(pitch,yaw,0,"YXZ");}
function resize(){const w=$("viewport").clientWidth,h=$("viewport").clientHeight;renderer.setSize(w,h,false);camera.aspect=w/Math.max(1,h);camera.updateProjectionMatrix();}
window.addEventListener("resize",resize);resize();rotate();
const dom=renderer.domElement;
let clickOrigin=null;dom.addEventListener("pointerdown",e=>{if(session)return;clickOrigin=[e.clientX,e.clientY];drag=[e.clientX,e.clientY];dom.setPointerCapture(e.pointerId);});
dom.addEventListener("pointermove",e=>{if(!drag||session)return;yaw-=(e.clientX-drag[0])*.004;pitch=Math.max(-1.4,Math.min(1.4,pitch-(e.clientY-drag[1])*.004));drag=[e.clientX,e.clientY];rotate();});
dom.addEventListener("pointerup",e=>{if(!session&&clickOrigin&&Math.hypot(e.clientX-clickOrigin[0],e.clientY-clickOrigin[1])<6){const b=dom.getBoundingClientRect();raycaster.setFromCamera(new T.Vector2(2*(e.clientX-b.left)/b.width-1,1-2*(e.clientY-b.top)/b.height),camera);science.ray(raycaster,G.zone(camera.position.toArray()),true);}clickOrigin=null;drag=null;});
for(const event of ["pointercancel","lostpointercapture"])dom.addEventListener(event,()=>{drag=null;clickOrigin=null;});
window.addEventListener("keydown",e=>{if(["INPUT","TEXTAREA","SELECT"].includes(e.target?.tagName)||e.target?.isContentEditable)return;if(["KeyW","KeyA","KeyS","KeyD","ArrowUp","ArrowDown","ArrowLeft","ArrowRight"].includes(e.code)){e.preventDefault();keys.add(e.code);}});
window.addEventListener("keyup",e=>keys.delete(e.code));window.addEventListener("blur",()=>keys.clear());document.querySelectorAll("[data-move]").forEach(b=>{b.addEventListener("pointerdown",e=>{b.setPointerCapture(e.pointerId);keys.add(b.dataset.move);});for(const ev of ["pointerup","pointercancel","lostpointercapture"])b.addEventListener(ev,()=>keys.delete(b.dataset.move));});
function desktopMove(dt){const forward=(keys.has("KeyW")||keys.has("ArrowUp")?1:0)-(keys.has("KeyS")||keys.has("ArrowDown")?1:0),side=(keys.has("KeyD")||keys.has("ArrowRight")?1:0)-(keys.has("KeyA")||keys.has("ArrowLeft")?1:0);const len=Math.max(1,Math.hypot(forward,side));const p=G.step(camera.position.toArray(),dt*1.6*(-Math.sin(yaw)*forward+Math.cos(yaw)*side)/len,dt*1.6*(-Math.cos(yaw)*forward-Math.sin(yaw)*side)/len);camera.position.set(...p);}
function axes(s){const a=s?.gamepad?.axes||[];return a.length>=4?[a[2],a[3]]:a.length===2?[a[0],a[1]]:[0,0];}
function updateXR(frame,dt){const ref=renderer.xr.getReferenceSpace(),pose=frame?.getViewerPose(ref);if(!pose){ring.visible=false;aim=null;panelAim=null;trackedHead=null;return null;}const h=pose.transform.position;let head=[h.x,h.y,h.z];trackedHead=head;aim=null;panelAim=null;ring.visible=false;
 if(spawn){spawn=false;base=ref;apply(head,[entry[0],head[1],entry[2]],0);return null;}
 // The headset guardian remains separate: do not forcibly correct physical walking.
 const left=[...sourceMap.values()].find(s=>s.handedness==="left"),right=[...sourceMap.values()].find(s=>s.handedness==="right"),[lx,ly]=axes(left),[rx]=axes(right);
 const q=pose.transform.orientation;quat.set(q.x,q.y,q.z,q.w);direction.set(0,0,-1).applyQuaternion(quat);direction.y=0;if(direction.lengthSq()>.0001)direction.normalize();else direction.set(0,0,-1);
 const rightward=new T.Vector3().crossVectors(direction,up);
 if(Math.abs(rx)<.35)turnArmed=true;
 if(turnArmed&&Math.abs(rx)>.75&&G.valid(head)){turnArmed=false;apply(head,head,-Math.sign(rx)*Math.PI/6);return head;}
 if(Math.hypot(lx,ly)>.2&&G.valid(head)){const p=G.step(head,(direction.x*(-ly)+rightward.x*lx)*dt*1.15,(direction.z*(-ly)+rightward.z*lx)*dt*1.15);if(p[0]!==head[0]||p[2]!==head[2]){apply(head,p,0);return p;}}
 ring.visible=false;aim=null;const i=[...sourceMap.entries()].find(([i,s])=>s.handedness==="right")?.[0];
 if(i!==undefined){const c=controllers[i];c.updateMatrixWorld(true);const o=c.getWorldPosition(target),d=new T.Vector3(0,0,-1).applyQuaternion(c.getWorldQuaternion(quat));raycaster.set(o,d);const hit=science.ray(raycaster,G.zone(head));if(hit){panelAim={index:i,ray:new T.Raycaster(o.clone(),d.clone())};return head;}if(d.y<-.12){const t=-o.y/d.y;if(t>0&&t<7){const p=o.clone().addScaledVector(d,t).toArray();if(G.path(head,p)){ring.position.set(p[0],.01,p[2]);ring.visible=true;aim={index:i,point:p};}}}}
 return head;
}
const routes={hub:"./hosted-workstation.html",anatomy:"./hosted-workstation.html",physiology:"./hosted-workstation.html",intervention:"../index.html?entry=desktop",engineering:"../index.html?entry=desktop"};
function updateZone(p){if(!p)return;const id=G.zone(p)||"outside";if(id===lastZone)return;lastZone=id;const zone=L.spaces.find(s=>s.id===id);$("zone").textContent=zone?.name||"Outside virtual boundary";$("functions").textContent=zone?.functions.join(" · ")||"Return to the virtual floor";$("workspace").href=id==="intervention"||id==="engineering"?PulmoLaboratoryBridge.url(science.referenceProfile()):routes[id]||"./hosted-workstation.html";$("workspace").textContent=id==="intervention"||id==="engineering"?"Open existing reference workspace":"Open computational workstation";}
$("workspace").addEventListener("click",e=>{if(lastZone==="intervention"||lastZone==="engineering"){e.preventDefault();launchReference(science.referenceProfile());}});
$("home").onclick=()=>{if(!session){camera.position.set(entry[0],1.65,entry[2]);yaw=-Math.PI/2;pitch=0;rotate();}};
$("enter-vr").onclick=async()=>{try{if(session){await session.end();return;}session=await navigator.xr.requestSession("immersive-vr",{requiredFeatures:["local-floor"],optionalFeatures:["bounded-floor"]});camera.position.set(0,0,0);camera.rotation.set(0,0,0);await renderer.xr.setSession(session);spawn=true;$("enter-vr").textContent="Exit VR";$("status").textContent="VR · left stick walk · right stick turn · right ray + trigger teleport";session.addEventListener("end",()=>{science.clearAll();session=null;base=null;spawn=false;aim=null;panelAim=null;trackedHead=null;ring.visible=false;camera.position.set(entry[0],1.65,entry[2]);rotate();$("enter-vr").textContent="Enter VR";$("status").textContent="Desktop walkthrough";});}catch(e){session=null;$("status").textContent="VR unavailable: "+e.message;}};
$("enter-vr").disabled=!(navigator.xr&&await navigator.xr.isSessionSupported("immersive-vr").catch(()=>false));$("status").textContent="Desktop walkthrough · drag to look · WASD / arrows to move";
renderer.setAnimationLoop((now,frame)=>{science.tick();const dt=Math.min(.05,Math.max(0,(now-last)/1000));last=now;if(session){updateZone(updateXR(frame,dt));}else{desktopMove(dt);updateZone(camera.position.toArray());}renderer.render(scene,camera);});
})().catch(e=>{document.getElementById("status").textContent="Laboratory unavailable: "+e.message;});
