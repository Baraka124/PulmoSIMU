/* R4.6 bounded owner-scoped multilayer GLB viewer. No network requests. */
(function(root){
"use strict";
const names=new Set(["airway","artery","vein","LUL","LLL","RUL","RML","RLL"]);
function check(ok,msg="Invalid computational atlas GLB"){if(!ok)throw Error(msg);}
function parse(b){
 check(b instanceof ArrayBuffer&&b.byteLength>=28&&b.byteLength<=128*1024*1024);
 const d=new DataView(b),u=i=>d.getUint32(i,true);
 check(u(0)===0x46546c67&&u(4)===2&&u(8)===b.byteLength);
 const j=u(12),e=20+j;check(j>0&&j<=1048576&&j%4===0&&e+8<=b.byteLength&&u(16)===0x4e4f534a);
 const doc=JSON.parse(new TextDecoder("utf-8",{fatal:true}).decode(new Uint8Array(b,20,j))),n=u(e),base=e+8;
 check(u(e+4)===0x004e4942&&base+n===b.byteLength&&n%4===0&&doc.asset?.version==="2.0"&&doc.buffers?.length===1&&!doc.buffers[0].uri&&doc.buffers[0].byteLength===n&&!doc.extensionsRequired?.length);
 const count=doc.nodes?.length;
 check(Number.isInteger(count)&&count>=1&&count<=8&&doc.scene===0&&doc.scenes?.length===1&&doc.scenes[0].nodes?.length===count&&doc.meshes?.length===count&&doc.materials?.length===count);
 function read(id,type,ct,k,max){
  const a=doc.accessors?.[id],v=doc.bufferViews?.[a?.bufferView];
  check(Number.isInteger(id)&&a?.type===type&&a.componentType===ct&&!a.sparse&&!a.normalized&&Number.isInteger(a.count)&&a.count>0&&a.count<=max&&v?.buffer===0&&!v.byteStride);
  const off=v.byteOffset??0,inr=a.byteOffset??0,l=a.count*k*4;
  check([off,inr,v.byteLength].every(x=>Number.isSafeInteger(x)&&x>=0)&&(off+inr)%4===0&&inr+l<=v.byteLength&&off+v.byteLength<=n);
  return new (ct===5126?Float32Array:Uint32Array)(b,base+off+inr,a.count*k);
 }
 const seen=new Set(),lo=[Infinity,Infinity,Infinity],hi=[-Infinity,-Infinity,-Infinity],layers=[];let tris=0;
 for(let i=0;i<count;i++){
  const node=doc.nodes[i],mesh=doc.meshes[i],material=doc.materials[i],p=mesh?.primitives?.[0],name=node?.name;
  check(doc.scenes[0].nodes[i]===i&&node?.mesh===i&&names.has(name)&&!seen.has(name)&&!node.matrix&&!node.translation&&!node.rotation&&!node.scale&&!node.children&&mesh?.name===name&&mesh.primitives.length===1&&(p.mode??4)===4&&p.material===i&&!p.extensions&&!p.targets);
  const pos=read(p.attributes?.POSITION,"VEC3",5126,3,1000000),nor=read(p.attributes?.NORMAL,"VEC3",5126,3,1000000),idx=read(p.indices,"SCALAR",5125,1,1800000);
  check(pos.length===nor.length&&idx.length%3===0);tris+=idx.length/3;check(tris<=1800000);
  const color=material?.pbrMetallicRoughness?.baseColorFactor;check(Array.isArray(color)&&color.length===4&&color.every(v=>Number.isFinite(v)&&v>=0&&v<=1));
  for(let k=0;k<pos.length;k++){check(Number.isFinite(pos[k])&&Math.abs(pos[k])<=100&&Number.isFinite(nor[k])&&Math.abs(nor[k])<=1.01);lo[k%3]=Math.min(lo[k%3],pos[k]);hi[k%3]=Math.max(hi[k%3],pos[k]);}
  for(const v of idx)check(v<pos.length/3,"Atlas index out of range");
  seen.add(name);layers.push({name,pos,nor,idx,color:color.slice(0,3)});
 }
 const extent=Math.max(...hi.map((v,i)=>v-lo[i]));check(extent>0);
 return {layers,triangles:tris,center:lo.map((v,i)=>(v+hi[i])/2),extent};
}
function mul(a,b){
 const c=new Float32Array(16);for(let i=0;i<4;i++)for(let j=0;j<4;j++)for(let k=0;k<4;k++)c[i*4+j]+=a[k*4+j]*b[i*4+k];return c;
}

function frameContract(shape,aff,model,ras){
 const mat=x=>Array.isArray(x)&&x.length===4&&x.every(r=>Array.isArray(r)&&r.length===4&&r.every(Number.isFinite))&&x[3].every((v,i)=>Math.abs(v-(i===3?1:0))<1e-8);
 check(Array.isArray(shape)&&shape.length===3&&shape.every(v=>Number.isSafeInteger(v)&&v>0)&&mat(aff)&&mat(model)&&mat(ras),"Invalid atlas frame");
 const mult=(a,b)=>a.map(row=>b[0].map((_,j)=>row.reduce((t,v,k)=>t+v*b[k][j],0)));
 for(const x of [mult(model,ras),mult(ras,model)])check(x.every((r,i)=>r.every((v,j)=>Math.abs(v-(i===j?1:0))<1e-6)),"Atlas transforms disagree");
 for(let i=0;i<3;i++)for(let j=0;j<3;j++)check(Math.abs(model.slice(0,3).reduce((t,r)=>t+r[i]*r[j],0)-(i===j?1e-6:0))<1e-11,"Model is not metric");
 const a=aff.slice(0,3).map(r=>r.slice(0,3)),[x,y,z]=a;
 const cross=(p,q)=>[p[1]*q[2]-p[2]*q[1],p[2]*q[0]-p[0]*q[2],p[0]*q[1]-p[1]*q[0]];
 const d=x.reduce((t,v,i)=>t+v*cross(y,z)[i],0);check(Math.abs(d)>1e-12,"Singular CT affine");
 const columns=[cross(y,z),cross(z,x),cross(x,y)],inverse=columns[0].map((_,i)=>columns.map(c=>c[i]/d));
 const inv=inverse.map(r=>[...r,-r.reduce((t,v,i)=>t+v*aff[i][3],0)]);inv.push([0,0,0,1]);
 return {shape:[...shape],modelToIJK:mult(inv,ras),rasFromModel:ras,modelFromRAS:model};
}
function rayHit(layers,origin,dir,accept=()=>true){
 let best=null,near=Infinity;
 for(const l of layers){if(!l.visible)continue;const p=l.pos,idx=l.idx;
 for(let k=0;k<idx.length;k+=3){const a=idx[k]*3,b=idx[k+1]*3,c=idx[k+2]*3,ex=p[b]-p[a],ey=p[b+1]-p[a+1],ez=p[b+2]-p[a+2],fx=p[c]-p[a],fy=p[c+1]-p[a+1],fz=p[c+2]-p[a+2],hx=dir[1]*fz-dir[2]*fy,hy=dir[2]*fx-dir[0]*fz,hz=dir[0]*fy-dir[1]*fx,det=ex*hx+ey*hy+ez*hz;if(Math.abs(det)<1e-15)continue;
 const tx=origin[0]-p[a],ty=origin[1]-p[a+1],tz=origin[2]-p[a+2],u=(tx*hx+ty*hy+tz*hz)/det;if(u<0||u>1)continue;const qx=ty*ez-tz*ey,qy=tz*ex-tx*ez,qz=tx*ey-ty*ex,v=(dir[0]*qx+dir[1]*qy+dir[2]*qz)/det;if(v<0||u+v>1)continue;const t=(fx*qx+fy*qy+fz*qz)/det;if(t<0||t>=near)continue;const point=origin.map((v,i)=>v+t*dir[i]);if(!accept(point))continue;near=t;best={point,layer:l.name,triangle:k/3};}}
 return best;
}
// Illustrative palette only: no inferred oxygenation, pathology or tissue texture.
const tissueColors=Object.freeze({airway:[.91,.83,.69],artery:[.30,.60,.86],vein:[.85,.36,.38],LUL:[.74,.50,.48],LLL:[.74,.50,.48],RUL:[.74,.50,.48],RML:[.74,.50,.48],RLL:[.74,.50,.48]});
function appearance(name,color,mode){return ["tissue","native-tissue"].includes(mode)?tissueColors[name]||color:color;}
function poseFromControls(values){if(!Array.isArray(values)||values.length!==6||!values.every(Number.isFinite)||values.some((v,i)=>Math.abs(v)>(i<3?100:180)))throw Error("Invalid object pose");return {shift:values.slice(0,3).map(v=>v/1000),angles:values.slice(3).map(v=>v*Math.PI/180),values:[...values]};}
function contextOpacity(layer,selected,enabled){return enabled&&selected&&layer.name!==selected?Math.min(layer.opacity,.18):layer.opacity;}
function depthOrder(layers,yaw,pitch){
 const c=Math.cos(yaw),s=Math.sin(yaw),t=Math.cos(pitch),u=Math.sin(pitch);
 const depth=l=>{const [x,y,z]=l.centroid||[0,0,0];return u*y+t*(-s*x+c*z);};
 return [...layers.filter(l=>l.opacity===1),...layers.filter(l=>l.opacity<1).sort((a,b)=>depth(b)-depth(a))];
}
function visibilityHistory(layers,limit=24){
 const stack=[];return {remember(){stack.push(layers.map(l=>l.visible));if(stack.length>limit)stack.shift();},undo(){const state=stack.pop();if(!state)return false;layers.forEach((l,i)=>l.visible=state[i]);return true;},get available(){return stack.length>0;}};
}
const cameraViews=Object.freeze({z:[0,0],nz:[Math.PI,0],x:[Math.PI/2,0],nx:[-Math.PI/2,0],y:[0,Math.PI/2],ny:[0,-Math.PI/2]});
function multiClipAccept(q,planes){return planes.every(p=>clipAccept(q,p.axis,p.position,p.reverse,p.slab));}
function clipAccept(q,axis,position,reverse,slab){if(!axis)return true;const d=q[axis-1]-position;return slab>0?Math.abs(d)<=slab/2:reverse?d>=0:d<=0;}
function explodeOffset(layer,center,extent,amount){const d=layer.centroid.map((v,i)=>v-center[i]);const length=Math.hypot(...d);return length>1e-9?d.map(v=>v/length*extent*amount):[0,0,0];}
function deviationMarkers(q,frame,center){
 const map=q?.triangle_comparison?.sample_map;if(map?.frame!=="RAS_MM"||map.direction!=="native_to_display"||!frame?.modelFromRAS||!Array.isArray(map.points))return [];
 const points=map.points.slice(0,128).filter(p=>Array.isArray(p.ras_mm)&&p.ras_mm.length===3&&p.ras_mm.every(Number.isFinite)&&Number.isFinite(p.upper_mm)&&p.upper_mm>=0);
 if(!points.length)return [];const max=Math.max(.001,...points.map(p=>p.upper_mm)),count=Math.min(16,points.length);
 return Array.from({length:count},(_,i)=>{const p=points[Math.floor(i*points.length/count)];return [...frame.modelFromRAS.slice(0,3).map((r,k)=>r[3]+p.ras_mm.reduce((t,v,j)=>t+v*r[j],0)-center[k]),p.upper_mm/max];});
}
// Source bounds remain untouched. Camera framing is independent of scientific coordinates.
function layerFit(ls){
 if(!ls.length)return null;
 const lo=[Infinity,Infinity,Infinity],hi=[-Infinity,-Infinity,-Infinity];
 for(const l of ls)for(let i=0;i<l.pos.length;i++){const j=i%3;lo[j]=Math.min(lo[j],l.pos[i]);hi[j]=Math.max(hi[j],l.pos[i]);}
 const center=lo.map((v,i)=>(v+hi[i])/2);let radius=.0001;
 for(const l of ls)for(let i=0;i<l.pos.length;i+=3)radius=Math.max(radius,Math.hypot(l.pos[i]-center[0],l.pos[i+1]-center[1],l.pos[i+2]-center[2]));
 return {center,radius};
}
function sceneLayers(layers,scene){
 const lobes=["LUL","LLL","RUL","RML","RLL"],net=["airway","artery","vein"];
 const wanted=scene==="lungs"?lobes:scene==="context"?[...lobes,...net]:scene==="networks"?net:[scene];
 const present=layers.filter(l=>wanted.includes(l.name));
 return {present,missing:wanted.filter(n=>!present.some(l=>l.name===n))};
}
function create(host,bytes,active,frame=null,{displayOnly=false,identity=null,onPlaneChange=null,onNativePick=null,qualityLayers=null}={}){
 const mesh=parse(bytes),abort=new AbortController(),signal=abort.signal;
 const el=(tag,text)=>{const e=document.createElement(tag);if(text)e.textContent=text;return e;};
 const controls=el("div"),canvas=el("canvas"),caption=el("p"),xrButton=el("button","Enter atlas VR"),home=el("button","Reset view"),zoomIn=el("button","+"),zoomOut=el("button","−");
 controls.className="atlas-layers";canvas.className="field-chart atlas-canvas";caption.className="atlas-caption";canvas.setAttribute("aria-label","Interactive research atlas");canvas.tabIndex=0;canvas.style.touchAction="none";
 for(const b of [xrButton,home,zoomIn,zoomOut])b.type="button";
 const tools=el("div");tools.className="atlas-tools";tools.append(home,zoomOut,zoomIn,xrButton);const toolbar=el("details"),toolbarTitle=el("summary","Anatomy tools"),toolbarBody=el("div");toolbar.className="atlas-toolbar-overlay";toolbarBody.className="atlas-toolbar-content";toolbarBody.append(controls,tools);toolbar.append(toolbarTitle,toolbarBody);host.append(canvas,toolbar,caption);
 const poses=new Map(),moved=()=>poses.size>0;let contextual=false;
 let quickScene=null,quickStatus=null,quickIntent=null,cameraFocus=[...mesh.center],extraPlanes=[];let disposed=false,session=null,ref=null,drag=null,gesture=null,yaw=.35,pitch=.15,zoom=1,pan=[0,0],clipAxis=0,clipPosition=1,clipReverse=false,clipSlab=0,explosion=0,selected=null,isolation=null,program,linkedPlane=null,measure=false,picks=[],appearanceMode="tissue";
 const g=canvas.getContext("webgl2",{alpha:false,antialias:true,xrCompatible:true});check(g,"WebGL2 unavailable");
 const keep=[],softBuffers=new Map();
 function normalBuffer(l){if(appearanceMode!=="tissue"||!globalThis.PulmoAnatomyFidelity)return l.buffers[1];if(softBuffers.has(l.name))return softBuffers.get(l.name);let b=null;try{const f=PulmoAnatomyFidelity.softNormals(l);if(f?.audit.changed){b=g.createBuffer();if(b){g.bindBuffer(g.ARRAY_BUFFER,b);g.bufferData(g.ARRAY_BUFFER,f.normals,g.STATIC_DRAW);if(g.getError()===g.NO_ERROR){keep.push(b);softBuffers.set(l.name,b);return b;}g.deleteBuffer(b);b=null;}}}catch{if(b)g.deleteBuffer(b);}softBuffers.set(l.name,l.buffers[1]);return l.buffers[1];}
 function compile(type,source){const h=g.createShader(type);g.shaderSource(h,source);g.compileShader(h);check(g.getShaderParameter(h,g.COMPILE_STATUS),"Atlas shader failed");return h;}
 const v=compile(g.VERTEX_SHADER,`#version 300 es
 precision highp float;in vec3 p;in vec3 n;uniform vec3 center;uniform vec3 cameraOffset;uniform vec3 view;uniform vec2 aspect;uniform bool immersive;uniform mat4 vp;uniform vec2 pan;uniform vec3 layerOffset;uniform vec3 objectPivot;uniform vec3 objectShift;uniform vec3 objectAngle;out vec3 norm;out vec3 source;
 vec3 rot(vec3 a){float c=cos(view.x),s=sin(view.x),t=cos(view.y),u=sin(view.y);vec3 b=vec3(c*a.x+s*a.z,a.y,-s*a.x+c*a.z);return vec3(b.x,t*b.y-u*b.z,u*b.y+t*b.z);}
 vec3 objectRotate(vec3 a){vec3 c=cos(objectAngle),s=sin(objectAngle);a=vec3(a.x,c.x*a.y-s.x*a.z,s.x*a.y+c.x*a.z);a=vec3(c.y*a.x+s.y*a.z,a.y,-s.y*a.x+c.y*a.z);return vec3(c.z*a.x-s.z*a.y,s.z*a.x+c.z*a.y,a.z);}
 void main(){vec3 q=p-center;source=q;vec3 nn=n;if(!immersive){q=objectRotate(q-objectPivot)+objectPivot+objectShift;nn=objectRotate(n);}if(immersive){norm=n;gl_Position=vp*vec4(q+vec3(0.,0.,-.85),1.);}else{q=rot(q+layerOffset-cameraOffset)*view.z;norm=rot(nn);gl_Position=vec4(q.xy*aspect+pan,q.z*.12,1.);}}`);
 const f=compile(g.FRAGMENT_SHADER,`#version 300 es
 precision highp float;in vec3 norm;in vec3 source;uniform vec3 baseColor;uniform float opacity;uniform vec4 extraCuts[3];uniform int clipAxis;uniform float clipPosition;uniform bool clipReverse;uniform float clipSlab;uniform bool selected;uniform vec4 slicePlane;uniform bool sliceEnabled;uniform int pointCount;uniform vec3 pointA;uniform vec3 pointB;uniform float pointRadius;uniform bool tissueMode;uniform vec2 tissueMaterial;uniform int deviationCount;uniform vec4 deviationSamples[16];uniform float deviationRadius;out vec4 color;
void main(){for(int i=0;i<3;i++){vec4 cut=extraCuts[i];if(cut.w>0.){float d=source[i]-cut.x;if(cut.z>0.?abs(d)>cut.z*.5:(cut.y>0.?d<0.:d>0.))discard;}}if(clipAxis>0){float d=source[clipAxis-1]-clipPosition;if(clipSlab>0.?abs(d)>clipSlab*.5:(clipReverse?d<0.:d>0.))discard;}
vec3 n=normalize(norm);if(!gl_FrontFacing)n=-n;vec3 light=normalize(vec3(-.45,.65,-1.));float d=max(0.,dot(n,light));float rim=pow(1.-abs(n.z),2.);float spec=pow(max(0.,dot(n,normalize(light+vec3(0.,0.,-1.)))),28.);
vec3 fill=normalize(vec3(.8,.3,-.6));float bounce=max(0.,dot(n,fill)); 
float softSpec=pow(max(0.,dot(n,normalize(light+vec3(0.,0.,-1.)))),tissueMaterial.x);
float hemi=.5+.5*n.y;vec3 linear=pow(baseColor,vec3(2.2))*(.29+.48*d+.14*bounce+.13*hemi);
vec3 c=tissueMode?pow(clamp(linear+vec3(.024,.014,.012)*rim+vec3(tissueMaterial.y*.32)*softSpec,0.,1.),vec3(1./2.2)):baseColor*(.44+.56*d)+vec3(.12,.18,.22)*rim+vec3(.17)*spec;
if(selected)c=mix(c,vec3(.45,.86,1.),.10);for(int i=0;i<16;i++){if(i>=deviationCount)break;if(distance(source,deviationSamples[i].xyz)<deviationRadius){c=mix(vec3(.12,.48,.95),vec3(.95,.22,.12),deviationSamples[i].w);break;}}if(sliceEnabled&&abs(dot(slicePlane.xyz,source)+slicePlane.w)<=.5)c=mix(c,vec3(1.,.72,.17),.90);if((pointCount>0&&distance(source,pointA)<pointRadius)||(pointCount>1&&distance(source,pointB)<pointRadius))c=vec3(1.,.88,.18);color=vec4(c,opacity);}`);
 program=g.createProgram();g.attachShader(program,v);g.attachShader(program,f);g.linkProgram(program);g.deleteShader(v);g.deleteShader(f);check(g.getProgramParameter(program,g.LINK_STATUS),"Atlas shader link failed");
 const loc=Object.fromEntries(["center","cameraOffset","view","aspect","immersive","vp","baseColor","pan","opacity","extraCuts[0]","clipAxis","clipPosition","clipReverse","clipSlab","layerOffset","objectPivot","objectShift","objectAngle","selected","slicePlane","sliceEnabled","pointCount","pointA","pointB","pointRadius","tissueMode","tissueMaterial","deviationCount","deviationSamples[0]","deviationRadius"].map(n=>[n,g.getUniformLocation(program,n)]));
 const attr=["p","n"].map(n=>g.getAttribLocation(program,n));
 const initialLungs=mesh.layers.some(l=>["LUL","LLL","RUL","RML","RLL"].includes(l.name));
 for(const l of mesh.layers){
  l.buffers=[l.pos,l.nor,l.idx].map((d,i)=>{const b=g.createBuffer(),target=i===2?g.ELEMENT_ARRAY_BUFFER:g.ARRAY_BUFFER;check(b,"GPU buffer allocation");keep.push(b);g.bindBuffer(target,b);g.bufferData(target,d,g.STATIC_DRAW);check(g.getError()===g.NO_ERROR,"Atlas GPU buffer failed");return b;});
  let sum=[0,0,0];for(let j=0;j<l.pos.length;j++)sum[j%3]+=l.pos[j];l.centroid=sum.map(v=>v/(l.pos.length/3));
  l.visible=initialLungs?!["airway","artery","vein"].includes(l.name):true;l.opacity=1;
 }
 const history=visibilityHistory(mesh.layers);
 const labels={airway:"Airways",artery:"Arteries",vein:"Veins",LUL:"Left upper lobe",LLL:"Left lower lobe",RUL:"Right upper lobe",RML:"Right middle lobe",RLL:"Right lower lobe"};
 const panel=el("details"),summary=el("summary","Anatomical objects"),body=el("div");panel.className="atlas-object-panel";body.className="atlas-object-body";panel.append(summary,body);controls.append(panel);
 const info=el("p"); info.className="atlas-object-info";body.append(info);
 const rows=new Map();
 function refreshObjects(){for(const [name,r] of rows){const l=mesh.layers.find(x=>x.name===name);if(!l)continue;r.box.checked=l.visible;r.select.setAttribute("aria-pressed",String(selected===name));r.alpha.value=String(Math.round(l.opacity*100));r.alphaText.textContent=r.alpha.value+"%";}info.textContent=selected?labels[selected]+" · "+mesh.layers.find(x=>x.name===selected).idx.length/3+" triangles · candidate surface":"Select an available object to inspect or isolate.";if(selected&&qualityLayers?.[selected]?.triangle_comparison){const q=qualityLayers[selected].triangle_comparison;if(Number.isFinite(q.max_sampled_upper_mm))info.textContent+=" · sampled deviation upper bound "+q.max_sampled_upper_mm.toFixed(2)+" mm";}if(selected){const l=mesh.layers.find(x=>x.name===selected),q=qualityLayers?.[selected];const fmt=(v,u)=>Number.isFinite(v)?v.toLocaleString(undefined,{maximumFractionDigits:2})+" "+u:"not reported";structureInfo.textContent=[labels[selected],["LUL","LLL"].includes(selected)?"Left lung / lobe":["RUL","RML","RLL"].includes(selected)?"Right lung / lobe":"Pulmonary network",l.idx.length/3+" displayed triangles","Source mask: "+fmt(q?.source_voxels,"voxels"),"Native mesh area: "+fmt(q?.surface_area_mm2,"mm²"),"Native mesh volume: "+fmt(q?.signed_volume_mm3,"mm³"),"Review: "+(q?.state||"not reported")].join(" · ");}else structureInfo.textContent="Select a structure.";isolate.disabled=!selected;restore.disabled=!isolation;undo.disabled=!history.available;quickIsolate.disabled=!selected;quickUndo.disabled=!history.available;selectionStatus.textContent=selected?labels[selected]:"No object selected";toolbarTitle.textContent=selected?"Anatomy tools · "+labels[selected]:"Anatomy tools";summary.textContent="Anatomical objects · "+mesh.layers.filter(l=>l.visible).length+"/"+mesh.layers.length+" visible";}
 const structureInspector=el("details"),structureTitle=el("summary","Selected structure evidence"),structureInfo=el("p","Select a structure.");structureInspector.append(structureTitle,structureInfo);body.append(structureInspector);
 const groups={left:["LUL","LLL"],right:["RUL","RML","RLL"],lobes:["LUL","LLL","RUL","RML","RLL"],network:["airway","artery","vein"]};
 const groupSelect=el("select");groupSelect.setAttribute("aria-label","Anatomical group");for(const [key,label] of [["","Choose group"],["left","Left lung lobes"],["right","Right lung lobes"],["lobes","All lobes"],["network","Airway and vascular networks"]]){const opt=el("option",label);opt.value=key;groupSelect.append(opt);}
 const groupIsolate=el("button","Isolate group");groupIsolate.type="button";groupIsolate.disabled=true;groupSelect.onchange=()=>{groupIsolate.disabled=!groups[groupSelect.value]?.some(n=>mesh.layers.some(l=>l.name===n));};groupIsolate.onclick=()=>{const group=groups[groupSelect.value];if(!group)return;history.remember();if(!isolation)isolation=mesh.layers.map(l=>l.visible);selected=null;for(const l of mesh.layers)l.visible=group.includes(l.name);change();};body.append(groupSelect,groupIsolate);
 const selectionStatus=el("small","No object selected"),quickIsolate=el("button","Isolate"),quickUndo=el("button","Undo visibility");quickIsolate.type=quickUndo.type="button";tools.prepend(selectionStatus,quickIsolate,quickUndo);
 const actions=el("div");actions.className="atlas-object-actions";const isolate=el("button","Isolate selected"),restore=el("button","Restore visibility"),all=el("button","Show all"),net=el("button","Networks only"),undo=el("button","Undo visibility");for(const b of [isolate,restore,all,net,undo])b.type="button";actions.append(isolate,restore,all,net,undo);body.append(actions);
 function change(){
  refreshObjects();if(quickScene&&quickIntent){
   const expected=sceneLayers(mesh.layers,quickIntent).present;
   if(mesh.layers.some(l=>l.visible!==expected.some(x=>x.name===l.name)||l.visible&&l.opacity!==(quickIntent==="context"&&!["airway","artery","vein"].includes(l.name)?.20:1))){quickScene.value="custom";quickStatus.textContent="Custom visibility · source review pending";quickIntent=null;}
  }draw();
 }
 for(const [name,labelText] of Object.entries(labels)){
  const l=mesh.layers.find(x=>x.name===name),row=el("div");row.className="atlas-object-row";row.dataset.layer=name;body.append(row);
  const label=el("span",labelText);if(!l){row.classList.add("atlas-object-missing");row.append(label,el("small","Not available in artifact"));continue;}
  const box=el("input");box.type="checkbox";box.setAttribute("aria-label","Show "+labelText);
  const select=el("button",labelText);select.type="button";select.className="atlas-object-select";
  const alpha=el("input");alpha.type="range";alpha.min="5";alpha.max="100";alpha.step="5";alpha.setAttribute("aria-label",labelText+" opacity");
  const alphaText=el("small");row.append(box,select,alpha,alphaText);rows.set(name,{box,select,alpha,alphaText});
  box.onchange=()=>{history.remember();l.visible=box.checked;isolation=null;change();};select.onclick=()=>{selected=selected===name?null:name;change();};alpha.oninput=()=>{l.opacity=Number(alpha.value)/100;change();};
 }
 isolate.onclick=()=>{if(!selected)return;history.remember();if(!isolation)isolation=mesh.layers.map(l=>l.visible);for(const l of mesh.layers)l.visible=l.name===selected;change();};
 restore.onclick=()=>{if(!isolation)return;history.remember();mesh.layers.forEach((l,i)=>l.visible=isolation[i]);isolation=null;change();};
 all.onclick=()=>{history.remember();isolation=null;for(const l of mesh.layers)l.visible=true;change();};
 net.onclick=()=>{history.remember();isolation=null;for(const l of mesh.layers)l.visible=["airway","artery","vein"].includes(l.name);change();};
 undo.onclick=()=>{if(history.undo()){isolation=null;change();}};quickUndo.onclick=undo.onclick;quickIsolate.onclick=isolate.onclick;
 const preset=el("select");preset.setAttribute("aria-label","Camera preset");const orientation=el("div");orientation.className="atlas-object-actions";const views=[["free","Free orbit"],["z","View from −Z"],["nz","View from +Z"],["x","View from +X"],["nx","View from −X"],["y","View from −Y"],["ny","View from +Y"]];for(const [value,name] of views){const o=el("option",name);o.value=value;preset.append(o);if(value!=="free"){const b=el("button",name.replace("View from ",""));b.type="button";b.setAttribute("aria-label",name);b.onclick=()=>{preset.value=value;preset.onchange();};orientation.append(b);}}preset.onchange=()=>{const v=cameraViews[preset.value];if(v){[yaw,pitch]=v;pan=[0,0];}draw();};
 const clipping=el("details"),clipSummary=el("summary","Clipping"),clipBody=el("div");clipping.className="atlas-clip-panel";clipBody.className="atlas-clip-body";clipping.append(clipSummary,clipBody);panel.addEventListener("toggle",()=>{if(panel.open)clipping.open=false;},{signal});clipping.addEventListener("toggle",()=>{if(clipping.open)panel.open=false;},{signal});
 const axis=el("select");axis.setAttribute("aria-label","Source coordinate clipping axis");for(const [i,t] of ["Off","X axis","Y axis","Z axis"].entries()){const o=el("option",t);o.value=String(i);axis.append(o);}
 const slider=el("input");slider.type="range";slider.min="-50";slider.max="50";slider.value="50";slider.setAttribute("aria-label","Clipping position relative to model center");const clipText=el("small","Clipping off");const reverse=el("input");reverse.type="checkbox";reverse.setAttribute("aria-label","Reverse clipping side");const revLabel=el("label","Reverse cut");revLabel.append(reverse);const slab=el("input");slab.type="range";slab.min="0";slab.max="100";slab.value="0";slab.setAttribute("aria-label","Slab thickness in millimetres");const slabLabel=el("label","Slab thickness · mm");slabLabel.append(slab);clipBody.append(axis,slider,revLabel,slabLabel,clipText);
 function updateClip(){clipAxis=Number(axis.value);clipPosition=Number(slider.value)/100*mesh.extent;clipReverse=reverse.checked;clipSlab=Number(slab.value)/1000;slider.disabled=reverse.disabled=slab.disabled=!clipAxis;clipText.textContent=clipAxis?"Source-coordinate cut · "+slider.value+"% of maximum extent · "+(clipSlab?"slab "+slab.value+" mm":clipReverse?"reversed":"forward"):"Clipping off";draw();}
 const multi=el("details"),multiTitle=el("summary","Additional section planes"),multiRows=[];multi.append(multiTitle);for(let i=0;i<3;i++){const row=el("div"),enabled=el("input"),position=el("input"),flip=el("input"),thickness=el("input");enabled.type=flip.type="checkbox";position.type=thickness.type="range";position.min="-50";position.max="50";position.value="0";thickness.min="0";thickness.max="100";thickness.value="0";const label=el("label",["Model X","Model Y","Model Z"][i]);label.append(enabled);const rev=el("label","Reverse");rev.append(flip);const slabLab=el("label","Slab mm (0 = half-space)");slabLab.append(thickness);position.setAttribute("aria-label",["X","Y","Z"][i]+" section position");row.append(label,position,rev,slabLab);multi.append(row);multiRows.push({enabled,position,flip,thickness});}
 function syncMulti(){extraPlanes=multiRows.flatMap((r,i)=>r.enabled.checked?[{axis:i+1,position:Number(r.position.value)*mesh.extent/100,reverse:r.flip.checked,slab:Number(r.thickness.value)/1000}]:[]);for(const r of multiRows)r.position.disabled=r.flip.disabled=r.thickness.disabled=!r.enabled.checked;draw();}
 for(const r of multiRows){r.enabled.onchange=r.flip.onchange=r.position.oninput=r.thickness.oninput=syncMulti;}const resetCuts=el("button","Clear additional cuts");resetCuts.type="button";resetCuts.onclick=()=>{for(const r of multiRows)r.enabled.checked=false;syncMulti();};multi.append(resetCuts);clipBody.append(multi);for(const r of multiRows)r.position.disabled=r.flip.disabled=r.thickness.disabled=true;
 axis.onchange=updateClip;slider.oninput=updateClip;reverse.onchange=updateClip;slab.oninput=updateClip;slider.disabled=reverse.disabled=slab.disabled=true;
 const style=el("select");style.setAttribute("aria-label","Anatomical appearance");for(const [v,t] of [["tissue","Tissue-inspired · soft shading"],["native-tissue","Tissue · native normals"],["scientific","Scientific colors"]]){const op=el("option",t);op.value=v;style.append(op);}style.value=appearanceMode;style.onchange=()=>{appearanceMode=style.value;draw();};const translucency=el("button","Translucent lobes");translucency.type="button";translucency.setAttribute("aria-pressed","false");
 translucency.onclick=()=>{const on=translucency.getAttribute("aria-pressed")!=="true";for(const l of mesh.layers)if(l.name!=="airway"&&l.name!=="artery"&&l.name!=="vein")l.opacity=on?.30:1;translucency.setAttribute("aria-pressed",String(on));translucency.textContent=on?"Opaque lobes":"Translucent lobes";change();};
 tools.append(style,translucency,preset,orientation,clipping);const help=el("small","Click: select · Drag: orbit · Shift + drag: pan · Scroll: zoom");tools.append(help);refreshObjects();

 const slice=el("select");slice.setAttribute("aria-label","Linked CT slice highlight");const off=el("option","CT slice highlight off");off.value="";slice.append(off);slice.disabled=true;tools.append(slice);
 let planeRows=[];function setPlanes(planes){planeRows=frame?planes.filter(p=>Number.isInteger(p.axis)&&p.axis>=0&&p.axis<3&&Number.isInteger(p.index)&&p.index>=0&&p.index<frame.shape[p.axis]):[];slice.replaceChildren(off);for(const p of planeRows){const o=el("option","CT "+"IJK"[p.axis]+" · "+p.index);o.value=String(p.axis);slice.append(o);}slice.disabled=!planeRows.length;linkedPlane=null;draw();}
 function selectPlane(axis,notify=true){slice.value=axis==null?"":String(axis);const p=planeRows.find(p=>String(p.axis)===slice.value);linkedPlane=null;if(p){const r=frame.modelToIJK[p.axis];linkedPlane=[...r.slice(0,3),r[3]+r.slice(0,3).reduce((t,v,i)=>t+v*mesh.center[i],0)-p.index];}if(notify&&typeof onPlaneChange==="function")onPlaneChange(p?{axis:p.axis,index:p.index}:null);draw();return !!p;}
 slice.onchange=()=>selectPlane(slice.value===""?null:Number(slice.value));
 const deviationToggle=el("input");deviationToggle.type="checkbox";deviationToggle.disabled=displayOnly||!frame||!qualityLayers;const deviationLabel=el("label","Sparse native deviation samples (select object)");deviationLabel.append(deviationToggle);const deviationStatus=el("small","Not a continuous quality map.");tools.append(deviationLabel,deviationStatus);deviationToggle.onchange=draw;
 const transformPanel=el("details"),transformSummary=el("summary","Move anatomical object · visual only"),objectPicker=el("select");transformPanel.append(transformSummary,objectPicker);objectPicker.setAttribute("aria-label","Object to move");for(const [name,label] of [["","Choose object"],...mesh.layers.map(l=>[l.name,labels[l.name]])]){const opt=el("option",label);opt.value=name;objectPicker.append(opt);}
 const moveInputs=[];for(const [i,label] of ["X translation (mm)","Y translation (mm)","Z translation (mm)","X rotation (degrees)","Y rotation (degrees)","Z rotation (degrees)"].entries()){const line=el("label",label),input=el("input");input.type="range";input.min=i>=3?"-180":"-100";input.max=i>=3?"180":"100";input.step="1";input.value="0";input.disabled=true;input.setAttribute("aria-label",label);line.append(input);transformPanel.append(line);moveInputs.push(input);}
 const resetObject=el("button","Restore original position");resetObject.type="button";const resetAll=el("button","Restore all anatomical positions");resetAll.type="button";transformPanel.append(resetObject,resetAll);tools.append(transformPanel);
 const syncObject=()=>{onNativePick?.(null);const name=objectPicker.value;if(name){const values=moveInputs.map(i=>Number(i.value));if(values.some(v=>v!==0))poses.set(name,poseFromControls(values));else poses.delete(name);}for(const i of moveInputs)i.disabled=!name;measure=false;measureButton.setAttribute("aria-pressed","false");measureButton.disabled=!frame||displayOnly||explosion>0||moved();saveMeasurement.disabled=moved()||explosion>0||picks.length!==2||!identity;measurement.textContent=moved()?poses.size+" moved object(s) · source picking, clipping, CT highlights and measurements paused. Restore all positions for spatial inspection.":"Original object positions restored.";draw();};
 objectPicker.onchange=()=>{const values=poses.get(objectPicker.value)?.values||[0,0,0,0,0,0];moveInputs.forEach((input,i)=>input.value=String(values[i]));syncObject();};for(const i of moveInputs)i.oninput=syncObject;resetObject.onclick=()=>{for(const i of moveInputs)i.value="0";syncObject();};resetAll.onclick=()=>{poses.clear();for(const i of moveInputs)i.value="0";syncObject();};
 const focusToggle=el("input");focusToggle.type="checkbox";const focusLabel=el("label","Ghost surrounding anatomy");focusLabel.append(focusToggle);focusToggle.onchange=()=>{contextual=focusToggle.checked;draw();};tools.append(focusLabel);

 const explode=el("input");explode.type="range";explode.min="0";explode.max="30";explode.value="0";explode.setAttribute("aria-label","Exploded view separation");const explodeLabel=el("label","Exploded view · visual only");explodeLabel.append(explode);tools.append(explodeLabel);
 const measureButton=el("button","Measure surface"),clearMeasure=el("button","Clear points"),measurement=el("small","Load CT imaging to enable linked slice highlights.");measureButton.type=clearMeasure.type="button";measureButton.disabled=!frame||displayOnly;clearMeasure.disabled=true;tools.append(measureButton,clearMeasure);if(displayOnly)measurement.textContent="Refined display only · measurements require native scientific geometry.";measurement.className="atlas-measurement";host.append(measurement);
 explode.oninput=()=>{onNativePick?.(null);explosion=Number(explode.value)/100;measure=false;measureButton.setAttribute("aria-pressed","false");measureButton.disabled=!frame||displayOnly||explosion>0||moved();saveMeasurement.disabled=moved()||explosion>0||picks.length!==2||!identity;measurement.textContent=explosion?"Exploded view · selection and measurements paused; restore separation to zero.":"Original spatial positions restored.";draw();};
 measureButton.onclick=()=>{measure=!measure;measureButton.setAttribute("aria-pressed",String(measure));measurement.textContent=measure?"Click two visible candidate surfaces. Nearest geometric intersection; not clinical measurement.":"Measurement mode off.";};
 clearMeasure.onclick=()=>{picks=[];clearMeasure.disabled=true;saveMeasurement.disabled=true;measurement.textContent="Points cleared.";draw();};
 function canvasHit(e){if(!active()||disposed||explosion||moved())return null;const rect=canvas.getBoundingClientRect(),w=canvas.width,h=canvas.height;if(!rect.width||!rect.height||!w||!h)return null;const scale=1.65*zoom/mesh.extent,c=Math.cos(yaw),s=Math.sin(yaw),t=Math.cos(pitch),u=Math.sin(pitch),inv=q=>{const x=q[0],y=t*q[1]+u*q[2],z=-u*q[1]+t*q[2];return [c*x-s*z,y,s*x+c*z];};const x=((e.clientX-rect.left)/rect.width*2-1-pan[0])/Math.min(1,h/w)/scale,y=(1-(e.clientY-rect.top)/rect.height*2-pan[1])/Math.min(1,w/h)/scale;
 const origin=inv([x,y,-10/scale]).map((v,i)=>v+cameraFocus[i]),dir=inv([0,0,1]);return rayHit(mesh.layers,origin,dir,p=>{const q=p.map((v,i)=>v-mesh.center[i]);return clipAccept(q,clipAxis,clipPosition,clipReverse,clipSlab)&&multiClipAccept(q,extraPlanes);});}
 function pick(e){if(!frame)return;const hit=canvasHit(e);if(!hit){measurement.textContent="No visible surface intersection.";return;}
 const ras=frame.rasFromModel.slice(0,3).map(r=>r[3]+hit.point.reduce((t,v,i)=>t+v*r[i],0));if(picks.length===2)picks=[];picks.push({...hit,ras});clearMeasure.disabled=false;saveMeasurement.disabled=picks.length!==2||!identity;measurement.textContent=picks.map((p,i)=>(i+1)+": "+p.layer+" RAS "+p.ras.map(v=>v.toFixed(2)).join(", ")+" mm").join(" | ")+(picks.length===2?" | Straight-line distance "+Math.hypot(...picks[0].ras.map((v,i)=>v-picks[1].ras[i])).toFixed(2)+" mm":" | Select second point");draw();}
 g.enable(g.DEPTH_TEST);caption.textContent=(displayOnly?"Refined display only · ":"Native scientific geometry · ")+mesh.triangles.toLocaleString()+" triangles · "+mesh.layers.length+" source layers · candidate geometry · soft tissue shading is visual only; native normals selectable · depth-sorted transparency approximate · review pending";
 function render(immersive,vp,w,h){
  g.useProgram(program);g.uniform3fv(loc.center,mesh.center);g.uniform3fv(loc.cameraOffset,cameraFocus.map((v,i)=>v-mesh.center[i]));g.uniform3f(loc.view,yaw,pitch,1.65*zoom/mesh.extent);g.uniform2f(loc.aspect,Math.min(1,h/w),Math.min(1,w/h));g.uniform1i(loc.immersive,immersive?1:0);g.uniform2fv(loc.pan,pan);g.uniform1i(loc.clipAxis,moved()?0:clipAxis);const cuts=Array(12).fill(0);if(!moved())for(const p of extraPlanes)cuts.splice((p.axis-1)*4,4,p.position,p.reverse?1:0,p.slab,1);g.uniform4fv(loc["extraCuts[0]"],cuts);g.uniform1f(loc.clipPosition,clipPosition);g.uniform1i(loc.clipReverse,clipReverse?1:0);g.uniform1f(loc.clipSlab,clipSlab);g.uniform1i(loc.sliceEnabled,linkedPlane&&!immersive&&!explosion&&!moved()?1:0);if(linkedPlane)g.uniform4fv(loc.slicePlane,linkedPlane);g.uniform1i(loc.pointCount,immersive||explosion||moved()?0:picks.length);g.uniform1f(loc.pointRadius,mesh.extent*.009);if(picks[0])g.uniform3fv(loc.pointA,picks[0].point.map((v,i)=>v-mesh.center[i]));if(picks[1])g.uniform3fv(loc.pointB,picks[1].point.map((v,i)=>v-mesh.center[i]));
  if(immersive)g.uniformMatrix4fv(loc.vp,false,vp);
  const visible=mesh.layers.filter(l=>l.visible).map(l=>({...l,opacity:!immersive?contextOpacity(l,selected,contextual):l.opacity,centroid:l.centroid.map((v,i)=>v+(!immersive?(poses.get(l.name)?.shift[i]||0):0)),sourceCentroid:l.centroid}));const ordered=immersive?[...visible.filter(l=>l.opacity===1),...visible.filter(l=>l.opacity<1)]:depthOrder(visible,yaw,pitch);g.uniform1i(loc.tissueMode,["tissue","native-tissue"].includes(appearanceMode)?1:0);const samples=deviationToggle.checked&&!displayOnly&&!immersive&&!moved()&&!explosion?deviationMarkers(qualityLayers?.[selected],frame,mesh.center):[];g.uniform1f(loc.deviationRadius,mesh.extent*.009);deviationStatus.textContent=samples.length?"Showing "+samples.length+" sparse samples · relative color, upper bound mm":"Not a continuous quality map; select a native object with published samples.";for(const l of ordered){g.uniform1i(loc.deviationCount,l.name===selected?samples.length:0);if(l.name===selected&&samples.length)g.uniform4fv(loc["deviationSamples[0]"],samples.flat());g.uniform3fv(loc.layerOffset,immersive?[0,0,0]:explodeOffset(l,mesh.center,mesh.extent,explosion));const pose=!immersive?poses.get(l.name):null;g.uniform3fv(loc.objectPivot,l.sourceCentroid.map((v,i)=>v-mesh.center[i]));g.uniform3fv(loc.objectShift,pose?.shift||[0,0,0]);g.uniform3fv(loc.objectAngle,pose?.angles||[0,0,0]);g.uniform3fv(loc.baseColor,appearance(l.name,l.color,appearanceMode));g.uniform2fv(loc.tissueMaterial,l.name==='airway'?[24,.11]:['artery','vein'].includes(l.name)?[36,.16]:[12,.045]);g.uniform1f(loc.opacity,l.opacity);g.uniform1i(loc.selected,selected===l.name?1:0);if(l.opacity<1){g.enable(g.BLEND);g.blendFunc(g.SRC_ALPHA,g.ONE_MINUS_SRC_ALPHA);g.depthMask(false);}else{g.disable(g.BLEND);g.depthMask(true);}for(let i=0;i<2;i++){g.bindBuffer(g.ARRAY_BUFFER,i===1?normalBuffer(l):l.buffers[i]);g.enableVertexAttribArray(attr[i]);g.vertexAttribPointer(attr[i],3,g.FLOAT,false,0,0);}g.bindBuffer(g.ELEMENT_ARRAY_BUFFER,l.buffers[2]);if(l.opacity<1&&!immersive){g.enable(g.CULL_FACE);g.cullFace(g.FRONT);g.drawElements(g.TRIANGLES,l.idx.length,g.UNSIGNED_INT,0);g.cullFace(g.BACK);g.drawElements(g.TRIANGLES,l.idx.length,g.UNSIGNED_INT,0);g.disable(g.CULL_FACE);}else g.drawElements(g.TRIANGLES,l.idx.length,g.UNSIGNED_INT,0);}g.depthMask(true);g.disable(g.BLEND);
 }
 let pendingFrame=0,resolution="auto",lastStats=-Infinity;
 const saved=new Map(),measurements=[];
 const quality=el("select"),perf=el("small");quality.setAttribute("aria-label","Render resolution");for(const [v,t] of [["auto","Adaptive"],["fast","Performance"],["balanced","Balanced"],["detail","Detail"]]){const op=el("option",t);op.value=v;quality.append(op);}quality.value=resolution;quality.onchange=()=>{resolution=quality.value;lastStats=-Infinity;draw();};tools.append(quality);
 const viewPanel=el("details"),viewTitle=el("summary","Saved views · session"),viewName=el("input"),viewList=el("select"),saveView=el("button","Save view"),loadView=el("button","Restore view"),deleteView=el("button","Remove view");viewName.placeholder="View name";viewName.maxLength=60;viewList.setAttribute("aria-label","Saved views");viewPanel.append(viewTitle,viewName,viewList,saveView,loadView,deleteView);tools.append(viewPanel);
 function updateViews(){viewList.replaceChildren(...[...saved.keys()].map(k=>{const o=el("option",k);o.value=k;return o;}));loadView.disabled=deleteView.disabled=!saved.size;}
 saveView.onclick=()=>{const name=viewName.value.trim();if(!name||(!saved.has(name)&&saved.size>=24))return;saved.set(name,{yaw,pitch,zoom,pan:[...pan],cameraFocus:[...cameraFocus],layers:mesh.layers.map(l=>({visible:l.visible,opacity:l.opacity})),axis:axis.value,cut:slider.value,reverse:reverse.checked,slab:slab.value,explode:explode.value,appearance:style.value,quality:quality.value,selected,contextual,poses:[...poses].map(([n,p])=>[n,[...p.values]]),multi:multiRows.map(r=>({enabled:r.enabled.checked,position:r.position.value,flip:r.flip.checked,thickness:r.thickness.value}))});updateViews();viewList.value=name;};
 loadView.onclick=()=>{const v=saved.get(viewList.value);if(!v)return;history.remember();isolation=null;({yaw,pitch,zoom}=v);pan=[...v.pan];cameraFocus=v.cameraFocus?[...v.cameraFocus]:[...mesh.center];mesh.layers.forEach((l,i)=>Object.assign(l,v.layers[i]));axis.value=v.axis;slider.value=v.cut;reverse.checked=v.reverse;slab.value=v.slab;explode.value=v.explode;style.value=v.appearance;quality.value=v.quality;preset.value="free";selected=v.selected||null;contextual=!!v.contextual;focusToggle.checked=contextual;poses.clear();for(const [n,vals] of v.poses||[])if(mesh.layers.some(l=>l.name===n))poses.set(n,poseFromControls(vals));objectPicker.onchange();for(let i=0;i<multiRows.length;i++){const r=multiRows[i],m=v.multi?.[i];r.enabled.checked=!!m?.enabled;r.position.value=m?.position??"0";r.flip.checked=!!m?.flip;r.thickness.value=m?.thickness??"0";}syncMulti();style.onchange();quality.onchange();updateClip();explode.oninput();change();};deleteView.onclick=()=>{saved.delete(viewList.value);updateViews();};updateViews();
 const scenePreset=el("select");scenePreset.setAttribute("aria-label","Inspection presets");for(const [v,t] of [["","Choose inspection preset"],["all","Complete anatomy"],["network","Networks only"],["left","Left lobes"],["right","Right lobes"],["section","Central three-plane section"]]){const o=el("option",t);o.value=v;scenePreset.append(o);}viewPanel.append(scenePreset);scenePreset.onchange=()=>{const v=scenePreset.value;if(!v)return;history.remember();isolation=null;selected=null;contextual=false;focusToggle.checked=false;poses.clear();objectPicker.value="";objectPicker.onchange();explode.value="0";explode.oninput();axis.value="0";updateClip();for(const r of multiRows){r.enabled.checked=v==="section";r.position.value="0";r.flip.checked=false;r.thickness.value="0";}syncMulti();const names=groups[v];for(const l of mesh.layers)l.visible=!names||names.includes(l.name);change();scenePreset.value="";};
 const measurePanel=el("details"),measureTitle=el("summary","Measurement annotations · session"),measureName=el("input"),saveMeasurement=el("button","Record distance"),exportMeasurements=el("button","Export measurements"),measureList=el("ol");measureName.placeholder="Annotation (optional)";measureName.maxLength=120;measurePanel.append(measureTitle,measureName,saveMeasurement,exportMeasurements,measureList);tools.append(measurePanel);saveMeasurement.disabled=exportMeasurements.disabled=true;
 saveMeasurement.onclick=()=>{if(displayOnly||explosion||moved()||!identity||picks.length!==2||measurements.length>=100)return;const points=picks.map(p=>({layer:p.layer,triangle:p.triangle,ras_mm:[...p.ras]}));const distance_mm=Math.hypot(...points[0].ras_mm.map((v,i)=>v-points[1].ras_mm[i]));measurements.push({annotation:measureName.value.trim(),points,distance_mm});measureList.append(el("li",(measureName.value.trim()||"Distance")+" · "+distance_mm.toFixed(2)+" mm"));exportMeasurements.disabled=!identity;};
 exportMeasurements.onclick=()=>{if(!identity||!measurements.length)return;const data={schema:"pulmo.surface-measurements/1",identity,geometry:"native candidate",clinical_validation:false,measurements};const url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:"application/json"}));const a=el("a");a.href=url;a.download="pulmosimu-surface-measurements.json";a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);};
 perf.className="atlas-performance";host.append(perf);
 function draw(){if(disposed||session||pendingFrame||!active())return;pendingFrame=root.requestAnimationFrame(()=>{pendingFrame=0;paint();});}
 function paint(){
  if(disposed||session||!active()||g.isContextLost()||!canvas.clientWidth||!canvas.clientHeight)return;
  const start=performance.now(),mode=resolution==="auto"?(drag?"fast":"balanced"):resolution,ratio=Math.min(root.devicePixelRatio||1,mode==="detail"?2:mode==="fast"?.75:1.25),maxW=mode==="fast"?1000:1800,maxH=mode==="fast"?700:1200;
  const w=Math.max(1,Math.min(maxW,Math.round(canvas.clientWidth*ratio))),h=Math.max(1,Math.min(maxH,Math.round(canvas.clientHeight*ratio)));
  if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h;}
  canvas.dataset.visibleLayers=mesh.layers.filter(l=>l.visible).map(l=>l.name).join(",");g.bindFramebuffer(g.FRAMEBUFFER,null);g.viewport(0,0,w,h);g.clearColor(.035,.045,.055,1);g.clear(g.COLOR_BUFFER_BIT|g.DEPTH_BUFFER_BIT);render(false,null,w,h);if(start-lastStats>350){lastStats=start;perf.textContent=w+" × "+h+" render pixels · "+(performance.now()-start).toFixed(1)+" ms CPU submission · "+Math.round(mesh.layers.reduce((n,l)=>n+l.pos.byteLength+l.nor.byteLength+l.idx.byteLength,0)/1048576)+" MiB geometry buffers per copy";}
 }
 function scale(s){zoom=Math.min(4,Math.max(.3,zoom*s));draw();}
 home.onclick=()=>{yaw=.35;pitch=.15;zoom=1;pan=[0,0];cameraFocus=[...mesh.center];preset.value="free";draw();};zoomIn.onclick=()=>scale(1.2);zoomOut.onclick=()=>scale(1/1.2);
 canvas.addEventListener("pointerdown",e=>{if(e.button!==0)return;if(measure){pick(e);return;}drag=[e.clientX,e.clientY];gesture={x:e.clientX,y:e.clientY,moved:false};canvas.setPointerCapture(e.pointerId);},{signal});
 canvas.addEventListener("pointermove",e=>{if(drag){if(gesture&&!gesture.moved){if(Math.hypot(e.clientX-gesture.x,e.clientY-gesture.y)<5)return;gesture.moved=true;}if(e.shiftKey){pan[0]+=2*(e.clientX-drag[0])/Math.max(1,canvas.clientWidth);pan[1]-=2*(e.clientY-drag[1])/Math.max(1,canvas.clientHeight);}else{preset.value="free";yaw+=(e.clientX-drag[0])*.009;pitch=Math.max(-1.57,Math.min(1.57,pitch+(e.clientY-drag[1])*.009));}drag=[e.clientX,e.clientY];draw();}},{signal});
 canvas.addEventListener("pointerup",e=>{if(gesture&&!gesture.moved&&!e.shiftKey&&!moved()){const hit=canvasHit(e);selected=hit?hit.layer:null;if(hit&&frame&&!displayOnly&&typeof onNativePick==="function"){const ijk=frame.modelToIJK.slice(0,3).map(r=>Math.round(r[3]+hit.point.reduce((a,x,j)=>a+x*r[j],0)));onNativePick(ijk.every((n,i)=>n>=0&&n<frame.shape[i])?ijk:null);}else if(typeof onNativePick==="function")onNativePick(null);change();}drag=null;gesture=null;draw();},{signal});
 for(const e of ["pointercancel","lostpointercapture"])canvas.addEventListener(e,()=>{drag=null;gesture=null;draw();},{signal});
 canvas.addEventListener("wheel",e=>{e.preventDefault();scale(Math.exp(-e.deltaY*.001));},{signal,passive:false});
 canvas.addEventListener("keydown",e=>{if(e.key==="Escape"){selected=null;toolbar.open=false;change();return;}if(e.ctrlKey||e.altKey||e.metaKey||e.isComposing)return;const k=e.key.toLowerCase();if(k==="r"||k==="+"||k==="="||k==="-"){(k==="r"?home:k==="-"?zoomOut:zoomIn).click();e.preventDefault();}},{signal});root.addEventListener("resize",draw,{signal});const observer=typeof ResizeObserver==="function"?new ResizeObserver(draw):null;observer?.observe(canvas);
 function xrFrame(_,frame){
  if(disposed||!active()){session?.end().catch(()=>{});return;}const s=frame.session;s.requestAnimationFrame(xrFrame);const pose=frame.getViewerPose(ref);if(!pose)return;
  const layer=s.renderState.baseLayer;g.bindFramebuffer(g.FRAMEBUFFER,layer.framebuffer);g.clearColor(.035,.045,.055,1);g.clear(g.COLOR_BUFFER_BIT|g.DEPTH_BUFFER_BIT);
  for(const view of pose.views){const p=layer.getViewport(view);g.viewport(p.x,p.y,p.width,p.height);render(true,mul(view.projectionMatrix,view.transform.inverse.matrix),p.width,p.height);}
 }
 xrButton.disabled=displayOnly||!root.navigator?.xr||!root.XRWebGLLayer;
 if(!xrButton.disabled)root.navigator.xr.isSessionSupported("immersive-vr").then(ok=>{if(!disposed)xrButton.disabled=!ok;}).catch(()=>{xrButton.disabled=true;});
 xrButton.onclick=async()=>{
  if(disposed||!active()||moved())return;if(session){await session.end();return;}xrButton.disabled=true;
  try{const next=await root.navigator.xr.requestSession("immersive-vr");if(disposed||!active()){await next.end();return;}session=next;
   next.addEventListener("end",()=>{session=null;if(!disposed){xrButton.textContent="Enter atlas VR";xrButton.disabled=false;draw();}},{once:true});
   await g.makeXRCompatible();if(disposed||!active()){await next.end();return;}
   next.updateRenderState({baseLayer:new root.XRWebGLLayer(next,g)});ref=await next.requestReferenceSpace("local");xrButton.textContent="Exit atlas VR";xrButton.disabled=false;next.requestAnimationFrame(xrFrame);
  }catch(e){if(session)try{await session.end();}catch{}session=null;if(!disposed){caption.textContent="VR unavailable: "+e.message;xrButton.disabled=false;draw();}}
 };
 function clear(){if(disposed)return;disposed=true;if(pendingFrame)root.cancelAnimationFrame(pendingFrame);pendingFrame=0;observer?.disconnect();abort.abort();if(session)session.end().catch(()=>{});for(const b of keep)g.deleteBuffer(b);g.deleteProgram(program);}
 canvas.addEventListener("webglcontextlost",e=>{e.preventDefault();clear();caption.textContent="GPU context lost; reopen the atlas";},{signal});
 function snapshotView(){return {yaw,pitch,zoom,pan:[...pan],cameraFocus:[...cameraFocus],selected,appearance:style.value,layers:Object.fromEntries(mesh.layers.map(l=>[l.name,{visible:l.visible,opacity:l.opacity}]))};}
 function restoreView(state){if(!state||![state.yaw,state.pitch,state.zoom,...(state.pan||[])].every(Number.isFinite)||state.pan?.length!==2)return;({yaw,pitch,zoom}=state);pan=[...state.pan];cameraFocus=Array.isArray(state.cameraFocus)&&state.cameraFocus.length===3&&state.cameraFocus.every(Number.isFinite)?[...state.cameraFocus]:[...mesh.center];selected=mesh.layers.some(l=>l.name===state.selected)?state.selected:null;for(const l of mesh.layers){const old=state.layers?.[l.name];if(old&&typeof old.visible==="boolean"&&Number.isFinite(old.opacity)){l.visible=old.visible;l.opacity=Math.max(.05,Math.min(1,old.opacity));}else l.visible=false;}if(!mesh.layers.some(l=>l.visible))for(const l of mesh.layers)l.visible=true;if(["tissue","native-tissue","scientific"].includes(state.appearance)){style.value=state.appearance;style.onchange();}change();}
 quickScene=el("select");quickStatus=el("span");quickScene.setAttribute("aria-label","Quick anatomy visualization");quickStatus.className="ll-atlas-view-status";quickStatus.setAttribute("role","status");
 for(const [v,t] of [["custom","Custom visibility"],["lungs","Lungs"],["context","Translucent lungs + networks"],["networks","Networks only"],["airway","Airways only"],["artery","Arteries only"],["vein","Veins only"]]){const availability=v==="custom"?null:sceneLayers(mesh.layers,v);const opt=el("option",t+(availability&&!availability.present.length?" (not published)":""));opt.value=v;opt.disabled=!!availability&&!availability.present.length;quickScene.append(opt);}
 quickScene.value=initialLungs?"lungs":"networks";quickIntent=quickScene.value;const registryButton=el("button","Anatomy registry");registryButton.type="button";registryButton.onclick=()=>document.dispatchEvent(new Event("pulmo-open-anatomy-registry"));
 const quick=el("div");quick.className="ll-atlas-quick";quick.append(quickScene,registryButton,quickStatus);tools.prepend(quick);
 function chooseScene(scene){
  if(disposed||!active()||!scene)return false;
  const {present,missing}=sceneLayers(mesh.layers,scene);if(!present.length){quickStatus.textContent="Requested layer not published.";return false;}
  history.remember();isolation=null;selected=present.length===1?present[0].name:null;contextual=false;focusToggle.checked=false;
  poses.clear();objectPicker.value="";objectPicker.onchange();explode.value="0";explode.oninput();axis.value="0";updateClip();for(const r of multiRows){r.enabled.checked=false;}syncMulti();picks=[];clearMeasure.disabled=true;saveMeasurement.disabled=true;onNativePick?.(null);
  for(const l of mesh.layers){l.visible=present.some(x=>x.name===l.name);l.opacity=scene==="context"&&!["airway","artery","vein"].includes(l.name)?.20:1;}
  const fit=layerFit(present);cameraFocus=fit.center;zoom=Math.max(.3,Math.min(4,mesh.extent/(1.85*fit.radius)));yaw=0;pitch=0;pan=[0,0];preset.value="z";quickStatus.textContent=missing.length?"Unavailable: "+missing.join(", "):scene==="context"?"Translucent context · illustrative colors":"Source layers · review pending";
  quickIntent=scene;quickScene.value=["lungs","context","networks","airway","artery","vein"].includes(scene)?scene:"custom";change();return true;
 }
 quickScene.onchange=()=>{if(quickScene.value!=="custom"&&!chooseScene(quickScene.value)){quickScene.value="custom";}};
 function focusLayer(name){return mesh.layers.some(l=>l.name===name)&&chooseScene(name);}
 // Initial framing fits only the displayed layers, not a hidden network.
 const firstFit=layerFit(mesh.layers.filter(l=>l.visible));if(firstFit){cameraFocus=firstFit.center;zoom=Math.max(.3,Math.min(4,mesh.extent/(1.85*firstFit.radius)));}
 draw();return {clear,mesh,setPlanes,selectPlane,snapshotView,restoreView,focusLayer};
}
root.PulmoHostedAtlas=Object.freeze({parse,mul,create,frameContract,rayHit,appearance,depthOrder,visibilityHistory,cameraViews,clipAccept,multiClipAccept,explodeOffset,deviationMarkers,contextOpacity,poseFromControls,layerFit,sceneLayers});
if(typeof module!=="undefined")module.exports=root.PulmoHostedAtlas;
})(globalThis);

