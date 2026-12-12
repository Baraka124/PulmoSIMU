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
function create(host,bytes,active){
 const mesh=parse(bytes),abort=new AbortController(),signal=abort.signal;
 const el=(tag,text)=>{const e=document.createElement(tag);if(text)e.textContent=text;return e;};
 const controls=el("div"),canvas=el("canvas"),caption=el("p"),xrButton=el("button","Enter atlas VR"),home=el("button","Reset view"),zoomIn=el("button","+"),zoomOut=el("button","−");
 controls.className="atlas-layers";canvas.className="field-chart atlas-canvas";caption.className="atlas-caption";canvas.setAttribute("aria-label","Interactive research atlas");canvas.style.touchAction="none";
 for(const b of [xrButton,home,zoomIn,zoomOut])b.type="button";
 const tools=el("div");tools.className="atlas-tools";tools.append(home,zoomOut,zoomIn,xrButton);host.append(controls,tools,canvas,caption);
 let disposed=false,session=null,ref=null,drag=null,yaw=.35,pitch=.15,zoom=1,pan=[0,0],clipAxis=0,clipPosition=1,selected=null,isolation=null,program;
 const g=canvas.getContext("webgl2",{alpha:false,antialias:true,xrCompatible:true});check(g,"WebGL2 unavailable");
 const keep=[];
 function compile(type,source){const h=g.createShader(type);g.shaderSource(h,source);g.compileShader(h);check(g.getShaderParameter(h,g.COMPILE_STATUS),"Atlas shader failed");return h;}
 const v=compile(g.VERTEX_SHADER,`#version 300 es
 precision highp float;in vec3 p;in vec3 n;uniform vec3 center;uniform vec3 view;uniform vec2 aspect;uniform bool immersive;uniform mat4 vp;uniform vec2 pan;out vec3 norm;out vec3 source;
 vec3 rot(vec3 a){float c=cos(view.x),s=sin(view.x),t=cos(view.y),u=sin(view.y);vec3 b=vec3(c*a.x+s*a.z,a.y,-s*a.x+c*a.z);return vec3(b.x,t*b.y-u*b.z,u*b.y+t*b.z);}
 void main(){vec3 q=p-center;source=q;if(immersive){norm=n;gl_Position=vp*vec4(q+vec3(0.,0.,-.85),1.);}else{q=rot(q)*view.z;norm=rot(n);gl_Position=vec4(q.xy*aspect+pan,q.z*.12,1.);}}`);
 const f=compile(g.FRAGMENT_SHADER,`#version 300 es
 precision highp float;in vec3 norm;in vec3 source;uniform vec3 baseColor;uniform float opacity;uniform int clipAxis;uniform float clipPosition;uniform bool selected;out vec4 color;
void main(){if(clipAxis>0&&source[clipAxis-1]>clipPosition)discard;
vec3 n=normalize(norm);if(!gl_FrontFacing)n=-n;vec3 light=normalize(vec3(-.45,.65,-1.));float d=max(0.,dot(n,light));float rim=pow(1.-abs(n.z),2.);float spec=pow(max(0.,dot(n,normalize(light+vec3(0.,0.,-1.)))),28.);
vec3 c=baseColor*(.44+.56*d)+vec3(.12,.18,.22)*rim+vec3(.17)*spec;if(selected)c=mix(c,vec3(.45,.86,1.),.24);color=vec4(c,opacity);}`);
 program=g.createProgram();g.attachShader(program,v);g.attachShader(program,f);g.linkProgram(program);g.deleteShader(v);g.deleteShader(f);check(g.getProgramParameter(program,g.LINK_STATUS),"Atlas shader link failed");
 const loc=Object.fromEntries(["center","view","aspect","immersive","vp","baseColor","pan","opacity","clipAxis","clipPosition","selected"].map(n=>[n,g.getUniformLocation(program,n)]));
 const attr=["p","n"].map(n=>g.getAttribLocation(program,n));
 const initialNetwork=mesh.layers.some(l=>["airway","artery","vein"].includes(l.name));
 for(const l of mesh.layers){
  l.buffers=[l.pos,l.nor,l.idx].map((d,i)=>{const b=g.createBuffer(),target=i===2?g.ELEMENT_ARRAY_BUFFER:g.ARRAY_BUFFER;check(b,"GPU buffer allocation");keep.push(b);g.bindBuffer(target,b);g.bufferData(target,d,g.STATIC_DRAW);check(g.getError()===g.NO_ERROR,"Atlas GPU buffer failed");return b;});
  l.visible=!initialNetwork||["airway","artery","vein"].includes(l.name);l.opacity=["LUL","LLL","RUL","RML","RLL"].includes(l.name)?.30:1;
 }
 const labels={airway:"Airways",artery:"Arteries",vein:"Veins",LUL:"Left upper lobe",LLL:"Left lower lobe",RUL:"Right upper lobe",RML:"Right middle lobe",RLL:"Right lower lobe"};
 const panel=el("details"),summary=el("summary","Anatomical objects"),body=el("div");panel.className="atlas-object-panel";body.className="atlas-object-body";panel.append(summary,body);controls.append(panel);
 const info=el("p"); info.className="atlas-object-info";body.append(info);
 const rows=new Map();
 function refreshObjects(){for(const [name,r] of rows){const l=mesh.layers.find(x=>x.name===name);if(!l)continue;r.box.checked=l.visible;r.select.setAttribute("aria-pressed",String(selected===name));r.alpha.value=String(Math.round(l.opacity*100));r.alphaText.textContent=r.alpha.value+"%";}info.textContent=selected?labels[selected]+" · "+mesh.layers.find(x=>x.name===selected).idx.length/3+" triangles · candidate surface":"Select an available object to inspect or isolate.";isolate.disabled=!selected;restore.disabled=!isolation;summary.textContent="Anatomical objects · "+mesh.layers.filter(l=>l.visible).length+"/"+mesh.layers.length+" visible";}
 const actions=el("div");actions.className="atlas-object-actions";const isolate=el("button","Isolate selected"),restore=el("button","Restore visibility"),all=el("button","Show all"),net=el("button","Networks only");for(const b of [isolate,restore,all,net])b.type="button";actions.append(isolate,restore,all,net);body.append(actions);
 function change(){refreshObjects();draw();}
 for(const [name,labelText] of Object.entries(labels)){
  const l=mesh.layers.find(x=>x.name===name),row=el("div");row.className="atlas-object-row";row.dataset.layer=name;body.append(row);
  const label=el("span",labelText);if(!l){row.classList.add("atlas-object-missing");row.append(label,el("small","Not available in artifact"));continue;}
  const box=el("input");box.type="checkbox";box.setAttribute("aria-label","Show "+labelText);
  const select=el("button",labelText);select.type="button";select.className="atlas-object-select";
  const alpha=el("input");alpha.type="range";alpha.min="5";alpha.max="100";alpha.step="5";alpha.setAttribute("aria-label",labelText+" opacity");
  const alphaText=el("small");row.append(box,select,alpha,alphaText);rows.set(name,{box,select,alpha,alphaText});
  box.onchange=()=>{l.visible=box.checked;isolation=null;change();};select.onclick=()=>{selected=selected===name?null:name;change();};alpha.oninput=()=>{l.opacity=Number(alpha.value)/100;change();};
 }
 isolate.onclick=()=>{if(!selected)return;if(!isolation)isolation=mesh.layers.map(l=>l.visible);for(const l of mesh.layers)l.visible=l.name===selected;change();};
 restore.onclick=()=>{if(!isolation)return;mesh.layers.forEach((l,i)=>l.visible=isolation[i]);isolation=null;change();};
 all.onclick=()=>{isolation=null;for(const l of mesh.layers)l.visible=true;change();};
 net.onclick=()=>{isolation=null;for(const l of mesh.layers)l.visible=["airway","artery","vein"].includes(l.name);change();};
 const preset=el("select");preset.setAttribute("aria-label","Camera preset");for(const [value,name] of [["free","Free orbit"],["z","Z-axis view"],["x","X-axis view"],["y","Y-axis view"]]){const o=el("option",name);o.value=value;preset.append(o);}preset.onchange=()=>{if(preset.value==="z"){yaw=0;pitch=0;}if(preset.value==="x"){yaw=Math.PI/2;pitch=0;}if(preset.value==="y"){yaw=0;pitch=Math.PI/2;}draw();};
 const clipping=el("details"),clipSummary=el("summary","Clipping"),clipBody=el("div");clipping.className="atlas-clip-panel";clipBody.className="atlas-clip-body";clipping.append(clipSummary,clipBody);
 const axis=el("select");axis.setAttribute("aria-label","Source coordinate clipping axis");for(const [i,t] of ["Off","X axis","Y axis","Z axis"].entries()){const o=el("option",t);o.value=String(i);axis.append(o);}
 const slider=el("input");slider.type="range";slider.min="-50";slider.max="50";slider.value="50";slider.setAttribute("aria-label","Clipping position relative to model center");const clipText=el("small","Clipping off");clipBody.append(axis,slider,clipText);
 function updateClip(){clipAxis=Number(axis.value);clipPosition=Number(slider.value)/100*mesh.extent;slider.disabled=!clipAxis;clipText.textContent=clipAxis?"Source-coordinate cut · "+slider.value+"% of maximum extent":"Clipping off";draw();}
 axis.onchange=updateClip;slider.oninput=updateClip;slider.disabled=true;
 tools.append(preset,clipping);const help=el("small","Drag: orbit · Shift + drag: pan · Scroll: zoom");tools.append(help);refreshObjects();
 g.enable(g.DEPTH_TEST);caption.textContent=mesh.triangles.toLocaleString()+" triangles · "+mesh.layers.length+" source layers · candidate geometry · transparency approximate · review pending";
 function render(immersive,vp,w,h){
  g.useProgram(program);g.uniform3fv(loc.center,mesh.center);g.uniform3f(loc.view,yaw,pitch,1.65*zoom/mesh.extent);g.uniform2f(loc.aspect,Math.min(1,h/w),Math.min(1,w/h));g.uniform1i(loc.immersive,immersive?1:0);g.uniform2fv(loc.pan,pan);g.uniform1i(loc.clipAxis,clipAxis);g.uniform1f(loc.clipPosition,clipPosition);
  if(immersive)g.uniformMatrix4fv(loc.vp,false,vp);
  const visible=mesh.layers.filter(l=>l.visible);const ordered=[...visible.filter(l=>l.opacity===1),...visible.filter(l=>l.opacity<1)];for(const l of ordered){g.uniform3fv(loc.baseColor,l.color);g.uniform1f(loc.opacity,l.opacity);g.uniform1i(loc.selected,selected===l.name?1:0);if(l.opacity<1){g.enable(g.BLEND);g.blendFunc(g.SRC_ALPHA,g.ONE_MINUS_SRC_ALPHA);g.depthMask(false);}else{g.disable(g.BLEND);g.depthMask(true);}for(let i=0;i<2;i++){g.bindBuffer(g.ARRAY_BUFFER,l.buffers[i]);g.enableVertexAttribArray(attr[i]);g.vertexAttribPointer(attr[i],3,g.FLOAT,false,0,0);}g.bindBuffer(g.ELEMENT_ARRAY_BUFFER,l.buffers[2]);g.drawElements(g.TRIANGLES,l.idx.length,g.UNSIGNED_INT,0);}g.depthMask(true);g.disable(g.BLEND);
 }
 function draw(){
  if(disposed||session||!active()||g.isContextLost())return;
  const w=Math.max(1,Math.min(1800,Math.round(canvas.clientWidth*(root.devicePixelRatio||1)))),h=Math.max(1,Math.min(1200,Math.round(canvas.clientHeight*(root.devicePixelRatio||1))));
  if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h;}
  g.bindFramebuffer(g.FRAMEBUFFER,null);g.viewport(0,0,w,h);g.clearColor(.035,.045,.055,1);g.clear(g.COLOR_BUFFER_BIT|g.DEPTH_BUFFER_BIT);render(false,null,w,h);
 }
 function scale(s){zoom=Math.min(4,Math.max(.3,zoom*s));draw();}
 home.onclick=()=>{yaw=.35;pitch=.15;zoom=1;pan=[0,0];preset.value="free";draw();};zoomIn.onclick=()=>scale(1.2);zoomOut.onclick=()=>scale(1/1.2);
 canvas.addEventListener("pointerdown",e=>{drag=[e.clientX,e.clientY];canvas.setPointerCapture(e.pointerId);},{signal});
 canvas.addEventListener("pointermove",e=>{if(drag){if(e.shiftKey){pan[0]+=2*(e.clientX-drag[0])/Math.max(1,canvas.clientWidth);pan[1]-=2*(e.clientY-drag[1])/Math.max(1,canvas.clientHeight);}else{preset.value="free";yaw+=(e.clientX-drag[0])*.009;pitch=Math.max(-1.57,Math.min(1.57,pitch+(e.clientY-drag[1])*.009));}drag=[e.clientX,e.clientY];draw();}},{signal});
 for(const e of ["pointerup","pointercancel","lostpointercapture"])canvas.addEventListener(e,()=>drag=null,{signal});
 canvas.addEventListener("wheel",e=>{e.preventDefault();scale(Math.exp(-e.deltaY*.001));},{signal,passive:false});
 root.addEventListener("resize",draw,{signal});const observer=typeof ResizeObserver==="function"?new ResizeObserver(draw):null;observer?.observe(canvas);
 function xrFrame(_,frame){
  if(disposed||!active()){session?.end().catch(()=>{});return;}const s=frame.session;s.requestAnimationFrame(xrFrame);const pose=frame.getViewerPose(ref);if(!pose)return;
  const layer=s.renderState.baseLayer;g.bindFramebuffer(g.FRAMEBUFFER,layer.framebuffer);g.clearColor(.035,.045,.055,1);g.clear(g.COLOR_BUFFER_BIT|g.DEPTH_BUFFER_BIT);
  for(const view of pose.views){const p=layer.getViewport(view);g.viewport(p.x,p.y,p.width,p.height);render(true,mul(view.projectionMatrix,view.transform.inverse.matrix),p.width,p.height);}
 }
 xrButton.disabled=!root.navigator?.xr||!root.XRWebGLLayer;
 if(!xrButton.disabled)root.navigator.xr.isSessionSupported("immersive-vr").then(ok=>{if(!disposed)xrButton.disabled=!ok;}).catch(()=>{xrButton.disabled=true;});
 xrButton.onclick=async()=>{
  if(disposed||!active())return;if(session){await session.end();return;}xrButton.disabled=true;
  try{const next=await root.navigator.xr.requestSession("immersive-vr");if(disposed||!active()){await next.end();return;}session=next;
   next.addEventListener("end",()=>{session=null;if(!disposed){xrButton.textContent="Enter atlas VR";xrButton.disabled=false;draw();}},{once:true});
   await g.makeXRCompatible();if(disposed||!active()){await next.end();return;}
   next.updateRenderState({baseLayer:new root.XRWebGLLayer(next,g)});ref=await next.requestReferenceSpace("local");xrButton.textContent="Exit atlas VR";xrButton.disabled=false;next.requestAnimationFrame(xrFrame);
  }catch(e){if(session)try{await session.end();}catch{}session=null;if(!disposed){caption.textContent="VR unavailable: "+e.message;xrButton.disabled=false;draw();}}
 };
 function clear(){if(disposed)return;disposed=true;observer?.disconnect();abort.abort();if(session)session.end().catch(()=>{});for(const b of keep)g.deleteBuffer(b);g.deleteProgram(program);}
 canvas.addEventListener("webglcontextlost",e=>{e.preventDefault();clear();caption.textContent="GPU context lost; reopen the atlas";},{signal});
 draw();return {clear,mesh};
}
root.PulmoHostedAtlas=Object.freeze({parse,mul,create});
if(typeof module!=="undefined")module.exports=root.PulmoHostedAtlas;
})(globalThis);

