/* Native GLB surfaces transformed by the source-linked RAS kinematic map. */
(function(root,factory){const api=factory();if(typeof module==="object"&&module.exports)module.exports=api;else root.PulmoHostedCoupledRespiration=api;})(typeof globalThis!=="undefined"?globalThis:this,function(){
 const lobes=["LUL","LLL","RUL","RML","RLL"],palette=[[.23,.67,.83],[.24,.49,.73],[.86,.68,.31],[.82,.45,.34],[.65,.43,.76]];
 const tissue=[[.73,.46,.43],[.64,.36,.35],[.75,.48,.44],[.79,.52,.46],[.65,.38,.35]];
 const finite=(v,n)=>Array.isArray(v)&&v.length===n&&v.every(Number.isFinite);
 function mapPoint(p,k,u,pivot,a,b){
  const t=Math.max(0,Math.min(1,(k.at(-1)-p[2])/(k.at(-1)-k[0])));let i=0;
  while(i<k.length-2&&p[2]>k[i+1])i++;
  const alpha=Math.max(0,Math.min(1,(p[2]-k[i])/(k[i+1]-k[i]))),dz=u[i]+alpha*(u[i+1]-u[i]);
  return [pivot[0]+(p[0]-pivot[0])*(1+a*t),pivot[1]+(p[1]-pivot[1])*(1+b*t),p[2]+dz];
 }
 function displayArtifacts(d,assets,group){
  const one=(name,sha)=>assets.find(a=>a.group===group&&a.name===name&&a.sha256===sha&&d.assets?.[name]?.sha256===sha&&d.assets[name].bytes===a.bytes);
  const surface=one("motion-display.glb",d.display_surface_sha256),quality=one("motion-display-quality.json",d.display_quality_sha256);
  if(!group||group==="anatomy"||!surface||!quality)throw Error("Published motion display identity mismatch");
  return {surface,quality};
 }
 function validateDisplayQuality(d,q,parsed){
  const same=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
  if(q?.schema!=="pulmo.motion-display/1"||q.ct_sha256!==d.ct_sha256||q.lobes_mask_sha256!==d.lobes_mask_sha256||q.display_sha256!==d.display_surface_sha256||q.display_only!==true||q.review!=="PENDING"||q.clinical_navigation_allowed!==false||!same(q.model_from_ras_mm,d.source_geometry.model_from_ras_mm)||!same(q.ras_from_model,d.source_geometry.ras_from_model)||parsed.layers.length!==5||parsed.triangles!==q.triangles)throw Error("Motion display quality mismatch");
  for(const name of lobes){const l=q.layers?.[name],m=parsed.layers.find(x=>x.name===name);if(!l||!m||l.source_voxels!==d.source_geometry.voxel_counts?.[name]||!Number.isFinite(l.volume_difference_fraction)||Math.abs(l.volume_difference_fraction)>.20||l.closed_edges!==true||l.display_triangles!==m.idx.length/3||l.display_vertices!==m.pos.length/3)throw Error("Motion display layer quality mismatch: "+name);}
  if(q.refinement!==undefined){
   const r=q.refinement,p=r?.partition,nonnegative=x=>Number.isFinite(x)&&x>=0;
   if(r?.profile!=="AR01-03/1"||!finite(r.native_spacing_mm,3)||r.native_spacing_mm.some(x=>x<=0)||!["SHARED_PARTITION","LEGACY_FALLBACK"].includes(p?.state)||!lobes.every(l=>r.source_lobes?.[l]?.source_voxels===q.layers[l].source_voxels))throw Error("Motion refinement provenance mismatch");
   if(p.state==="SHARED_PARTITION"){
    if(!["overlap_samples","unassigned_inside_samples","outside_samples"].every(k=>p[k]===0)||!Array.isArray(p.new_contact_pairs)||p.new_contact_pairs.length)throw Error("Motion shared partition guard mismatch");
    for(const l of lobes){const f=q.layers[l].fairing;if(!f||!nonnegative(f.max_shift_mm)||f.max_shift_mm>.85||!nonnegative(f.free_vertex_laplacian_rms_before_mm)||!nonnegative(f.free_vertex_laplacian_rms_after_mm)||f.free_vertex_laplacian_rms_after_mm>f.free_vertex_laplacian_rms_before_mm+1e-10||f.triangle_orientation_guard_passed!==true)throw Error("Motion exterior fairing guard mismatch: "+l);}
   }
  }
 }
 function validate(d,assets,ct,base,group){
  const match=(name,sha)=>typeof sha==="string"&&assets.some(a=>a.group==="anatomy"&&a.name===name&&a.sha256===sha);
  if(d.schema!=="pulmo.coupled-respiration-experiment/1")throw Error("Coupled surface lineage mismatch");
  if(d.surface_representation==="MASK_DERIVED_DISPLAY"){if(d.parameters?.surface_representation!==d.surface_representation)throw Error("Display representation mismatch");displayArtifacts(d,assets,group);}
  else if(d.parameters?.surface_representation||!match("atlas/surfaces/atlas.glb",d.native_surface_sha256)||!match("atlas/surfaces/quality.json",d.surface_quality_sha256))throw Error("Coupled native surface lineage mismatch");
  base.validate({...d,schema:"pulmo.dynamic-respiration-experiment/1"},assets,ct);
  const g=d.source_geometry,k=g.knots_superior_mm,p=d.parameters?.boundary,m=g.model_from_ras_mm,r=g.ras_from_model;
  const mat=x=>Array.isArray(x)&&x.length===4&&x.every(y=>finite(y,4));
  if(!mat(m)||!mat(r)||!finite(g.transverse_pivot_RA_mm,2)||!finite(g.acquisition_half_extent_RA_mm,2)||g.acquisition_half_extent_RA_mm.some(x=>x<=0)||!p||!Number.isFinite(p.max_radial_wall_displacement_mm)||!Number.isFinite(p.max_diaphragm_displacement_mm)||p.max_radial_wall_displacement_mm<0||p.max_diaphragm_displacement_mm<0)throw Error("Invalid motion frame");
  const linear=[[.001,0,0],[0,0,.001],[0,-.001,0]];
  for(let i=0;i<3;i++)for(let j=0;j<3;j++)if(Math.abs(m[i][j]-linear[i][j])>1e-10)throw Error("Unsupported native model orientation");
  for(let i=0;i<4;i++)for(let j=0;j<4;j++)if(Math.abs(m[i].reduce((s,v,l)=>s+v*r[l][j],0)-(i===j?1:0))>1e-6)throw Error("Inconsistent surface transform");
  for(const f of d.last_cycle.frames){const x=f.deformation,a=x.transverse_R_amplitude,b=x.transverse_A_amplitude;
   if(!Number.isFinite(a)||!Number.isFinite(b)||Math.abs(a)>.350001||Math.abs(b)>.350001||Math.hypot(a*g.acquisition_half_extent_RA_mm[0],b*g.acquisition_half_extent_RA_mm[1])>p.max_radial_wall_displacement_mm+1e-6||Math.max(...x.axial_displacement_mm.map(Math.abs))>p.max_diaphragm_displacement_mm+1e-6||!finite(f.resistance_ratio,5)||f.resistance_ratio.some(v=>v<=0)||!finite(f.effective_resistance_Pa_s_m3,5)||f.effective_resistance_Pa_s_m3.some(v=>v<=0)||!Number.isInteger(f.coupling_iterations)||f.coupling_iterations<0||f.coupling_iterations>32)throw Error("Coupled boundary or resistance violation");
   const lower=Math.min(1,1+a)*Math.min(1,1+b)*(1+Math.min(...x.axial_strain));if(Math.abs(lower-x.jacobian_min)>1e-6)throw Error("Inconsistent Jacobian bound");
  }return true;
 }
 function create(canvas,parsed,data){
  const layers=lobes.map(l=>parsed.layers.find(q=>q.name===l));if(layers.some(q=>!q))throw Error("All five native lobar surfaces required");
  const gl=canvas.getContext("webgl2",{alpha:false,antialias:true});if(!gl)throw Error("WebGL2 required for deforming the native surfaces");
  const check=(v,m)=>{if(!v)throw Error(m);};
  function shader(type,src){const s=gl.createShader(type);gl.shaderSource(s,src);gl.compileShader(s);if(!gl.getShaderParameter(s,gl.COMPILE_STATUS)){const msg=gl.getShaderInfoLog(s);gl.deleteShader(s);throw Error("Coupled motion shader: "+msg);}return s;}
  const vs=shader(gl.VERTEX_SHADER,`#version 300 es
   precision highp float;in vec3 p;in vec3 n;uniform float knots[13];uniform float u[13];uniform float s0;uniform vec2 amp;uniform vec2 pivot;uniform vec3 center;uniform vec3 view;uniform vec2 aspect;out vec3 normal;
   vec3 rot(vec3 a){float c=cos(view.x),s=sin(view.x),t=cos(view.y),w=sin(view.y);vec3 b=vec3(c*a.x+s*a.z,a.y,-s*a.x+c*a.z);return vec3(b.x,t*b.y-w*b.z,w*b.y+t*b.z);}
   void main(){float z=p.y*1000.+s0;int j=0;for(int i=0;i<11;i++){if(z>knots[i+1])j=i+1;}float ds=knots[j+1]-knots[j];float alpha=clamp((z-knots[j])/ds,0.,1.);float dz=mix(u[j],u[j+1],alpha);float span=knots[12]-knots[0],t=clamp((knots[12]-z)/span,0.,1.);vec2 sc=1.+amp*t;bool within=z>=knots[0]&&z<=knots[12];float sy=within?1.+(u[j+1]-u[j])/ds:1.;vec2 shear=within?-(p.xz-pivot)*amp*1000./span:vec2(0.);
   vec3 q=vec3(pivot.x+(p.x-pivot.x)*sc.x,p.y+dz*.001,pivot.y+(p.z-pivot.y)*sc.y);vec3 nn=vec3(n.x/sc.x,(n.y-shear.x*n.x/sc.x-shear.y*n.z/sc.y)/sy,n.z/sc.y);
   normal=rot(nn);q=rot(q-center)*view.z;gl_Position=vec4(q.xy*aspect,q.z*.3,1.);}
  `);
  const fs=shader(gl.FRAGMENT_SHADER,`#version 300 es
   precision highp float;in vec3 normal;uniform vec3 color;out vec4 outColor;
   void main(){vec3 n=normalize(normal);float d=max(0.,dot(n,normalize(vec3(-.4,.7,-1.))));float fill=max(0.,dot(n,normalize(vec3(.8,.2,-.6))));float rim=pow(1.-abs(n.z),2.);float spec=pow(max(0.,dot(n,normalize(vec3(-.2,.35,-1.)))),28.);outColor=vec4(color*(.36+.55*d+.19*fill)+vec3(.045,.055,.065)*rim+vec3(.095,.075,.065)*spec,1.);}
  `);
  const pro=gl.createProgram();gl.attachShader(pro,vs);gl.attachShader(pro,fs);gl.linkProgram(pro);gl.deleteShader(vs);gl.deleteShader(fs);check(gl.getProgramParameter(pro,gl.LINK_STATUS),"Coupled motion shader link failed");
  const loc=Object.fromEntries(["knots[0]","u[0]","s0","amp","pivot","center","view","aspect","color"].map(n=>[n,gl.getUniformLocation(pro,n)])),pLoc=gl.getAttribLocation(pro,"p"),nLoc=gl.getAttribLocation(pro,"n");
  const gpu=layers.map(l=>({l,b:[l.pos,l.nor,l.idx].map((v,i)=>{const b=gl.createBuffer(),target=i===2?gl.ELEMENT_ARRAY_BUFFER:gl.ARRAY_BUFFER;check(b,"GPU buffer allocation error");gl.bindBuffer(target,b);gl.bufferData(target,v,gl.STATIC_DRAW);check(gl.getError()===gl.NO_ERROR,"GPU memory budget");return b;})}));
  const g=data.source_geometry,m=g.model_from_ras_mm,r=g.ras_from_model,pivot=[g.transverse_pivot_RA_mm[0]*.001+m[0][3],-g.transverse_pivot_RA_mm[1]*.001+m[2][3]];
  const extent=Math.max(.001,parsed.extent+2*Math.max(data.parameters.boundary.max_radial_wall_displacement_mm,data.parameters.boundary.max_diaphragm_displacement_mm)*.001);
  let disposed=false;
  function paint(frame,l,yaw,pitch,zoom,baseline=false,material="tissue"){
   if(disposed||gl.isContextLost())return;const w=Math.max(300,Math.min(1440,Math.round(canvas.clientWidth*(globalThis.devicePixelRatio||1)))),h=Math.max(240,Math.min(1440,Math.round(canvas.clientHeight*(globalThis.devicePixelRatio||1))));if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h;}
   gl.viewport(0,0,w,h);gl.clearColor(.055,.085,.12,1);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);gl.enable(gl.DEPTH_TEST);gl.disable(gl.CULL_FACE);gl.useProgram(pro);
   const d=frame.deformation;gl.uniform1fv(loc["knots[0]"],g.knots_superior_mm);gl.uniform1fv(loc["u[0]"],baseline?Array(13).fill(0):d.axial_displacement_mm);gl.uniform1f(loc.s0,r[2][3]);gl.uniform2f(loc.amp,baseline?0:d.transverse_R_amplitude,baseline?0:d.transverse_A_amplitude);gl.uniform2fv(loc.pivot,pivot);gl.uniform3fv(loc.center,parsed.center);gl.uniform3f(loc.view,yaw,pitch,1.6*zoom/extent);gl.uniform2f(loc.aspect,Math.min(1,h/w),Math.min(1,w/h));
   for(const [i,x] of gpu.entries()){if(l>=0&&l!==i)continue;gl.uniform3fv(loc.color,material==="lobes"?palette[i]:tissue[i]);gl.bindBuffer(gl.ARRAY_BUFFER,x.b[0]);gl.enableVertexAttribArray(pLoc);gl.vertexAttribPointer(pLoc,3,gl.FLOAT,false,0,0);gl.bindBuffer(gl.ARRAY_BUFFER,x.b[1]);gl.enableVertexAttribArray(nLoc);gl.vertexAttribPointer(nLoc,3,gl.FLOAT,false,0,0);gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,x.b[2]);gl.drawElements(gl.TRIANGLES,x.l.idx.length,gl.UNSIGNED_INT,0);}
  }
  function clear(){if(disposed)return;disposed=true;for(const x of gpu)for(const b of x.b)gl.deleteBuffer(b);gl.deleteProgram(pro);}
  return {paint,clear};
 }
 return {mapPoint,validate,displayArtifacts,validateDisplayQuality,create};
});

