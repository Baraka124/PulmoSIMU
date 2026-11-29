/* Local research network: overlap-centroid paths, not a 3D medial-axis skeleton.
 * Orthogonal sections measured on the native candidate mask. No default BCs.
 */
(function(root){
'use strict';
const assert=(v,m)=>{if(!v)throw Error(m)};
const sub=(a,b)=>a.map((x,i)=>x-b[i]),dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0),norm=a=>Math.hypot(...a),unit=a=>a.map(x=>x/norm(a));
const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
function section(volume,mask,center,tangent,radius,step){
 const a=volume.affine,shape=volume.dims,cols=[0,1,2].map(i=>a.slice(0,3).map(r=>r[i])),origin=a.slice(0,3).map(r=>r[3]);
 const n=unit(tangent),axis=[0,1,2].sort((i,j)=>Math.abs(n[i])-Math.abs(n[j]))[0],seed=[0,0,0];seed[axis]=1;
 const u=unit(cross(n,seed)),v=cross(n,u),k=Math.ceil(radius/step),w=2*k+1,hit=new Uint8Array(w*w),valid=new Uint8Array(w*w),disk=new Uint8Array(w*w);
 for(let j=-k;j<=k;j++)for(let i=-k;i<=k;i++){
  if((i*i+j*j)*step*step>radius*radius)continue;
  const p=i+k+w*(j+k);disk[p]=1;
  const ras=center.map((x,h)=>x+step*(i*u[h]+j*v[h])),delta=sub(ras,origin),q=cols.map(c=>Math.round(dot(delta,c)/dot(c,c)));
  if(q.some((x,h)=>x<0||x>=shape[h]))continue;
  valid[p]=1;hit[p]=mask[q[0]+shape[0]*(q[1]+shape[1]*q[2])];
 }
 const base={center_RAS_mm:center,normal_RAS:n,step_mm:step,radius_mm:radius};
 if(!hit[k+w*k])return {...base,status:'CENTER_NOT_FOREGROUND',area_mm2:null};
 const queue=[k+w*k];hit[queue[0]]=2;let perimeter=0,truncated=false;
 for(let head=0;head<queue.length;head++){
  const p=queue[head],x=p%w,y=Math.floor(p/w);
  for(const q of [x? p-1:-1,x<w-1?p+1:-1,y?p-w:-1,y<w-1?p+w:-1]){
   if(q<0||!disk[q]||!valid[q]){truncated=true;continue;}
   if(hit[q]===1){hit[q]=2;queue.push(q);}else if(hit[q]===0)perimeter+=step;
  }
 }
 if(truncated||queue.length<4)return {...base,status:truncated?'TRUNCATED':'UNDERRESOLVED',area_mm2:null};
 const area=queue.length*step*step;
 return {...base,status:'ESTIMATED',area_mm2:area,equivalent_diameter_mm:2*Math.sqrt(area/Math.PI),raster_perimeter_mm:perimeter,hydraulic_diameter_mm:perimeter>0?4*area/perimeter:null};
}
function build(volume,airway){
 const nodes=airway.nodes,edges=airway.edges,mask=airway.mask,report={schema:'pulmo.local-airway-branches/1',status:'UNRESOLVED',nodes:[],branches:[],terminal_ids:[],root_id:null,review:'PENDING',clinical_navigation_allowed:false,
  method:'maximal directed overlap-centroid chains; native-mask centre-connected tangent-plane raster sections',
  limitations:['Centroid paths are not medial axes and may be truncated; no bronchial generations inferred','Orthogonal raster area and grid perimeter are resolution-dependent; no validated anatomy','Junction and terminal extrapolation in resistance model require review']};
 if(nodes.length<3)return report;
 assert(nodes.length<=20024&&edges.length===nodes.length-1,'Expected bounded connected axial overlap tree');
 const children=nodes.map(()=>[]),parent=new Int32Array(nodes.length).fill(-1);
 nodes.forEach((n,i)=>assert(n.id===i&&n.centroid_RAS_mm.length===3&&n.centroid_RAS_mm.every(Number.isFinite),'Invalid airway node'));
 for(const e of edges){assert(Number.isInteger(e.source)&&Number.isInteger(e.target)&&e.source>=0&&e.target<nodes.length&&e.source<e.target&&parent[e.target]===-1,'Invalid overlap edge');children[e.source].push(e.target);parent[e.target]=e.source;}
 assert(parent[0]===-1&&parent.slice(1).every(x=>x>=0),'Disconnected overlap graph');
 const h=[0,1,2].map(i=>Math.hypot(...volume.affine.slice(0,3).map(r=>r[i]))),step=Math.max(.25,Math.min(.75,Math.min(...h)/2));
 const endpoints=nodes.filter((n,i)=>i===0||children[i].length!==1);
 if(endpoints.length>257)return {...report,status:'BUDGET_EXCEEDED'};
 report.nodes=endpoints.map(n=>({id:n.id,ras_mm:n.centroid_RAS_mm}));
 report.root_id=0;report.terminal_ids=endpoints.filter(n=>children[n.id].length===0).map(n=>n.id);
 let samples=0;
 for(const start of endpoints)for(const child of children[start.id]){
  const path=[start.id,child];while(children[path.at(-1)].length===1)path.push(children[path.at(-1)][0]);
  const points=path.map(i=>nodes[i].centroid_RAS_mm),arc=[0];
  for(let i=1;i<points.length;i++)arc.push(arc.at(-1)+norm(sub(points[i],points[i-1])));
  const length=arc.at(-1),chord=norm(sub(points.at(-1),points[0])),sections=[];
  // Interior tracked centres only; exclude end junctions, sample every ~2 mm.
  let previous=-Infinity;
  for(let i=1;i<path.length-1;i++){
   if(arc[i]-previous<2&&i!==path.length-2)continue;
   if(++samples>1024)return {...report,status:'BUDGET_EXCEEDED',branches:[],nodes:[],terminal_ids:[]};
   const t=sub(points[i+1],points[i-1]),radius=Math.min(20,Math.max(4,2.5*Math.sqrt(nodes[path[i]].area_mm2/Math.PI)));
   if(norm(t)<1e-9)continue;
   const s=section(volume,mask,points[i],t,radius,step);sections.push({arc_mm:arc[i],...s});previous=arc[i];
  }
  const valid=sections.filter(s=>s.status==='ESTIMATED'),gap=valid.length?Math.max(...[0,...valid.map(s=>s.arc_mm),length].slice(1).map((v,i)=>v-[0,...valid.map(s=>s.arc_mm)][i])):null;
  report.branches.push({id:report.branches.length,start:start.id,end:path.at(-1),path_node_ids:path,points_RAS_mm:points,length_mm:length,chord_mm:chord,tortuosity:chord?length/chord:null,sections,max_section_gap_mm:gap,eligible:valid.length>=2&&valid.length===sections.length&&gap<=6});
 }
 report.status=report.branches.length?'CANDIDATE':'UNRESOLVED';
 return report;
}
function solve(graph,config){
 assert(graph?.status==='CANDIDATE'&&config?.attested===true,'Explicit reviewed research selection required');
 const {branch_ids,root_id,inlet_Pa,outlet_Pa,viscosity_Pa_s:mu,density_kg_m3:rho}=config;
 assert(Array.isArray(branch_ids)&&branch_ids.length>0&&branch_ids.length<=256&&new Set(branch_ids).size===branch_ids.length,'Explicit unique branch IDs required');
 assert([inlet_Pa,outlet_Pa,mu,rho].every(Number.isFinite)&&Math.abs(inlet_Pa)<=1e5&&Math.abs(outlet_Pa)<=1e5&&mu>=1e-6&&mu<=1&&rho>=.01&&rho<=2000,'Explicit bounded SI parameters required');
 const lookup=new Map(graph.branches.map(b=>[b.id,b])),selected=branch_ids.map(id=>lookup.get(id));
 assert(selected.every(b=>b?.eligible),'Selected branch lacks adequate measured sections');
 const ids=[...new Set(selected.flatMap(b=>[b.start,b.end]))].sort((a,b)=>a-b),ix=new Map(ids.map((x,i)=>[x,i])),adj=ids.map(()=>[]),edges=[];
 for(const b of selected){
  const rows=b.sections,t=[0,...rows.map(s=>s.arc_mm),b.length_mm],r=rows.map(s=>8*Math.PI*mu/(s.area_mm2*1e-6)**2),v=[r[0],...r,r.at(-1)];
  let R=0;for(let i=1;i<t.length;i++)R+=(t[i]-t[i-1])*.001*(v[i]+v[i-1])/2;
  assert(Number.isFinite(R)&&R>=1e-3&&R<=1e20,'Resistance outside model budget');
  const i=ix.get(b.start),j=ix.get(b.end);adj[i].push(j);adj[j].push(i);edges.push({id:b.id,i,j,R,area:Math.min(...rows.map(s=>s.area_mm2))});
 }
 const root=ix.get(root_id);assert(root!==undefined&&adj[root].length===1,'Choose one selected terminal as inlet');
 const seen=new Set([root]),queue=[root];for(let i=0;i<queue.length;i++)for(const j of adj[queue[i]])if(!seen.has(j)){seen.add(j);queue.push(j);}
 assert(seen.size===ids.length,'Selected network must be connected');
 const known=new Map([[root,inlet_Pa]]);adj.forEach((a,i)=>{if(a.length===1&&i!==root)known.set(i,outlet_Pa);});
 const unknown=ids.map((_,i)=>i).filter(i=>!known.has(i)),uix=new Map(unknown.map((v,i)=>[v,i])),n=unknown.length,M=Array.from({length:n},()=>new Float64Array(n+1)),p=new Float64Array(ids.length);
 for(const [i,v] of known)p[i]=v;
 for(const e of edges)for(const [i,j] of [[e.i,e.j],[e.j,e.i]])if(uix.has(i)){
  const row=M[uix.get(i)],g=1/e.R;row[uix.get(i)]+=g;if(uix.has(j))row[uix.get(j)]-=g;else row[n]+=g*p[j];
 }
 for(let k=0;k<n;k++){
  let pivot=k;for(let i=k+1;i<n;i++)if(Math.abs(M[i][k])>Math.abs(M[pivot][k]))pivot=i;
  [M[k],M[pivot]]=[M[pivot],M[k]];assert(Math.abs(M[k][k])>0,'Singular network');
  for(let i=k+1;i<n;i++){const f=M[i][k]/M[k][k];for(let j=k;j<=n;j++)M[i][j]-=f*M[k][j];}
 }
 for(let i=n-1;i>=0;i--){let v=M[i][n];for(let j=i+1;j<n;j++)v-=M[i][j]*p[unknown[j]];p[unknown[i]]=v/M[i][i];}
 const net=new Float64Array(ids.length);let power=0,scale=1e-15;
 const results=edges.map(e=>{const q=(p[e.i]-p[e.j])/e.R,area=e.area*1e-6,Re=rho*Math.abs(q)/area*2*Math.sqrt(area/Math.PI)/mu;net[e.i]+=q;net[e.j]-=q;power+=q*q*e.R;scale=Math.max(scale,Math.abs(q));return {id:e.id,flow_m3_s:q,pressure_drop_Pa:p[e.i]-p[e.j],resistance_Pa_s_m3:e.R,Reynolds_proxy:Re,laminar_review_required:Re>=2000};});
 const residual=Math.max(0,...unknown.map(i=>Math.abs(net[i]))),boundaryPower=p.reduce((s,v,i)=>s+v*net[i],0);
 assert([...p,...net,power,boundaryPower].every(Number.isFinite)&&residual<=1e-8*scale+1e-14&&Math.abs(boundaryPower-power)<=1e-8*Math.max(power,Math.abs(boundaryPower),1e-15)+1e-12,'Network conservation failed');
 return {schema:'pulmo.local-steady-airflow/1',config:{...config},nodes:ids.map((id,i)=>({id,pressure_Pa:p[i],net_injection_m3_s:net[i],boundary:known.has(i)})),branches:results,
  quality:{max_internal_mass_balance_m3_s:residual,viscous_dissipation_W:power,boundary_power_W:boundaryPower,power_residual_W:boundaryPower-power,inlet_flow_m3_s:net[root],net_boundary_injection_m3_s:net.reduce((s,v)=>s+v,0)},
  model:'steady rigid circular-equivalent Poiseuille network; uniform explicitly prescribed outlet pressure',review:'PENDING',clinical_navigation_allowed:false};
}
root.PulmoLocalAirwayPhysiology=Object.freeze({build,solve,section});
})(typeof self!=='undefined'?self:globalThis);
