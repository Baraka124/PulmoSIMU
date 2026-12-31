/* SEG.05-B: deterministic local mask surface candidates in native RAS mm.
   Marching tetrahedra (not marching cubes), closed exterior padding, explicit
   topology/geometry gates; no repair by invented anatomy or clinical promotion. */
(function(root){
'use strict';
const need=(v,m)=>{if(!v)throw Error(m)},prod=d=>d.reduce((a,b)=>a*b,1),idx=(p,d)=>p[0]+d[0]*(p[1]+d[1]*p[2]);
const sub=(a,b)=>a.map((x,i)=>x-b[i]),dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0),cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]],norm=a=>Math.hypot(...a),get=(v,i)=>[v[3*i],v[3*i+1],v[3*i+2]];
const determinant=m=>dot(m[0].slice(0,3),cross(m[1].slice(0,3),m[2].slice(0,3)));
const ras=(p,m)=>m.slice(0,3).map(r=>dot(p,r.slice(0,3))+r[3]);
function maskLattice(d,mask,stride){
 need(d?.length===3&&d.every(x=>Number.isSafeInteger(x)&&x>=2)&&prod(d)<=250000000,'Invalid native dimensions');
 need(mask instanceof Uint8Array&&mask.length===Math.ceil(prod(d)/8),'Invalid packed mask');need([1,2,4,8].includes(stride),'Invalid stride');
 const gd=d.map(x=>Math.ceil(x/stride)),lo=gd.slice(),hi=[-1,-1,-1],n=prod(d),w=d[0],h=d[1],plane=w*h;let occupied=0;
 need(n%8===0||!(mask.at(-1)>>(n%8)),'Nonzero packed padding');
 function forOccupied(fn){for(let b=0;b<mask.length;b++){let v=mask[b];while(v){const l=v&-v,i=b*8+31-Math.clz32(l),x=Math.floor((i%w)/stride),y=Math.floor((Math.floor(i/w)%h)/stride),z=Math.floor(Math.floor(i/plane)/stride);fn(x,y,z);v^=l;}}}
 forOccupied((x,y,z)=>{occupied++;if(x<lo[0])lo[0]=x;if(y<lo[1])lo[1]=y;if(z<lo[2])lo[2]=z;if(x>hi[0])hi[0]=x;if(y>hi[1])hi[1]=y;if(z>hi[2])hi[2]=z;});
 need(occupied,'Empty label has no surface');const crop=hi.map((x,i)=>x-lo[i]+1),gn=prod(crop);need(gn<=16000000,'Occupied lattice exceeds 16M cells; choose explicit coarser review');
 need(prod(crop.map(x=>x+1))<=8000000,'Mixed-cube scan exceeds 8M cubes; choose explicit coarser review');
 const grid=new Uint8Array(gn);forOccupied((x,y,z)=>{grid[x-lo[0]+crop[0]*(y-lo[1]+crop[1]*(z-lo[2]))]=1;});
 return {grid,gd,lo,hi,crop,occupied};
}
const corners=[[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,1],[1,0,1],[1,1,1],[0,1,1]],tets=[[0,1,2,6],[0,2,3,6],[0,3,7,6],[0,7,4,6],[0,4,5,6],[0,5,1,6]];
function interpolate(d,mask,m,stride){
 const {grid,gd,lo,hi,crop,occupied}=maskLattice(d,mask,stride),pad=gd.map(x=>x+2);
 const inside=p=>p.every((x,j)=>x>=lo[j]&&x<=hi[j])&&grid[(p[0]-lo[0])+crop[0]*(p[1]-lo[1]+crop[1]*(p[2]-lo[2]))];
 function center(k,a){const s=d[a],last=gd[a]-1,c=j=>(j*stride+Math.min(s,(j+1)*stride)-1)/2;return k<0?-1-c(0):k>last?2*s-1-c(last):c(k);}
 const vertices=[],triangles=[],edgeCache=new Map();
 function vert(p,q){const a=idx(p.map(x=>x+1),pad),b=idx(q.map(x=>x+1),pad),key=Math.min(a,b)+':'+Math.max(a,b);if(edgeCache.has(key))return edgeCache.get(key);
  const x=ras(p.map((v,k)=>(center(v,k)+center(q[k],k))/2),m),j=vertices.length/3;need(x.every(Number.isFinite),'Nonfinite RAS vertex');vertices.push(...x);edgeCache.set(key,j);return j;}
 function tri(a,b,c,dir){need(triangles.length<300000*3,'Surface exceeds 300,000 triangles; choose coarser sampling');if(dot(cross(sub(get(vertices,b),get(vertices,a)),sub(get(vertices,c),get(vertices,a))),dir)<0)[b,c]=[c,b];triangles.push(a,b,c);}
 for(let z=lo[2]-1;z<=hi[2];z++)for(let y=lo[1]-1;y<=hi[1];y++)for(let x=lo[0]-1;x<=hi[0];x++){
  const p=corners.map(v=>[x+v[0],y+v[1],z+v[2]]),v=p.map(inside);if(v.every(Boolean)||v.every(a=>!a))continue;
  for(const t of tets){const pos=t.filter(i=>v[i]),neg=t.filter(i=>!v[i]);if(!pos.length||!neg.length)continue;
   const centroid=ids=>[0,1,2].map(a=>ids.reduce((sum,k)=>sum+center(p[k][a],a),0)/ids.length),dir= sub(ras(centroid(neg),m),ras(centroid(pos),m));
   if(pos.length===1){const a=neg.map(j=>vert(p[pos[0]],p[j]));tri(...a,dir);}
   else if(neg.length===1){const a=pos.map(j=>vert(p[j],p[neg[0]]));tri(...a,dir);}
   else{const [a,b,c,e]=pos.flatMap(i=>neg.map(j=>vert(p[i],p[j])));tri(a,b,e,dir);tri(a,e,c,dir);}
  }
 }
 return {vertices:Float64Array.from(vertices),triangles:Uint32Array.from(triangles),occupied,lattice:{source_grid_cells:prod(gd),allocated_cells:prod(crop),scan_cubes:prod(crop.map(x=>x+1)),occupied_block_bounds:[lo,hi],allocation:'occupied-bounding-box'}};
}
function analyze(vertices,triangles,internal=false){
 const n=vertices.length/3,F=triangles.length/3;need(n>0&&F>0&&Number.isInteger(n)&&Number.isInteger(F)&&n<=600000&&F<=300000,'Invalid or oversized mesh');
 need(vertices.every(Number.isFinite),'Nonfinite mesh coordinate');
 const adj=Array.from({length:n},()=>new Set()),incident=Array.from({length:n},()=>[]),edges=new Map(),seen=new Set();let degenerate=0,duplicate=0;
 for(let f=0;f<F;f++){
  const a=triangles[3*f],b=triangles[3*f+1],c=triangles[3*f+2];need([a,b,c].every(i=>Number.isInteger(i)&&i>=0&&i<n),'Index out of bounds');
  if(a===b||b===c||c===a||norm(cross(sub(get(vertices,b),get(vertices,a)),sub(get(vertices,c),get(vertices,a))))<1e-10)degenerate++;
  const key=[a,b,c].sort((a,b)=>a-b).join(',');if(seen.has(key))duplicate++;seen.add(key);
  for(const i of [a,b,c])incident[i].push(f);
  for(const [u,v] of [[a,b],[b,c],[c,a]]){adj[u].add(v);adj[v].add(u);const l=Math.min(u,v),h=Math.max(u,v),id=l*n+h;let e=edges.get(id);if(!e){e={a:l,b:h,count:0,sign:0};edges.set(id,e);}e.count++;e.sign+=u<v?1:-1;}
 }
 const component=new Int32Array(n).fill(-1),groups=[],boundaryAdj=new Map();
 for(let i=0;i<n;i++)if(component[i]<0){const id=groups.length,q=[i];component[i]=id;for(let p=0;p<q.length;p++)for(const j of adj[q[p]])if(component[j]<0){component[j]=id;q.push(j);}groups.push({members:q,vertices:q.length,edges:0,faces:0,area_mm2:0,signed_volume_mm3:0,boundary_edges:0});}
 let boundary=0,nonmanifold=0,orientation=0,nonmanifoldVertices=0,isolated=0;
 for(const e of edges.values()){const g=groups[component[e.a]];g.edges++;if(e.count===1){boundary++;g.boundary_edges++;for(const [a,b] of [[e.a,e.b],[e.b,e.a]]){if(!boundaryAdj.has(a))boundaryAdj.set(a,[]);boundaryAdj.get(a).push(b);}}if(e.count>2)nonmanifold++;if(e.count===2&&e.sign!==0)orientation++;}
 for(let i=0;i<n;i++){
  if(!incident[i].length){isolated++;continue;}
  const link=new Map();for(const f of incident[i]){const other=[triangles[3*f],triangles[3*f+1],triangles[3*f+2]].filter(j=>j!==i);if(other.length!==2)continue;for(const [a,b] of [other,other.slice().reverse()]){if(!link.has(a))link.set(a,[]);link.get(a).push(b);}}
  const first=link.keys().next().value,q=first===undefined?[]:[first],vis=new Set(q);for(let j=0;j<q.length;j++)for(const k of link.get(q[j]))if(!vis.has(k)){vis.add(k);q.push(k);}
  const degrees=[...link.values()].map(x=>x.length),ends=degrees.filter(x=>x===1).length;
  if(vis.size!==link.size||!degrees.length||degrees.some(x=>x!==1&&x!==2)||(ends!==0&&ends!==2))nonmanifoldVertices++;
 }
 let loops=0,irregular=0;const visited=new Set();for(const i of boundaryAdj.keys())if(!visited.has(i)){const q=[i];visited.add(i);let regular=true;for(let k=0;k<q.length;k++){const a=boundaryAdj.get(q[k]);if(a.length!==2)regular=false;for(const j of a)if(!visited.has(j)){visited.add(j);q.push(j);}}if(regular)loops++;else irregular++;}
 for(let f=0;f<F;f++){
  const ids=triangles.subarray?triangles.subarray(3*f,3*f+3):triangles.slice(3*f,3*f+3),g=groups[component[ids[0]]],o=get(vertices,g.members[0]),a=sub(get(vertices,ids[0]),o),b=sub(get(vertices,ids[1]),o),c=sub(get(vertices,ids[2]),o);
  g.faces++;g.area_mm2+=norm(cross(sub(b,a),sub(c,a)))/2;g.signed_volume_mm3+=dot(a,cross(b,c))/6;
 }
 const components=groups.map(({members,...g})=>({...g,euler:g.vertices-g.edges+g.faces})).sort((a,b)=>b.signed_volume_mm3-a.signed_volume_mm3);
 const valid=!boundary&&!nonmanifold&&!orientation&&!nonmanifoldVertices&&!degenerate&&!duplicate&&!isolated&&components.every(x=>Number.isFinite(x.signed_volume_mm3)&&x.signed_volume_mm3>1e-9);
 const qa={vertices:n,triangles:F,edges:edges.size,connected_components:groups.length,euler:n-edges.size+F,boundary_edges:boundary,boundary_loops:loops,irregular_boundary_components:irregular,nonmanifold_edges:nonmanifold,nonmanifold_vertices:nonmanifoldVertices,orientation_conflicts:orientation,degenerate_triangles:degenerate,duplicate_triangles:duplicate,isolated_vertices:isolated,area_mm2:components.reduce((s,x)=>s+x.area_mm2,0),signed_volume_mm3:components.reduce((s,x)=>s+x.signed_volume_mm3,0),closed_oriented_local_manifold:valid,components};
 return internal?{qa,adj,incident,edges,groups}:qa;
}
const sameTopology=(a,b)=>a.closed_oriented_local_manifold&&b.closed_oriented_local_manifold&&a.connected_components===b.connected_components&&a.euler===b.euler&&a.components.map(x=>x.euler).sort((a,b)=>a-b).join(',')===b.components.map(x=>x.euler).sort((a,b)=>a-b).join(',');
const volumeOK=(a,b,tol=.01)=>sameTopology(a,b)&&a.components.every((g,i)=>Math.abs(b.components[i].signed_volume_mm3/g.signed_volume_mm3-1)<=tol);
function normalsOK(a,b,t){for(let i=0;i<t.length;i+=3){const [x,y,z]=t.subarray(i,i+3),n=cross(sub(get(a,y),get(a,x)),sub(get(a,z),get(a,x))),m=cross(sub(get(b,y),get(b,x)),sub(get(b,z),get(b,x)));if(dot(n,m)<=.2*norm(n)*norm(m)||norm(m)<1e-10)return false;}return true;}
function smooth(raw,t,iterations,bound,baseline){
 let v=raw.slice(),steps=0;const r=new Float64Array(v.length/3);if(!iterations)return {vertices:v,steps,radii:r,reason:'Not requested'};const g=analyze(v,t,true);
 if(!baseline.closed_oriented_local_manifold)return {vertices:v,steps,radii:r,reason:'Non-manifold/open input; refinement withheld'};
 for(let k=0;k<iterations;k++){
  let next=v.slice();for(let i=0;i<r.length;i++){const a=g.adj[i],p=get(v,i);if(!a.size)continue;for(let j=0;j<3;j++){let s=0;for(const l of a)s+=v[3*l+j];next[3*i+j]=p[j]+.30*(s/a.size-p[j]);}}
  // Component-wise rescaling to reference signed volume. No modification of
  // segment mask. Geometry can be rejected if local triangle normals flip.
  const metrics=analyze(next,t,true);if(!metrics.qa.closed_oriented_local_manifold)break;
  // Component enumeration is stable because connectivity has not changed.
  for(let j=0;j<g.groups.length;j++){const a=g.groups[j],b=metrics.groups[j],scale=Math.cbrt(a.signed_volume_mm3/b.signed_volume_mm3),center=[0,1,2].map(k=>a.members.reduce((s,i)=>s+next[3*i+k],0)/a.members.length);for(const i of a.members)for(let k=0;k<3;k++)next[3*i+k]=center[k]+(next[3*i+k]-center[k])*scale;}
  let max=0;for(let i=0;i<r.length;i++)max=Math.max(max,norm(sub(get(next,i),get(raw,i))));
  if(max>bound+1e-10||!normalsOK(v,next,t)||!volumeOK(baseline,analyze(next,t),.005))break;
  v=next;steps++;
 }
 for(let i=0;i<r.length;i++)r[i]=norm(sub(get(v,i),get(raw,i)));
 return {vertices:v,steps,radii:r,reason:steps===iterations?'Completed':('Accepted '+steps+' / '+iterations+' iterations; displacement, orientation or volume gate stopped refinement')};
}
function decimate(v,t,r,target,bound,baseline){
 let accepted=0,passes=0,reason=target?'No eligible collapse':'Not requested',initial=t.length/3,goal=Math.ceil(initial*(1-target/100));
 if(!baseline.closed_oriented_local_manifold)return {vertices:v,triangles:t,radii:r,passes,accepted,reason:'Non-manifold/open input; decimation withheld'};
 for(let pass=0;pass<6&&t.length/3>goal;pass++){
  const g=analyze(v,t,true),n=v.length/3,blocked=new Uint8Array(n),remap=Int32Array.from({length:n},(_,i)=>i),nv=v.slice(),nr=r.slice();
  const candidates=[...g.edges.values()].filter(e=>e.count===2).map(e=>({...e,length:norm(sub(get(v,e.a),get(v,e.b)))})).sort((a,b)=>a.length-b.length||a.a-b.a||a.b-b.b);
  let count=0;for(const {a,b,length} of candidates){
   if(blocked[a]||blocked[b]||t.length/3-2*count<=goal||Math.max(r[a],r[b])+length/2>bound+1e-10)continue;
   const common=[...g.adj[a]].filter(i=>g.adj[b].has(i));if(common.length!==2)continue; // closed-manifold link condition
   const middle=get(v,a).map((x,i)=>(x+v[3*b+i])/2),affected=new Set([...g.incident[a],...g.incident[b]]);let good=true;
   for(const f of affected){const ids=Array.from(t.subarray(3*f,3*f+3));if(ids.includes(a)&&ids.includes(b))continue;
    const p=ids.map(i=>get(v,i)),q=ids.map(i=>i===a||i===b?middle:get(v,i)),n=cross(sub(p[1],p[0]),sub(p[2],p[0])),m=cross(sub(q[1],q[0]),sub(q[2],q[0]));
    if(norm(m)<1e-10||dot(n,m)<=.2*norm(n)*norm(m)){good=false;break;}}
   if(!good)continue;remap[b]=a;nv.set(middle,3*a);nr[a]=Math.max(r[a],r[b])+length/2;count++;for(const i of [a,b,...g.adj[a],...g.adj[b]])blocked[i]=1;
  }
  if(!count)break;
  const nt=[];for(let i=0;i<t.length;i+=3){const ids=[remap[t[i]],remap[t[i+1]],remap[t[i+2]]];if(new Set(ids).size===3)nt.push(...ids);}
  const map=new Map(),vv=[],rr=[],tt=Uint32Array.from(nt,i=>{if(!map.has(i)){map.set(i,map.size);vv.push(...get(nv,i));rr.push(nr[i]);}return map.get(i);});
  const candidate=Float64Array.from(vv),qa=analyze(candidate,tt);
  if(!volumeOK(baseline,qa,.01)){reason='Batch rejected by topology or per-component volume gate';break;}
  v=candidate;t=tt;r=Float64Array.from(rr);accepted+=count;passes++;reason=t.length/3<=goal?'Target reached':'Constrained by link, displacement, volume and batch limits';
 }
 return {vertices:v,triangles:t,radii:r,passes,accepted,reason};
}
function build({dims,mask,affine,stride=1,algorithm='tetra',smoothIterations=0,reduction=0,maxDisplacement=.75}){
 need(affine?.length===4&&affine.every(r=>r.length===4&&r.every(Number.isFinite))&&Math.abs(determinant(affine))>1e-12,'Invalid affine');
 need(['tetra','voxel'].includes(algorithm)&&[0,2,4,8].includes(smoothIterations)&&[0,25,50].includes(reduction)&&[.5,.75,1,2].includes(maxDisplacement),'Invalid reconstruction settings');
 let raw=algorithm==='tetra'?interpolate(dims,mask,affine,stride):root.PulmoSegAdvanced.surface({dims,mask,affine,stride});raw.vertices=Float64Array.from(raw.vertices);
 const initial=analyze(raw.vertices,raw.triangles);
 // Refinement is deliberately constrained to smaller meshes for browser RAM.
 need((!smoothIterations&&!reduction)||initial.triangles<=100000,'Refinement limited to 100,000 input triangles; use coarser sampling or no refinement');
 const sm=smooth(raw.vertices,raw.triangles,smoothIterations,maxDisplacement,initial);
 const dec=decimate(sm.vertices,raw.triangles,sm.radii,reduction,maxDisplacement,initial);
 let vertices=Float32Array.from(dec.vertices),triangles=dec.triangles,final=analyze(vertices,triangles);const maskVolume=raw.occupied*Math.abs(determinant(affine));let displacement=0;for(const x of dec.radii)displacement=Math.max(displacement,x);
 let reverted=false;
 if((sm.steps||dec.accepted)&&(!volumeOK(initial,final,.01)||displacement>maxDisplacement+1e-6)){vertices=Float32Array.from(raw.vertices);triangles=raw.triangles;final=analyze(vertices,triangles);displacement=0;reverted=true;}
 const m=affine,rr=m.slice(0,3).map(r=>r.slice(0,3)),det=determinant(m),inv=[cross(rr[1],rr[2]),cross(rr[2],rr[0]),cross(rr[0],rr[1])].map(r=>r.map(x=>x/det)),lo=[Infinity,Infinity,Infinity],hi=[-Infinity,-Infinity,-Infinity],vlo=lo.slice(),vhi=hi.slice();let roundtrip=0;
 for(let i=0;i<vertices.length;i+=3){const p=get(vertices,i/3),b=p.map((x,j)=>x-m[j][3]),q=[0,1,2].map(j=>b.reduce((sum,x,k)=>sum+x*inv[k][j],0));roundtrip=Math.max(roundtrip,norm(sub(ras(q,m),p)));for(let j=0;j<3;j++){lo[j]=Math.min(lo[j],p[j]);hi[j]=Math.max(hi[j],p[j]);vlo[j]=Math.min(vlo[j],q[j]);vhi[j]=Math.max(vhi[j],q[j]);}}
 const voxelSlack=[0,1,2].map(j=>norm(inv.map(r=>r[j]))*displacement+1e-4);
 const nativeBoundsOK=vlo.every((x,j)=>x>=-.5-voxelSlack[j]&&vhi[j]<=dims[j]-.5+voxelSlack[j]);
 const report={schema:'pulmosimu.draft-mesh-qa/1',algorithm:algorithm==='tetra'?'marching-tetrahedra-binary-0.5':'voxel-cell-boundary',stride,lattice:raw.lattice??null,occupied_voxels:raw.occupied,mask_volume_mm3:maskVolume,raw:initial,final,raw_vs_mask_volume_pct:100*(initial.signed_volume_mm3/maskVolume-1),final_vs_mask_volume_pct:100*(final.signed_volume_mm3/maskVolume-1),refinement_volume_change_pct:Math.abs(initial.signed_volume_mm3)>1e-12?100*(final.signed_volume_mm3/initial.signed_volume_mm3-1):null,displacement_bound_mm:maxDisplacement,conservative_vertex_displacement_mm:displacement,smoothing_requested:smoothIterations,smoothing_accepted:reverted?0:sm.steps,smoothing_status:reverted?'Final precision gate reverted refinement':sm.reason,reduction_requested_pct:reduction,reduction_achieved_pct:100*(1-final.triangles/initial.triangles),collapse_count:reverted?0:dec.accepted,decimation_status:reverted?'Final precision gate reverted refinement':dec.reason,topology_preserved:sameTopology(initial,final),refinement_gate_pass:volumeOK(initial,final,.01)&&displacement<=maxDisplacement+1e-6&&nativeBoundsOK&&roundtrip<1e-5,ras_bounds_mm:[lo,hi],native_voxel_bounds:[vlo,vhi],native_bounds_within_displacement:nativeBoundsOK,affine_roundtrip_max_mm:roundtrip,self_intersection_tested:false,clinical_validated:false,limitations:['Topology checks are local incidence/orientation, not global self-intersection detection.','Volume and vertex-displacement checks are not spatial Dice or surface Hausdorff validation.','Coarse occupancy blocks are approximate. Binary interpolation may change volume relative to voxel count.','Masks and source geometry remain unchanged; no simulation admission.']};
 return {vertices,triangles,occupied:raw.occupied,stride,report,...((sm.steps||dec.accepted)&&!reverted?{originalVertices:Float32Array.from(raw.vertices),originalTriangles:raw.triangles.slice()}: {})};
}
root.PulmoSegMesh=Object.freeze({build,analyze,interpolate});
})(typeof window!=='undefined'?window:globalThis);
