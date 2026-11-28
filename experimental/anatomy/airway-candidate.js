/* Deterministic proximal airway candidate. Axial overlap graph, not a
 * skeleton or confirmed bronchial tree. Stops at ambiguous/leaky sections. */
(function(root){
'use strict';
function run(volume,progress=()=>{}){
 const d=volume.dims,[nx,ny,nz]=d,plane=nx*ny,N=plane*nz,a=volume.affine;
 const h=[0,1,2].map(i=>Math.hypot(...a.slice(0,3).map(r=>r[i]))),pixel=h[0]*h[1];
 const mask=new Uint8Array(N),nodes=[],edges=[];
 const quality={schema:'pulmo.airway-candidate/1',threshold_HU:-700,spacing_mm:h,
  method:'superior compact enclosed airspace seed; persistent axial overlap; bounded component tracking',
  review:'PENDING',clinical_navigation_allowed:false,
  limitations:['Only superior-to-inferior axial overlap tracking; oblique or discontinuous branches may be missed',
  'Dark compact esophageal or other airspace may mimic airway; no validated anatomical identification',
  'Slice component centroids and overlap edges are not a medial-axis or bronchial-generation graph',
  'Leakage gates may truncate true branches; no missing anatomy is invented']};
 const result=(status,reason,part=null)=>({mask,nodes,edges,part,quality:{...quality,status,reason,
   slice_components:nodes.length,overlap_edges:edges.length,retained_voxels:nodes.reduce((s,n)=>s+n.voxels,0),
   candidate_volume_ml:nodes.reduce((s,n)=>s+n.voxels,0)*pixel*h[2]/1000}});
 const aligned=[0,1,2].every(i=>Math.abs(a[i][i])/h[i]>.98)&&[0,1,2].every(i=>[0,1,2].every(j=>i===j||Math.abs(a.slice(0,3).reduce((s,r)=>s+r[i]*r[j],0)/(h[i]*h[j]))<1e-4));
 if(!aligned||N>100000000||h[0]>2||h[1]>2||h[2]>3||nz<4)return result('NOT_ASSESSED','Near-axial orthogonal CT with bounded spacing required');
 const direction=a[2][2]>0?-1:1,top=direction<0?nz-1:0,validK=k=>k>=0&&k<nz;
 const q=new Int32Array(plane),seen=new Uint8Array(plane),dark=new Uint8Array(plane);
 function slice(k){
  seen.fill(0);let minX=nx,maxX=-1,minY=ny,maxY=-1;
  for(let j=0;j<ny;j++)for(let i=0;i<nx;i++){
   const hu=volume.voxel(i,j,k),p=i+nx*j;
   if(!Number.isFinite(hu))throw Error('Nonfinite airway source voxel');
   dark[p]=hu<=-700?1:0;
   if(hu>=-300&&hu<=2000){minX=Math.min(i,minX);maxX=Math.max(i,maxX);minY=Math.min(j,minY);maxY=Math.max(j,maxY);}
  }
  return {minX,maxX,minY,maxY};
 }
 function component(start){
  if(seen[start]||!dark[start])return null;
  let head=0,tail=0,sx=0,sy=0,x0=nx,x1=-1,y0=ny,y1=-1,perimeter=0,border=false;
  q[tail++]=start;seen[start]=1;
  while(head<tail){const p=q[head++],x=p%nx,y=Math.floor(p/nx);sx+=x;sy+=y;x0=Math.min(x,x0);x1=Math.max(x,x1);y0=Math.min(y,y0);y1=Math.max(y,y1);
   if(x===0||x===nx-1||y===0||y===ny-1)border=true;
   const visit=(ok,v,edge)=>{if(!ok||!dark[v]){perimeter+=edge;return;}if(!seen[v]){seen[v]=1;q[tail++]=v;}};
   visit(x>0,p-1,h[1]);visit(x<nx-1,p+1,h[1]);visit(y>0,p-nx,h[0]);visit(y<ny-1,p+nx,h[0]);
  }
  const area=tail*pixel,cx=sx/tail,cy=sy/tail,w=(x1-x0+1)*h[0],ht=(y1-y0+1)*h[1];
  // Never allocate the large exterior or parenchymal components.
  return {pixels:!border&&area<=600?q.slice(0,tail):null,area,cx,cy,w,ht,border,compactness:4*Math.PI*area/(perimeter*perimeter)};
 }
 function seedCandidates(k){
  const b=slice(k),w=(b.maxX-b.minX)*h[0],depth=(b.maxY-b.minY)*h[1];
  if(w<45||depth<30)return [];
  const mx=(b.minX+b.maxX)/2,half=Math.min(22,w*.14)/h[0],c=[];
  for(let y=Math.max(0,Math.ceil(b.minY+.15*(b.maxY-b.minY)));y<=Math.min(ny-1,Math.floor(b.maxY-.15*(b.maxY-b.minY)));y++)
   for(let x=Math.max(0,Math.ceil(mx-half));x<=Math.min(nx-1,Math.floor(mx+half));x++){
    const v=component(x+nx*y);if(!v?.pixels||v.area<30||v.area>500||v.compactness<.48||Math.max(v.w/v.ht,v.ht/v.w)>2||Math.abs(v.cx-mx)*h[0]>Math.min(18,w*.12)||Math.min(v.cy-b.minY,b.maxY-v.cy)*h[1]<depth*.15)continue;
    c.push(v);
   }
  return c;
 }
 progress('Finding persistent superior airway seed');
 // Require exactly one compatible seed across three consecutive slices.
 // No largest-component fallback in ambiguous anatomy.
 let seed=null,seedK=null,previous=[],older=[];
 for(let k=top;validK(k)&&Math.abs(k-top)*h[2]<=35;k+=direction){
  const list=seedCandidates(k);
  const compatible=(v,w)=>Math.hypot((v.cx-w.cx)*h[0],(v.cy-w.cy)*h[1])<=3&&v.area/w.area>=.65&&v.area/w.area<=1.55;
  const stable=list.filter(v=>previous.some(w=>compatible(v,w)&&older.some(t=>compatible(w,t))));
  if(stable.length===1&&list.length===1){seed=stable[0];seedK=k;break;}
  older=previous;previous=list;
 }
 if(!seed)return result('UNRESOLVED','No unique persistent compact superior airspace seed');
 const prevIds=new Int32Array(plane);let active=[];
 function accept(c,k,parents){
  const id=nodes.length,ras=volume.ras(c.cx,c.cy,k);
  const node={id,slice_index:k,centroid_RAS_mm:ras,area_mm2:c.area,equivalent_diameter_mm:2*Math.sqrt(c.area/Math.PI),voxels:c.pixels.length,parent_ids:parents};
  nodes.push(node);for(const parent of parents)edges.push({source:parent,target:id});
  for(const p of c.pixels)mask[p+plane*k]=1;
  return {id,pixels:c.pixels,area:c.area,cx:c.cx,cy:c.cy};
 }
 active=[accept(seed,seedK,[])];let rejected=0,stop='Inferior scan limit reached',lastK=seedK;
 progress('Tracking connected airway lumen candidates');
 // Recover the two confirmed superior seed slices without extrapolation.
 // Seed at third slice is the tracked root; earlier slices remain unassessed.
 for(let k=seedK+direction;validK(k);k+=direction){
  slice(k);prevIds.fill(-1);for(const p of active)for(const i of p.pixels)prevIds[i]=p.id;
  const proposals=[];
  for(const p of active)for(const i of p.pixels){
   const c=component(i);if(!c)continue;
   if(!c.pixels||c.area<1.5||Math.max(c.w,c.ht)>35||c.compactness<.16){rejected++;continue;}
   const overlaps=new Map();for(const u of c.pixels){const parent=prevIds[u];if(parent>=0)overlaps.set(parent,(overlaps.get(parent)||0)+1);}
   const parents=active.filter(p=>overlaps.has(p.id));
   if(parents.length!==1){rejected++;continue;} // no ambiguous merges
   const p0=parents[0],overlap=overlaps.get(p0.id)*pixel;
   if(overlap/Math.min(c.area,p0.area)<.18||c.area>p0.area*1.8+3||Math.hypot((c.cx-p0.cx)*h[0],(c.cy-p0.cy)*h[1])>Math.max(4,Math.sqrt(p0.area/Math.PI))){rejected++;continue;}
   proposals.push({c,parent:p0.id});
  }
  const next=[];
  for(const p of active){
   const children=proposals.filter(x=>x.parent===p.id);
   if(children.length>3||children.reduce((s,x)=>s+x.c.area,0)>p.area*1.8+3){rejected+=children.length;continue;}
   for(const {c,parent} of children)next.push(accept(c,k,[parent]));
  }
  if(!next.length){stop='No admissible overlapping lumen; tracking stopped';break;}
  if(next.length>24||nodes.length>20000){stop='Component budget reached';break;}
  active=next;lastK=k;
 }
 quality.seed_slice=seedK;quality.seed_centroid_RAS_mm=nodes[0].centroid_RAS_mm;quality.last_tracked_slice=lastK;quality.rejected_components=rejected;
 quality.branching_events=nodes.filter(n=>edges.filter(e=>e.source===n.id).length>1).length;
 if(nodes.length<3){mask.fill(0);nodes.length=0;edges.length=0;return result('UNRESOLVED','Seed did not extend through three tracked sections');}
 progress('Building source-coordinate airway candidate surface');
 const center=volume.ras(...d.map(v=>(v-1)/2)),verts=[],indices=[];
 const map=q=>{const r=volume.ras(...q);return [(r[0]-center[0])*.001,(r[2]-center[2])*.001,-(r[1]-center[1])*.001];};
 const detSign=Math.sign(a[0][0]*a[1][1]*a[2][2]);let faces=0;
 const occupied=(x,y,z)=>x>=0&&x<nx&&y>=0&&y<ny&&z>=0&&z<nz&&mask[x+nx*(y+ny*z)];
 for(let p=0;p<N;p++)if(mask[p]){
  const c=[p%nx,Math.floor(p/nx)%ny,Math.floor(p/plane)];
  for(let axis=0;axis<3;axis++)for(const sign of [-1,1]){
   const n=c.slice();n[axis]+=sign;if(occupied(...n))continue;
   if(++faces>150000)return result('MASK_ONLY','Surface budget exceeded; candidate mask retained');
   const b=(axis+1)%3,e=(axis+2)%3,base=verts.length/3;
   for(const [u,v] of [[-1,-1],[1,-1],[1,1],[-1,1]]){const q=c.slice();q[axis]+=sign*.5;q[b]+=u*.5;q[e]+=v*.5;verts.push(...map(q));}
   indices.push(...(sign*detSign>0?[base,base+1,base+2,base,base+2,base+3]:[base,base+2,base+1,base,base+3,base+2]));
  }
 }
 quality.surface_triangles=indices.length/3;
 return result('CANDIDATE',stop,{name:'proximal_airway_candidate',pos:new Float32Array(verts),indices:new Uint32Array(indices)});
}
root.PulmoAirwayCandidate=Object.freeze({run});
})(typeof self!=='undefined'?self:globalThis);
