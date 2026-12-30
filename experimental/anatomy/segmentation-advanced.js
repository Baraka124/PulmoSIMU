/* SEG.04-B / SEG.05. Local, deterministic and bounded research candidates.
   All coordinates are native voxel indices; no source or label is mutated. */
(function(root){
'use strict';
const need=(v,m)=>{if(!v)throw Error(m)},MAX=200000;
const product=d=>d.reduce((a,b)=>a*b,1),idx=(p,d)=>p[0]+d[0]*(p[1]+d[1]*p[2]),inside=(p,d)=>p.every((v,i)=>v>=0&&v<d[i]),bit=(a,i)=>(a[i>>3]>>(i&7))&1;
function geom(d){need(d?.length===3&&d.every(x=>Number.isSafeInteger(x)&&x>=2)&&product(d)<=250000000,'Invalid native dimensions');return d;}
function checkPacked(a,d){need(a instanceof Uint8Array&&a.length===Math.ceil(product(d)/8),'Invalid packed mask');}
function roi(d,sp,c,half){
 geom(d);need(sp?.length===3&&sp.every(v=>Number.isFinite(v)&&v>0)&&c?.length===3&&c.every(Number.isInteger)&&inside(c,d)&&Number.isFinite(half)&&half>=1&&half<=50,'Invalid ROI geometry');
 const lo=c.map((v,i)=>Math.max(0,v-Math.floor(half/sp[i]))),hi=c.map((v,i)=>Math.min(d[i]-1,v+Math.floor(half/sp[i]))),shape=hi.map((v,i)=>v-lo[i]+1);
 need(product(shape)<=1000000,'ROI exceeds one million voxels; reduce its half-width');return {lo,hi,shape};
}
function orthogonal(a){const col=i=>a.slice(0,3).map(r=>r[i]);for(let i=0;i<3;i++)for(let j=i+1;j<3;j++){const v=col(i),w=col(j),dot=v.reduce((s,x,k)=>s+x*w[k],0);need(Math.abs(dot)<=1e-4*Math.hypot(...v)*Math.hypot(...w),'Sheared affine: physical morphology requires an orthogonal grid');}}
const offsets=(sp,r)=>{need(Number.isFinite(r)&&r>=.25&&r<=10,'Morphology radius must be 0.25–10 mm');const n=sp.map(v=>Math.floor(r/v)),o=[];need(product(n.map(x=>2*x+1))<=200000,'Structuring element too large');for(let z=-n[2];z<=n[2];z++)for(let y=-n[1];y<=n[1];y++)for(let x=-n[0];x<=n[0];x++)if(Math.hypot(x*sp[0],y*sp[1],z*sp[2])<=r+1e-9)o.push([x,y,z]);return o;};
function otsu(hu){
 // Integer-HU bins on the explicit ROI, clamped to a stated research range.
 const bins=new Uint32Array(5101);let n=0,s=0,min=Infinity,max=-Infinity;
 for(const v of hu)if(Number.isFinite(v)){const k=Math.max(0,Math.min(5100,Math.round(v)+1100));bins[k]++;n++;s+=k;min=Math.min(min,k);max=Math.max(max,k);}
 need(n>1&&min<max,'ROI has no separable HU classes');
 let w=0,t=0,best=-1,threshold=min;for(let i=min;i<max;i++){w+=bins[i];t+=i*bins[i];if(!w||w===n)continue;const q=w*(n-w)*(t/w-(s-t)/(n-w))**2;if(q>best){best=q;threshold=i;}}
 return threshold-1100;
}
function operate({dims:d,spacing:sp,affine,center,half,radius,mask,operation,hu,min,max,cavityLimit}){
 geom(d);checkPacked(mask,d);const r=roi(d,sp,center,half),{lo,hi,shape}=r,n=product(shape),base=p=>inside(p,d)?bit(mask,idx(p,d)):0;
 const native=i=>[lo[0]+i%shape[0],lo[1]+Math.floor(i/shape[0])%shape[1],lo[2]+Math.floor(i/(shape[0]*shape[1]))];
 let calculate,detail='';
 if(['dilate','erode','open','close'].includes(operation)){
  orthogonal(affine);const of=offsets(sp,radius),two=operation==='open'||operation==='close',pad=sp.map(v=>Math.floor(radius/v));
  const expanded=product(shape.map((v,i)=>v+2*pad[i]));
  need((two?expanded+n:n)*of.length<=40000000,'Morphology work exceeds budget; reduce ROI or radius');
  const op=(p,source,dilate)=>{if(!inside(p,d))return 0;for(const o of of){const v=source([p[0]+o[0],p[1]+o[1],p[2]+o[2]]);if(v===Number(dilate))return v;}return Number(!dilate);};
  if(two){const cache=new Map(),first=p=>{if(!inside(p,d))return 0;const k=idx(p,d);if(!cache.has(k))cache.set(k,op(p,base,operation==='close'));return cache.get(k);};calculate=p=>op(p,first,operation==='open');}
  else calculate=p=>op(p,base,operation==='dilate');
  detail='Physical spherical '+operation+'; outside ROI unchanged';
 }else if(operation==='keep-component'){
  need(base(center),'Crosshair must be inside the active mask');
  const seen=new Uint8Array(n),q=new Int32Array(n),local=p=>idx(p.map((v,i)=>v-lo[i]),shape);let tail=1;q[0]=local(center);seen[q[0]]=1;
  for(let head=0;head<tail;head++){const p=native(q[head]);for(let a=0;a<3;a++)for(const step of [-1,1]){const v=p.slice();v[a]+=step;if(v[a]<lo[a]||v[a]>hi[a]||!base(v))continue;const k=local(v);if(!seen[k]){seen[k]=1;q[tail++]=k;}}}
  calculate=(_,i)=>seen[i];detail='Keep crosshair-connected component (6-neighbour) inside ROI; outside unchanged · '+tail+' occupied voxels retained';
 }else if(operation==='fill-cavities'){
  // Only fully enclosed six-neighbour background components in this ROI.
  // Never fill a component that reaches its ROI boundary, regardless of size.
  const a=affine,det=Math.abs(a[0][0]*(a[1][1]*a[2][2]-a[1][2]*a[2][1])-a[0][1]*(a[1][0]*a[2][2]-a[1][2]*a[2][0])+a[0][2]*(a[1][0]*a[2][1]-a[1][1]*a[2][0]));
  need(Number.isFinite(det)&&det>0&&Number.isFinite(cavityLimit)&&cavityLimit>=1&&cavityLimit<=5000,'Cavity limit must be 1–5000 mm³');
  const seen=new Uint8Array(n),fill=new Uint8Array(n),q=new Int32Array(n),local=p=>idx(p.map((v,i)=>v-lo[i]),shape);let filled=0,large=0,total=0;
  for(let i=0;i<n;i++){if(seen[i])continue;seen[i]=1;const first=native(i);if(base(first))continue;
   let tail=1,touches=false;q[0]=i;
   for(let head=0;head<tail;head++){const p=native(q[head]);if(p.some((v,j)=>v===lo[j]||v===hi[j]))touches=true;
    for(let a=0;a<3;a++)for(const step of [-1,1]){const v=p.slice();v[a]+=step;if(v[a]<lo[a]||v[a]>hi[a])continue;const k=local(v);if(seen[k])continue;seen[k]=1;if(!base(v))q[tail++]=k;}
   }
   if(touches)continue;if(tail*det>cavityLimit+1e-9){large++;continue;}total+=tail;need(total<=MAX,'Cavity proposal exceeds 200,000 voxels; reduce ROI or limit');filled++;for(let j=0;j<tail;j++)fill[q[j]]=1;
  }
  calculate=(p,i)=>Number(base(p)||fill[i]);detail='Enclosed background (6-neighbour): '+filled+' cavities proposed, '+large+' above '+cavityLimit+' mm³ retained; ROI-boundary-connected background never filled. Explicit review required.';
 }else if(['threshold-add','threshold-replace','otsu-low','otsu-high'].includes(operation)){
  need(hu instanceof Float32Array&&hu.length===n,'HU ROI missing');
  let low=min,high=max;
  if(operation.startsWith('otsu-')){const t=otsu(hu);low=operation==='otsu-low'?-Infinity:t+.5;high=operation==='otsu-low'?t+.499999:Infinity;detail='ROI Otsu split at rounded HU '+t+'; histogram clamped −1100…4000 HU. Adds selected class only.';}
  else{need(Number.isFinite(low)&&Number.isFinite(high)&&low<=high,'Invalid HU interval');detail='Fixed HU '+low+'…'+high+(operation==='threshold-replace'?' · replaces active mask within ROI':' · additive only');}
  calculate=(p,i)=>Number((Number.isFinite(hu[i])&&hu[i]>=low&&hu[i]<=high)||(operation!=='threshold-replace'&&base(p)));
 }else throw Error('Unsupported ROI operation');
 const indices=[],values=[];for(let i=0;i<n;i++){const p=native(i),v=calculate(p,i);if(v!==base(p)){need(indices.length<MAX,'Proposal exceeds 200,000 voxels; reduce ROI');indices.push(idx(p,d));values.push(v);}}
 return {indices:Uint32Array.from(indices),values:Uint8Array.from(values),detail,roi:r};
}
const lobes=new Set(['LUL','LLL','RUL','RML','RLL']);
function audit({dims:d,labels}){
 geom(d);need(Array.isArray(labels)&&labels.length<=9&&new Set(labels.map(x=>x.structure)).size===labels.length,'Invalid label set');for(const l of labels)checkPacked(l.mask,d);
 const tab=new Uint8Array(256);for(let i=1;i<256;i++)tab[i]=tab[i>>1]+(i&1);
 const results=[];for(let i=0;i<labels.length;i++)for(let j=i+1;j<labels.length;j++){
  const a=labels[i],b=labels[j],exclusive=(lobes.has(a.structure)&&lobes.has(b.structure))||[a.structure,b.structure].sort().join(',')==='pulmonary_artery,pulmonary_vein',contained=(lobes.has(a.structure)&&b.structure==='lung')||(lobes.has(b.structure)&&a.structure==='lung');
  if(!exclusive&&!contained)continue;
  const [child,parent]=contained&&a.structure==='lung'?[b,a]:[a,b];let count=0;
  for(let k=0;k<a.mask.length;k++)count+=tab[exclusive?(a.mask[k]&b.mask[k]):(child.mask[k]&~parent.mask[k])&255];
  results.push({rule:exclusive?'exclusive overlap':'lobe outside lung',a:child.structure,b:parent.structure,voxels:count});
 }
 return {results,compared:results.length,conflicts:results.filter(x=>x.voxels>0).length};
}
function surface({dims:d,mask,affine,stride}){
 geom(d);checkPacked(mask,d);need([1,2,4,8].includes(stride),'Invalid preview stride');
 const gd=d.map(v=>Math.ceil(v/stride)),gn=product(gd);need(gn<=16000000,'Preview lattice exceeds budget; choose coarser stride');
 const coarse=new Uint8Array(gn),nativeCount=product(d);let occupied=0;
 for(let b=0;b<mask.length;b++){let v=mask[b];while(v){const l=v&-v,i=b*8+31-Math.clz32(l);if(i<nativeCount){const p=[i%d[0],Math.floor(i/d[0])%d[1],Math.floor(i/(d[0]*d[1]))];coarse[idx(p.map(x=>Math.floor(x/stride)),gd)]=1;occupied++;}v^=l;}}
 need(occupied,'Empty label has no surface');
 const identity=[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]],mesh=root.PulmoSegmentation.voxelSurface({dims:gd,materialize:()=>coarse},identity,{maxVoxels:16000000,maxFaces:150000});
 const m=affine,det=m[0][0]*(m[1][1]*m[2][2]-m[1][2]*m[2][1])-m[0][1]*(m[1][0]*m[2][2]-m[1][2]*m[2][0])+m[0][2]*(m[1][0]*m[2][1]-m[1][1]*m[2][0]);need(Number.isFinite(det)&&Math.abs(det)>1e-12,'Invalid surface affine');
 const vertices=new Float32Array(mesh.vertices.length*3);mesh.vertices.forEach((v,i)=>{const p=v.map((x,a)=>Math.min(d[a]-.5,(x+.5)*stride-.5));for(let a=0;a<3;a++)vertices[i*3+a]=m[a][0]*p[0]+m[a][1]*p[1]+m[a][2]*p[2]+m[a][3];});
 const triangles=new Uint32Array(mesh.faces.length*6);mesh.faces.forEach((f,i)=>{if(det<0)f=f.slice().reverse();triangles.set([f[0],f[1],f[2],f[0],f[2],f[3]],6*i);});
 return {vertices,triangles,occupied,stride,quads:mesh.faces.length};
}
root.PulmoSegAdvanced=Object.freeze({roi,operate,audit,surface,otsu});
})(typeof window!=='undefined'?window:globalThis);
