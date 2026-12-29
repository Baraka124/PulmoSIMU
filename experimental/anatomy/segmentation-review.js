(function segmentation(root){
'use strict';
const assert=(x,m)=>{if(!x)throw Error(m)};
const hash=x=>typeof x==='string'&&/^[a-f0-9]{64}$/.test(x);
const kinds=['airway_lumen','RUL','RML','RLL','LUL','LLL','pulmonary_artery','pulmonary_vein','lung'];
function bind(study,manifest,bytes,digest){
 assert(study?.schema==='pulmosimu.study/1'&&hash(study.source?.sha256),'Valid H study required');
 assert(manifest?.schema==='pulmosimu.mask/1'&&manifest.ct_sha256===study.source.sha256,'Mask belongs to another CT');
 assert(hash(digest)&&manifest.mask_sha256===digest,'Mask SHA-256 mismatch');
 assert(kinds.includes(manifest.structure),'Unsupported structure');
 const d=study.source.dimensions;
 assert(Array.isArray(d)&&d.length===3&&d.every(n=>Number.isSafeInteger(n)&&n>=2),'Invalid dimensions');
 assert(Array.isArray(manifest.dimensions)&&manifest.dimensions.length===3&&d.every((n,i)=>n===manifest.dimensions[i]),'Mask dimensions differ');
 const a=manifest.voxel_to_ras_mm,b=study.spatial.voxel_to_ras_mm;
 assert(Array.isArray(a)&&a.length===4&&a.every((r,i)=>Array.isArray(r)&&r.length===4&&r.every((x,j)=>Number.isFinite(x)&&Math.abs(x-b[i][j])<=.001)),'Mask affine differs');
 assert(manifest.encoding==='uint8-x-fast-binary'&&bytes instanceof Uint8Array&&bytes.length===d[0]*d[1]*d[2],'Invalid raw mask length or encoding');
 let count=0;for(const v of bytes){assert(v===0||v===1,'Mask is not binary');count+=v;}
 const edits=new Map();
 function index(p){assert(Array.isArray(p)&&p.length===3&&p.every((x,i)=>Number.isInteger(x)&&x>=0&&x<d[i]),'Voxel out of bounds');return p[0]+d[0]*(p[1]+d[1]*p[2]);}
 function at(p){const i=index(p);return edits.get(i)??bytes[i];}
 function set(p,value){assert(value===0||value===1,'Invalid binary edit');const i=index(p);assert(edits.has(i)||value===bytes[i]||edits.size<10000,'Edit limit reached');if(value===bytes[i])edits.delete(i);else edits.set(i,value);}
 function metrics(){let added=0,removed=0;for(const [i,v] of edits){if(v===1)added++;else removed++;}const m=b;const det=Math.abs(m[0][0]*(m[1][1]*m[2][2]-m[1][2]*m[2][1])-m[0][1]*(m[1][0]*m[2][2]-m[1][2]*m[2][0])+m[0][2]*(m[1][0]*m[2][1]-m[1][1]*m[2][0]));const revised=count+added-removed;return {original_voxels:count,edited_voxels:revised,added,removed,volume_ml:revised*det/1000,dice_to_original:count+revised?2*(count-removed)/(count+revised):null};}
 function patch(){return {schema:'pulmosimu.mask-patch/1',ct_sha256:study.source.sha256,mask_sha256:digest,structure:manifest.structure,edits:[...edits].sort((a,b)=>a[0]-b[0]).map(([index,value])=>({index,value})),review:'PENDING'};}
 function transact(rows,reverse=false){
  const next=new Map(edits),seen=new Set();
  for(const [p,old,v] of rows){const i=index(p),was=reverse?v:old,value=reverse?old:v;
   assert(!seen.has(i)&&(value===0||value===1)&&at(p)===was,'Draft changed. Cancel and retry.');seen.add(i);
   if(value===bytes[i])next.delete(i);else next.set(i,value);
  }
  assert(next.size<=10000,'Edit limit reached');
  edits.clear();for(const [i,v] of next)edits.set(i,v);
 }
 function planPatch(p){
  assert(p?.schema==='pulmosimu.mask-patch/1'&&p.ct_sha256===study.source.sha256&&p.mask_sha256===digest&&p.structure===manifest.structure&&p.review==='PENDING','Patch does not match the bound source and mask');
  assert(Array.isArray(p.edits)&&p.edits.length<=10000,'Invalid patch edit count');
  const next=new Map();
  for(const e of p.edits){assert(Number.isSafeInteger(e.index)&&e.index>=0&&e.index<bytes.length&&(e.value===0||e.value===1)&&!next.has(e.index),'Invalid or duplicate patch edit');assert(e.value!==bytes[e.index],'Patch contains no-op edit');next.set(e.index,e.value);}
  const union=new Set([...edits.keys(),...next.keys()]);
  const rows=[];for(const i of union){const old=edits.get(i)??bytes[i],v=next.get(i)??bytes[i];if(old!==v)rows.push([[i%d[0],Math.floor(i/d[0])%d[1],Math.floor(i/(d[0]*d[1]))],old,v]);}
  return rows.sort((a,b)=>Number(a[2]!==bytes[index(a[0])])-Number(b[2]!==bytes[index(b[0])]));
 }
 return Object.freeze({at,set,metrics,patch,planPatch,transact,clear:()=>edits.clear(),structure:manifest.structure,digest});
}
function connected(volume,seed,{lo,hi,radius,exclude=[],limit=10000}){
 const {dims:d,spacing:sp}=volume;
 assert(d?.length===3&&sp?.length===3&&d.every(x=>Number.isSafeInteger(x)&&x>0)&&sp.every(x=>Number.isFinite(x)&&x>0),'Invalid volume geometry');
 assert(Number.isFinite(lo)&&Number.isFinite(hi)&&lo<=hi&&Number.isFinite(radius)&&radius>=.25&&radius<=25,'Invalid grow bounds');
 const inside=p=>p.every((v,i)=>Number.isInteger(v)&&v>=0&&v<d[i]);
 const distance=(a,b)=>Math.hypot(...a.map((v,i)=>(v-b[i])*sp[i]));
 assert(inside(seed)&&exclude.length<=32&&exclude.every(e=>inside(e.p)&&Number.isFinite(e.radius)&&e.radius>0&&e.radius<=25),'Invalid seed');
 const index=p=>p[0]+d[0]*(p[1]+d[1]*p[2]),seen=new Set(),q=[];
 const add=p=>{if(!inside(p)||distance(p,seed)>radius)return;const i=index(p);if(seen.has(i))return;seen.add(i);if(exclude.some(e=>distance(p,e.p)<=e.radius))return;
  const hu=volume.voxel(...p);if(!Number.isFinite(hu)||hu<lo||hu>hi)return;
  assert(q.length<limit,'Region exceeds edit limit; reduce radius or tighten HU bounds');q.push(p);};
 add(seed);assert(q.length,'Seed excluded or outside HU range');
 for(let i=0;i<q.length;i++)for(let axis=0;axis<3;axis++)for(const sign of [-1,1]){const p=q[i].slice();p[axis]+=sign;add(p);}
 return q;
}
function polygon(dims,vertices,axes,fixed,limit=10000){
 assert(vertices.length>=3&&vertices.length<=256&&axes.length===2&&new Set(axes).size===2&&axes.every(x=>[0,1,2].includes(x)),'Invalid polygon');
 const [a,b]=axes,c=3-a-b;
 assert(Number.isInteger(fixed)&&fixed>=0&&fixed<dims[c]&&vertices.every(p=>p.length===2&&p.every((v,i)=>Number.isInteger(v)&&v>=0&&v<dims[axes[i]])),'Polygon outside image');
 const min=axes.map((_,i)=>Math.min(...vertices.map(p=>p[i]))),max=axes.map((_,i)=>Math.max(...vertices.map(p=>p[i])));
 assert((max[0]-min[0]+1)*(max[1]-min[1]+1)<=1000000,'Polygon bounding area too large');
 const q=[];
 for(let y=min[1];y<=max[1];y++)for(let x=min[0];x<=max[0];x++){
  let hit=false,boundary=false;
  for(let i=0,j=vertices.length-1;i<vertices.length;j=i++){const [xi,yi]=vertices[i],[xj,yj]=vertices[j];if((x-xi)*(yj-yi)===(y-yi)*(xj-xi)&&x>=Math.min(xi,xj)&&x<=Math.max(xi,xj)&&y>=Math.min(yi,yj)&&y<=Math.max(yi,yj)){boundary=true;break;}if((yi>y)!==(yj>y)&&x<(xj-xi)*(y-yi)/(yj-yi)+xi)hit=!hit;}
  if(hit||boundary){assert(q.length<limit,'Polygon exceeds edit limit');const p=[0,0,0];p[a]=x;p[b]=y;p[c]=fixed;q.push(p);}
 }
 return q;
}
root.PulmoSegmentation=Object.freeze({bind,connected,polygon,kinds:Object.freeze(kinds)});
})(typeof window!=='undefined'?window:globalThis);
