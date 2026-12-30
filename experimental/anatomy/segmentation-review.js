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
 // A single changed-bit per voxel, allocated lazily; original binary bytes
 // are never modified. No cumulative sparse-map or 10k-voxel ceiling.
 const n=bytes.length,nb=Math.ceil(n/8),MAX=200000;
 let bits=null,added=0,removed=0,version=0,locked=false;
 const writable=()=>assert(!locked,"Label is locked");
 const changed=i=>bits?((bits[i>>3]>>(i&7))&1):0;
 const atIndex=i=>bytes[i]^changed(i);
 function index(p){assert(Array.isArray(p)&&p.length===3&&p.every((x,i)=>Number.isInteger(x)&&x>=0&&x<d[i]),'Voxel out of bounds');return p[0]+d[0]*(p[1]+d[1]*p[2]);}
 function at(p){return atIndex(index(p));}
 function flip(i){if(!bits)bits=new Uint8Array(nb);const was=changed(i);bits[i>>3]^=1<<(i&7);if(bytes[i])removed+=was?-1:1;else added+=was?-1:1;}
 function set(p,value){writable();assert(value===0||value===1,'Invalid binary edit');const i=index(p);if(atIndex(i)!==value){flip(i);version++;}}
 const coord=i=>[i%d[0],Math.floor(i/d[0])%d[1],Math.floor(i/(d[0]*d[1]))];
 function* changes(){if(bits)for(let b=0;b<bits.length;b++){let v=bits[b];while(v){const l=v&-v,i=b*8+31-Math.clz32(l);yield {index:i,value:bytes[i]^1};v^=l;}}}
 function metrics(){const m=b;const det=Math.abs(m[0][0]*(m[1][1]*m[2][2]-m[1][2]*m[2][1])-m[0][1]*(m[1][0]*m[2][2]-m[1][2]*m[2][0])+m[0][2]*(m[1][0]*m[2][1]-m[1][1]*m[2][0]));const revised=count+added-removed;return {original_voxels:count,edited_voxels:revised,added,removed,volume_ml:revised*det/1000,dice_to_original:count+revised?2*(count-removed)/(count+revised):null};}
 const identity={ct_sha256:study.source.sha256,mask_sha256:digest,structure:manifest.structure,review:'PENDING'};
 function encode(a){let s='';for(let i=0;i<a.length;i+=32768)s+=String.fromCharCode(...a.subarray(i,i+32768));return btoa(s);}
 function patch(){return added+removed<=10000?{schema:'pulmosimu.mask-patch/1',...identity,edits:[...changes()]}:{schema:'pulmosimu.mask-patch/2',...identity,voxel_count:n,changed_count:added+removed,encoding:'xor-bitset-lsb0-base64',changed_bits:encode(bits)};}
 function transact(rows,reverse=false){
  writable();assert(Array.isArray(rows)&&rows.length<=MAX,'Proposal exceeds 200,000 voxels; use a smaller ROI');
  const seen=new Set(),indices=[];
  for(const [p,old,v] of rows){const i=index(p),was=reverse?v:old,value=reverse?old:v;
   assert(!seen.has(i)&&(value===0||value===1)&&atIndex(i)===was,'Draft changed. Cancel and retry.');seen.add(i);if(was!==value)indices.push(i);
  }
  for(const i of indices)flip(i);if(indices.length)version++;
 }
 function targetBits(p){
  assert(p?.ct_sha256===identity.ct_sha256&&p.mask_sha256===digest&&p.structure===identity.structure&&p.review==='PENDING','Patch does not match the bound source and mask');
  if(p.schema==='pulmosimu.mask-patch/1'){
   assert(Array.isArray(p.edits)&&p.edits.length<=10000,'Invalid legacy patch edit count');
   const out=new Uint8Array(nb);
   for(const e of p.edits){assert(Number.isSafeInteger(e.index)&&e.index>=0&&e.index<n&&(e.value===0||e.value===1)&&!(out[e.index>>3]&(1<<(e.index&7))),'Invalid or duplicate patch edit');assert(e.value!==bytes[e.index],'Patch contains no-op edit');out[e.index>>3]|=1<<(e.index&7);}return out;
  }
  assert(p.schema==='pulmosimu.mask-patch/2'&&p.voxel_count===n&&p.encoding==='xor-bitset-lsb0-base64'&&typeof p.changed_bits==='string'&&p.changed_bits.length===4*Math.ceil(nb/3),'Invalid packed patch');
  const str=atob(p.changed_bits);assert(str.length===nb,'Invalid packed patch length');const out=Uint8Array.from(str,c=>c.charCodeAt(0));
  assert(n%8===0||out.at(-1)>>(n%8)===0,'Nonzero padding bits');
  let total=0;for(let v of out){while(v){v&=v-1;total++;}}assert(total===p.changed_count,'Packed patch count mismatch');return out;
 }
 function planRestore(p){
  const delta=targetBits(p);let size=0;for(let j=0;j<nb;j++){delta[j]^=bits?.[j]||0;let v=delta[j];while(v){v&=v-1;size++;}}
  return {delta,size,version,get:i=>delta[i>>3]&(1<<(i&7))?[coord(i),atIndex(i),atIndex(i)^1]:undefined};
 }
 function applyDelta(delta,expectedVersion){
  writable();assert(version===expectedVersion&&delta instanceof Uint8Array&&delta.length===nb&&(n%8===0||delta.at(-1)>>(n%8)===0),'Draft changed or invalid packed transaction');
  let touched=false;for(let b=0;b<nb;b++){let v=delta[b];while(v){const l=v&-v;flip(b*8+31-Math.clz32(l));v^=l;touched=true;}}if(touched)version++;
 }
 function planPatch(p){
  const q=planRestore(p);assert(q.size<=MAX,'Use packed restore for large patch');const rows=[];for(let b=0;b<nb;b++){let v=q.delta[b];while(v){const l=v&-v,i=b*8+31-Math.clz32(l);rows.push(q.get(i));v^=l;}}return rows;
 }
 function materialize(){const out=bytes.slice();for(const {index,value} of changes())out[index]=value;return out;}
 function packedMask(){const out=new Uint8Array(nb);for(let i=0;i<n;i++)if(bytes[i])out[i>>3]|=1<<(i&7);if(bits)for(let i=0;i<nb;i++)out[i]^=bits[i];return out;}
 return Object.freeze({at,atIndex,set,metrics,patch,planPatch,planRestore,applyDelta,transact,changes,hasEdits:()=>added+removed>0,version:()=>version,clear:()=>{writable();if(added+removed){bits=null;added=removed=0;version++;}},materialize,packedMask,setLocked:v=>{locked=!!v},isLocked:()=>locked,ctSha:study.source.sha256,dims:Object.freeze(d.slice()),structure:manifest.structure,digest});
}
function connected(volume,seed,{lo,hi,radius,exclude=[],limit=200000}){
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
function polygon(dims,vertices,axes,fixed,limit=200000){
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
// Signed-distance interpolation of two explicitly drawn contours, in the
// physical in-plane metric. All output remains a bounded review proposal.
function interpolate(dims,spacing,axes,A,B,limit=200000){
 const [a,b]=axes,c=3-a-b;
 assert(axes.length===2&&new Set(axes).size===2&&axes.every(x=>[0,1,2].includes(x))&&spacing.length===3&&spacing.every(v=>Number.isFinite(v)&&v>0),'Invalid interpolation geometry');
 if(A.fixed>B.fixed)[A,B]=[B,A];
 assert(B.fixed>A.fixed&&B.fixed-A.fixed<=64,'Choose distinct slices within 64 indices');
 const first=polygon(dims,A.vertices,axes,A.fixed,limit),last=polygon(dims,B.vertices,axes,B.fixed,limit);
 assert(first.length&&last.length,'Empty endpoint contour');
 const av=[...A.vertices,...B.vertices],lo=[Math.min(...av.map(p=>p[0])),Math.min(...av.map(p=>p[1]))],hi=[Math.max(...av.map(p=>p[0])),Math.max(...av.map(p=>p[1]))];
 const area=(hi[0]-lo[0]+1)*(hi[1]-lo[1]+1),n=B.fixed-A.fixed;
 assert(area*(A.vertices.length+B.vertices.length)<=2000000&&area*n<=1000000,'Interpolation exceeds local compute budget');
 function signed(x,y,vertices){
  let inside=false,best=Infinity;
  for(let i=0,j=vertices.length-1;i<vertices.length;j=i++){const [xi,yi]=vertices[i],[xj,yj]=vertices[j],dx=(xj-xi)*spacing[a],dy=(yj-yi)*spacing[b],px=(x-xi)*spacing[a],py=(y-yi)*spacing[b],len=dx*dx+dy*dy,t=len?Math.max(0,Math.min(1,(px*dx+py*dy)/len)):0;
   best=Math.min(best,Math.hypot(px-t*dx,py-t*dy));if((yi>y)!==(yj>y)&&x<(xj-xi)*(y-yi)/(yj-yi)+xi)inside=!inside;
  }return inside?best:-best;
 }
 const out=[...first];assert(out.length+last.length<=limit,'Interpolation exceeds edit limit');
 for(let y=lo[1];y<=hi[1];y++)for(let x=lo[0];x<=hi[0];x++){
  const da=signed(x,y,A.vertices),db=signed(x,y,B.vertices);
  for(let k=1;k<n;k++)if(da+(db-da)*k/n>=-1e-10){assert(out.length+last.length<limit,'Interpolation exceeds edit limit; use a smaller ROI');const p=[0,0,0];p[a]=x;p[b]=y;p[c]=A.fixed+k;out.push(p);}
 }return out.concat(last);
}
function labelBook(){
 const entries=new Map();let source=null;
 return Object.freeze({register(s){
  assert(s?.ctSha&&s.dims&&kinds.includes(s.structure),'Invalid bound label');
  assert(!source||s.ctSha===source,'Labels belong to another CT');
  const old=entries.get(s.structure);
  assert(!old||old.digest===s.digest,'A different base already exists for this label; start a new study to replace it');
  if(old)return old;
  const total=[...entries.values(),s].reduce((n,m)=>n+m.dims.reduce((a,b)=>a*b,1),0);
  assert(total<=250000000,'Label memory budget reached');
  entries.set(s.structure,s);source=s.ctSha;return s;
 },get:k=>entries.get(k),list:()=>[...entries.values()],clear:()=>{entries.clear();source=null}});
}
function niftiMask(seg,affine){
 const d=seg.dims,bytes=seg.materialize();
 assert(d.every(x=>x<=32767)&&affine?.length===4&&affine.every(r=>r.length===4&&r.every(Number.isFinite)),'Invalid NIfTI geometry');
 const header=new Uint8Array(352),v=new DataView(header.buffer),i16=(o,x)=>v.setInt16(o,x,true),f=(o,x)=>v.setFloat32(o,x,true);
 v.setInt32(0,348,true);i16(40,3);d.forEach((n,j)=>i16(42+2*j,n));for(let j=3;j<7;j++)i16(42+j*2,1);
 i16(68,1002);i16(70,2);i16(72,8);f(76,1);for(let j=0;j<3;j++)f(80+4*j,Math.hypot(...affine.slice(0,3).map(r=>r[j])));f(108,352);f(112,1);header[123]=2;i16(254,1);
 for(let i=0;i<3;i++)for(let j=0;j<4;j++)f(280+16*i+4*j,affine[i][j]);header.set(new TextEncoder().encode('PulmoSIMU unreviewed '+seg.structure),148);header.set([110,43,49,0],344);
 return [header,bytes];
}
// Exact boundary of occupied voxel cells; no smoothing or hole filling.
// Output coordinates are native RAS millimetres, not display coordinates.
function voxelSurface(seg,affine,{maxVoxels=16000000,maxFaces=150000}={}){
 const [w,h,d]=seg.dims,n=w*h*d;
 assert(n<=maxVoxels,'Volume exceeds bounded surface preview; export NIfTI for offline reconstruction');
 const m=affine,det=m[0][0]*(m[1][1]*m[2][2]-m[1][2]*m[2][1])-m[0][1]*(m[1][0]*m[2][2]-m[1][2]*m[2][0])+m[0][2]*(m[1][0]*m[2][1]-m[1][1]*m[2][0]);
 assert(Number.isFinite(det)&&Math.abs(det)>1e-12,'Invalid surface affine');
 const bytes=seg.materialize(),vertices=[],faces=[],cache=new Map();
 function vert(p){const key=p.join(',');if(cache.has(key))return cache.get(key);const v=m.slice(0,3).map(r=>r[0]*p[0]+r[1]*p[1]+r[2]*p[2]+r[3]);assert(v.every(Number.isFinite),'Invalid vertex');const i=vertices.length;vertices.push(v);cache.set(key,i);return i;}
 const sides=[[0,-1],[0,1],[1,-1],[1,1],[2,-1],[2,1]];
 for(let i=0;i<n;i++)if(bytes[i]){
  const p=[i%w,Math.floor(i/w)%h,Math.floor(i/(w*h))];
  for(const [a,sign] of sides){const q=p.slice();q[a]+=sign;if(q.every((x,j)=>x>=0&&x<[w,h,d][j])&&bytes[q[0]+w*(q[1]+h*q[2])])continue;
   assert(faces.length<maxFaces,'Surface exceeds face budget; export NIfTI for offline reconstruction');
   const b=(a+1)%3,c=(a+2)%3,ids=[[-.5,-.5],[.5,-.5],[.5,.5],[-.5,.5]].map(([u,v])=>{const r=p.slice();r[a]+=sign*.5;r[b]+=u;r[c]+=v;return vert(r)});
   if(sign*det<0)ids.reverse();faces.push(ids);
  }
 }return {vertices,faces};
}
function surfaceOBJ(seg,affine){
 const mesh=voxelSurface(seg,affine);assert(mesh.faces.length,'Empty mask has no surface');
 return ['# PulmoSIMU draft; native RAS mm; voxel-cell boundary; review pending','# CT '+seg.ctSha+' base '+seg.digest,'o '+seg.structure,...mesh.vertices.map(p=>'v '+p.join(' ')),...mesh.faces.map(f=>'f '+f.map(i=>i+1).join(' '))].join('\n')+'\n';
}
root.PulmoSegmentation=Object.freeze({bind,connected,polygon,interpolate,labelBook,niftiMask,voxelSurface,surfaceOBJ,kinds:Object.freeze(kinds)});
})(typeof window!=='undefined'?window:globalThis);
