/* Deterministic candidate refinement, not verified pulmonary anatomy.
 * Native mask remains restricted to selected coarse components.
 * Display surfaces approximate the refined mask via occupancy interpolation.
 */
(function(root){
'use strict';
const TETS=[[0,1,3,7],[0,3,2,7],[0,2,6,7],[0,6,4,7],[0,4,5,7],[0,5,1,7]];
const CORNERS=[[0,0,0],[1,0,0],[0,1,0],[1,1,0],[0,0,1],[1,0,1],[0,1,1],[1,1,1]];
const sub=(a,b)=>a.map((v,i)=>v-b[i]);
const dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0);
const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
function refine(volume,base,progress=()=>{},bilateral=false){
 const d=volume.dims,[nx,ny,nz]=base.coarse.shape,stride=base.coarse.stride;
 const labels=base.coarse.labels,ids=base.coarse.selected,N=labels.length;
 const mask=base.mask;
 let counts=new Uint32Array(ids.length),sums=ids.map(()=>[0,0,0]),huSums=ids.map(()=>0);
 const fractions=new Float32Array(N);let groups=new Uint8Array(N);
 const map=new Map(ids.map((id,i)=>[id,i+1]));
 let removed=0,retained=0;
 progress('Refining airspace against original CT intensities');
 for(let k=0;k<nz;k++)for(let j=0;j<ny;j++)for(let i=0;i<nx;i++){
  const p=i+nx*(j+ny*k),group=map.get(labels[p]);if(!group)continue;
  const lo=[i,j,k].map((v,h)=>v*stride[h]),hi=lo.map((v,h)=>Math.min(d[h],v+stride[h]));
  const size=(hi[0]-lo[0])*(hi[1]-lo[1])*(hi[2]-lo[2]);let local=0;
  for(let z=lo[2];z<hi[2];z++)for(let y=lo[1];y<hi[1];y++)for(let x=lo[0];x<hi[0];x++){
   const hu=volume.voxel(x,y,z);if(!Number.isFinite(hu))throw Error('Nonfinite native CT voxel');
   const idx=x+d[0]*(y+d[1]*z);
   if(hu<=-450){local++;retained++;counts[group-1]++;sums[group-1][0]+=x;sums[group-1][1]+=y;sums[group-1][2]+=z;huSums[group-1]+=hu;}
   else{mask[idx]=0;removed++;}
  }
  fractions[p]=local/size;groups[p]=group;
 }
 if(!retained)throw Error('No native airspace remains inside candidate support');
 let labelMap=null,partitionEvidence=null,groupNames=null;
 if(bilateral){
  progress('Evaluating bilateral anatomy and medial bottleneck');
  const partition=root.PulmoBilateralAirspace.partition(volume,[nx,ny,nz],stride,fractions,groups);
  // Preserve every native-supported cell, even if the laterality proposal is incomplete.
  const proposal=partition.groups;
  if(proposal.length!==groups.length||groups.some((g,i)=>fractions[i]>0&&(!g||proposal[i]<1||proposal[i]>4))){
   groups=Uint8Array.from(groups,(g,i)=>fractions[i]>0?g+2:0);
   groupNames={3:'unresolved_airspace_component_1',4:'unresolved_airspace_component_2'};
   partitionEvidence={status:'UNRESOLVED',reason:'Incomplete laterality proposal; original component support preserved'};
  }else{groups=proposal;groupNames=partition.names;partitionEvidence=partition.evidence;}
  counts=new Uint32Array(4);sums=Array.from({length:4},()=>[0,0,0]);huSums=Array(4).fill(0);
  labelMap=new Uint8Array(mask.length);
  for(let k=0;k<nz;k++)for(let j=0;j<ny;j++)for(let i=0;i<nx;i++){
   const g=groups[i+nx*(j+ny*k)];if(!g)continue;
   const lo=[i,j,k].map((v,h)=>v*stride[h]),hi=lo.map((v,h)=>Math.min(d[h],(v+1)*stride[h]));
   for(let z=lo[2];z<hi[2];z++)for(let y=lo[1];y<hi[1];y++)for(let x=lo[0];x<hi[0];x++){
    const id=x+d[0]*(y+d[1]*z);if(!mask[id])continue;
    labelMap[id]=g;counts[g-1]++;sums[g-1][0]+=x;sums[g-1][1]+=y;sums[g-1][2]+=z;huSums[g-1]+=volume.voxel(x,y,z);
   }
  }
  const assigned=counts.reduce((a,b)=>a+b,0);
  if(assigned!==retained)throw Error('Bilateral partition failed voxel conservation: retained '+retained+', assigned '+assigned);
 }
 const a=volume.affine,voxelVolume=Math.abs(dot(a[0].slice(0,3),cross(a[1].slice(0,3),a[2].slice(0,3))));
 const center=volume.ras(...d.map(v=>(v-1)/2));
 const toModel=q=>{const r=volume.ras(...q);return [(r[0]-center[0])*.001,(r[2]-center[2])*.001,-(r[1]-center[1])*.001];};
 const dims=[nx,ny,nz];
 // Sample at block centres; extend the field with zero-valued ghost samples.
 function coordinate(i,h){
  if(i<0)return -stride[h]/2-.5;
  if(i>=dims[h])return 2*(d[h]-.5)-((dims[h]-1)*stride[h]+d[h]-1)/2;
  return (i*stride[h]+Math.min(d[h],(i+1)*stride[h])-1)/2;
 }
 function value(i,j,k,group){
  if(i<0||j<0||k<0||i>=nx||j>=ny||k>=nz)return 0;
  const p=i+nx*(j+ny*k);return groups[p]===group?fractions[p]:0;
 }
 const parts=[],metrics=[];let triangles=0;
 progress('Extracting interpolated component surfaces');
 for(let g=1;g<=counts.length;g++){
  if(!counts[g-1])continue;
  const vertices=[],indices=[];
  const add=(a,b,c,out)=>{
   const n=cross(sub(b,a),sub(c,a));if(dot(n,n)<1e-25)return;
   if(++triangles>1000000)throw Error('Interpolated surface exceeds triangle budget');
   const id=vertices.length/3;vertices.push(...a,...b,...c);
   if(dot(n,out)<0)indices.push(id,id+2,id+1);else indices.push(id,id+1,id+2);
  };
  for(let k=-1;k<nz;k++)for(let j=-1;j<ny;j++)for(let i=-1;i<nx;i++){
   const values=CORNERS.map(c=>value(i+c[0],j+c[1],k+c[2],g));
   if(values.every(v=>v<.5)||values.every(v=>v>=.5))continue;
   const points=CORNERS.map(c=>toModel([coordinate(i+c[0],0),coordinate(j+c[1],1),coordinate(k+c[2],2)]));
   const edge=(x,y)=>{const t=(.5-values[x])/(values[y]-values[x]);return points[x].map((v,h)=>v+t*(points[y][h]-v));};
   for(const tet of TETS){
    const ins=tet.filter(i=>values[i]>=.5),outs=tet.filter(i=>values[i]<.5);
    if(!ins.length||!outs.length)continue;
    const outward=sub(points[outs[0]],points[ins[0]]);
    if(ins.length===1){const [a,b,c]=outs.map(o=>edge(ins[0],o));add(a,b,c,outward);}
    else if(outs.length===1){const [a,b,c]=ins.map(i=>edge(i,outs[0]));add(a,b,c,outward);}
    else{
     const a=edge(ins[0],outs[0]),b=edge(ins[0],outs[1]),c=edge(ins[1],outs[0]),d=edge(ins[1],outs[1]);
     add(a,b,c,outward);add(b,d,c,outward);
    }
   }
  }
  const centroid=volume.ras(...sums[g-1].map(v=>v/counts[g-1]));
  const name=groupNames?.[g]||'airspace_component_'+g;
  metrics.push({name,label:g,source_voxels:counts[g-1],volume_ml:counts[g-1]*voxelVolume/1000,
    centroid_RAS_mm:centroid,mean_HU:huSums[g-1]/counts[g-1],triangles:indices.length/3});
  if(indices.length)parts.push({name,pos:new Float32Array(vertices),indices:new Uint32Array(indices)});
 }
 if(!parts.length)throw Error('No occupancy surface at 0.5 isovalue');
 return {mask,parts,labelMap,transform:base.transform,quality:{...base.quality,
   method:'coarse connected support; native HU <= -450 refinement; occupancy isosurface via marching tetrahedra',
   source_voxels:retained,candidate_volume_ml:retained*voxelVolume/1000,triangles,
   removed_coarse_voxels:removed,coarse_source_voxels:base.quality.source_voxels,
   native_refinement:true,component_metrics:metrics,surface_isovalue:.5,
   bilateral_partition:partitionEvidence,label_names:groupNames,
   limitations:['Native threshold refinement restricted to coarse support; no recovery outside selected blocks',
    'Interpolated display surfaces on analysis grid, not exact native mask boundary; small regions may be absent',
    'Laterality candidates use a tissue-envelope proxy and block assignment, not verified lung boundaries; unresolved regions are preserved','No topology or manifold certification; boundary contact flag inherited conservatively from coarse support'] }};
}
function glb(parts){
 const doc={asset:{version:'2.0',generator:'PulmoSIMU refined airspace'},scene:0,scenes:[{nodes:[]}],nodes:[],meshes:[],materials:[],buffers:[{byteLength:0}],bufferViews:[],accessors:[]};
 const chunks=[];let offset=0;
 for(const p of parts){
  const min=[Infinity,Infinity,Infinity],max=[-Infinity,-Infinity,-Infinity];
  for(let i=0;i<p.pos.length;i++){const j=i%3;min[j]=Math.min(min[j],p.pos[i]);max[j]=Math.max(max[j],p.pos[i]);}
  const n=doc.nodes.length,v=doc.bufferViews.length,b=doc.accessors.length;
  doc.scenes[0].nodes.push(n);doc.nodes.push({name:p.name,mesh:n});doc.meshes.push({name:p.name,primitives:[{attributes:{POSITION:b},indices:b+1,material:n}]});
  doc.materials.push({doubleSided:true,pbrMetallicRoughness:{baseColorFactor:p.name.endsWith('_vascular_candidate')?[.64,.39,.67,1]:p.name==='proximal_airway_candidate'?[.82,.73,.49,1]:p.name.startsWith('left_')?[.40,.51,.67,1]:p.name.startsWith('right_')?[.65,.43,.42,1]:p.name.startsWith('unresolved_')?[.66,.55,.38,1]:n?[.55,.46,.45,1]:[.53,.58,.64,1],roughnessFactor:.85,metallicFactor:0}});
  doc.bufferViews.push({buffer:0,byteOffset:offset,byteLength:p.pos.byteLength,target:34962});offset+=p.pos.byteLength;
  doc.bufferViews.push({buffer:0,byteOffset:offset,byteLength:p.indices.byteLength,target:34963});offset+=p.indices.byteLength;
  doc.accessors.push({bufferView:v,componentType:5126,count:p.pos.length/3,type:'VEC3',min,max},{bufferView:v+1,componentType:5125,count:p.indices.length,type:'SCALAR'});
  chunks.push(new Uint8Array(p.pos.buffer),new Uint8Array(p.indices.buffer));
 }
 doc.buffers[0].byteLength=offset;
 const j=new TextEncoder().encode(JSON.stringify(doc)),len=(j.length+3)&~3,out=new ArrayBuffer(28+len+offset),dv=new DataView(out),u=new Uint8Array(out);
 dv.setUint32(0,0x46546c67,true);dv.setUint32(4,2,true);dv.setUint32(8,out.byteLength,true);dv.setUint32(12,len,true);dv.setUint32(16,0x4e4f534a,true);
 u.fill(32,20,20+len);u.set(j,20);dv.setUint32(20+len,offset,true);dv.setUint32(24+len,0x004e4942,true);
 let cursor=28+len;for(const c of chunks){u.set(c,cursor);cursor+=c.byteLength;}return out;
}
root.PulmoRefinedAirspace=Object.freeze({refine,glb});
})(typeof self!=='undefined'?self:globalThis);
