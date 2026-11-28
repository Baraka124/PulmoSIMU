/* Initial local CT case engine. Coarse airspace candidate, not anatomical labels.
 * Source data stay in the browser. Explicitly bounded, no AI, no network.
 */
(function(root){
'use strict';
const assert=(v,m)=>{if(!v)throw Error(m)};
const determinant=a=>a[0][0]*(a[1][1]*a[2][2]-a[1][2]*a[2][1])-a[0][1]*(a[1][0]*a[2][2]-a[1][2]*a[2][0])+a[0][2]*(a[1][0]*a[2][1]-a[1][1]*a[2][0]);
function candidate(volume,progress=()=>{}){
 const d=volume.dims,affine=volume.affine,n=d.reduce((a,b)=>a*b,1);
 const spacing=[0,1,2].map(j=>Math.hypot(...affine.slice(0,3).map(r=>r[j])));
 const det=determinant(affine);
 assert(volume.spatialUnit===2&&Number.isFinite(det)&&Math.abs(det)>1e-6&&spacing.every(s=>s>=.1&&s<=10),'Valid millimetre CT frame required');
 assert(n<=100000000,'Local processing limit is 100 million source voxels');
 const stride=spacing.map(s=>Math.max(1,Math.ceil(2/s)));
 let shape=d.map((v,i)=>Math.ceil(v/stride[i]));
 while(shape.reduce((a,b)=>a*b,1)>3000000){const i=spacing.map((s,j)=>s*stride[j]).indexOf(Math.min(...spacing.map((s,j)=>s*stride[j])));stride[i]++;shape=d.map((v,i)=>Math.ceil(v/stride[i]));}
 const [nx,ny,nz]=shape,plane=nx*ny,N=plane*nz;
 assert(shape.every(s=>s>=3),'CT extent too small for candidate processing');
 const grid=new Uint8Array(N),queue=new Int32Array(N);
 let min=Infinity,max=-Infinity;
 // Block-centre sampling, not native-resolution segmentation.
 for(let k=0;k<nz;k++)for(let j=0;j<ny;j++)for(let i=0;i<nx;i++){
  const q=[i,j,k].map((v,h)=>(v*stride[h]+Math.min(d[h],(v+1)*stride[h])-1)/2);
  const hu=volume.voxel(...q);assert(Number.isFinite(hu),'Nonfinite CT sample');min=Math.min(min,hu);max=Math.max(max,hu);
  grid[i+nx*j+plane*k]=hu<=-450?1:0;
 }
 assert(min<=-700&&max>=0&&min>=-10000&&max<=100000,'Sampled range is not compatible with expected chest CT HU');
 progress('Removing exterior air');
 // Per axial-grid slice remove thresholded air connected to its perimeter.
 // This intentionally does not invent pleural closure at truncated boundaries.
 for(let k=0;k<nz;k++){
  const base=k*plane;let head=0,tail=0;
  const push=p=>{if(grid[p]===1){grid[p]=0;queue[tail++]=p;}};
  for(let i=0;i<nx;i++){push(base+i);push(base+(ny-1)*nx+i);}
  for(let j=0;j<ny;j++){push(base+j*nx);push(base+j*nx+nx-1);}
  while(head<tail){const p=queue[head++],q=p-base,x=q%nx,y=Math.floor(q/nx);
   if(x>0)push(p-1);if(x<nx-1)push(p+1);if(y>0)push(p-nx);if(y<ny-1)push(p+nx);
  }
 }
 progress('Selecting internal connected airspace');
 const labels=new Int32Array(N),components=[];let label=0;
 for(let start=0;start<N;start++){
  if(grid[start]!==1||labels[start])continue;
  label++;let head=0,tail=0;labels[start]=label;queue[tail++]=start;
  const push=p=>{if(grid[p]===1&&!labels[p]){labels[p]=label;queue[tail++]=p;}};
  while(head<tail){const p=queue[head++],x=p%nx,y=Math.floor(p/nx)%ny,z=Math.floor(p/plane);
   if(x>0)push(p-1);if(x<nx-1)push(p+1);if(y>0)push(p-nx);if(y<ny-1)push(p+nx);if(z>0)push(p-plane);if(z<nz-1)push(p+plane);
  }
  components.push({id:label,size:tail});
 }
 const selected=components.sort((a,b)=>b.size-a.size).slice(0,2).filter(c=>c.size*Math.abs(det)*stride[0]*stride[1]*stride[2]>=20000);
 assert(selected.length,'No sufficiently large interior airspace candidate; use a reviewed segmentation');
 const ids=new Set(selected.map(c=>c.id));for(let p=0;p<N;p++)grid[p]=ids.has(labels[p])?1:0;
 const mask=new Uint8Array(n);let count=0;const bounds=[[Infinity,-Infinity],[Infinity,-Infinity],[Infinity,-Infinity]];
 for(let k=0;k<nz;k++)for(let j=0;j<ny;j++)for(let i=0;i<nx;i++)if(grid[i+nx*j+plane*k]){
  const lo=[i,j,k].map((v,h)=>v*stride[h]),hi=lo.map((v,h)=>Math.min(d[h],v+stride[h]));
  for(let h=0;h<3;h++){bounds[h][0]=Math.min(bounds[h][0],lo[h]);bounds[h][1]=Math.max(bounds[h][1],hi[h]-1);}
  for(let z=lo[2];z<hi[2];z++)for(let y=lo[1];y<hi[1];y++){const base=d[0]*(y+d[1]*z);mask.fill(1,base+lo[0],base+hi[0]);count+=hi[0]-lo[0];}
 }
 assert(count>0&&count<n*.75,'Candidate occupancy exceeds admissible range');
 progress('Generating source-aligned surface');
 const center=volume.ras(...d.map(v=>(v-1)/2));
 const transform=[[.001,0,0,-center[0]*.001],[0,0,.001,-center[2]*.001],[0,-.001,0,center[1]*.001],[0,0,0,1]];
 const occupied=(i,j,k)=>i>=0&&i<nx&&j>=0&&j<ny&&k>=0&&k<nz&&grid[i+nx*j+plane*k];
 function eachFace(fn){
  for(let k=0;k<nz;k++)for(let j=0;j<ny;j++)for(let i=0;i<nx;i++)if(occupied(i,j,k)){
   const c=[i,j,k];
   for(let a=0;a<3;a++)for(const sign of [-1,1]){
    const neighbor=c.slice();neighbor[a]+=sign;if(!occupied(...neighbor))fn(c,a,sign);
   }
  }
 }
 let faces=0;eachFace(()=>faces++);assert(faces>0&&faces<=300000,'Candidate exceeds bounded surface complexity');
 const pos=new Float32Array(faces*12),indices=new Uint32Array(faces*6);let f=0;
 eachFace((c,a,sign)=>{
  const low=c.map((v,h)=>v*stride[h]-.5),high=c.map((v,h)=>Math.min(d[h],(v+1)*stride[h])-.5);
  const b=(a+1)%3,e=(a+2)%3;const corners=[[0,0],[1,0],[1,1],[0,1]];
  for(let v=0;v<4;v++){
   const q=low.slice();q[a]=sign>0?high[a]:low[a];q[b]=corners[v][0]?high[b]:low[b];q[e]=corners[v][1]?high[e]:low[e];
   const r=volume.ras(...q);pos.set([(r[0]-center[0])*.001,(r[2]-center[2])*.001,-(r[1]-center[1])*.001],f*12+v*3);
  }
  const o=f*4;indices.set(sign*det>0?[o,o+1,o+2,o,o+2,o+3]:[o,o+2,o+1,o,o+3,o+2],f*6);f++;
 });
 return {mask,pos,indices,transform,coarse:{shape,stride,labels,selected:selected.map(c=>c.id)},quality:{method:'block-centre HU <= -450, slice exterior rejection, largest interior 6-connected components',
   stride_vox:stride,analysis_grid:shape,sampled_HU_range:[min,max],selected_components:selected.length,source_voxels:count,
   candidate_volume_ml:count*Math.abs(det)/1000,triangles:faces*2,source_bounds_vox:bounds,
   touches_source_boundary:bounds.some((b,h)=>b[0]===0||b[1]===d[h]-1),review:'PENDING',
   limitations:['Coarse block-expanded airspace candidate; not full lung, lobe, vessel or airway segmentation','No interpolation or smoothing; voxel-cell boundary, no manifold certification','May include nonpulmonary interior air or omit dense/connected lung regions'] }};
}
function glb(pos,indices){
 const min=[Infinity,Infinity,Infinity],max=[-Infinity,-Infinity,-Infinity];
 for(let i=0;i<pos.length;i++){const j=i%3;min[j]=Math.min(min[j],pos[i]);max[j]=Math.max(max[j],pos[i]);}
 const doc={asset:{version:'2.0',generator:'PulmoSIMU CASE01'},scene:0,scenes:[{nodes:[0]}],nodes:[{mesh:0,name:'lung_airspace_candidate'}],
 meshes:[{name:'lung_airspace_candidate',primitives:[{attributes:{POSITION:0},indices:1,material:0}]}],
 materials:[{doubleSided:true,pbrMetallicRoughness:{baseColorFactor:[.72,.73,.69,1],roughnessFactor:.9,metallicFactor:0}}],
 buffers:[{byteLength:pos.byteLength+indices.byteLength}],
 bufferViews:[{buffer:0,byteOffset:0,byteLength:pos.byteLength,target:34962},{buffer:0,byteOffset:pos.byteLength,byteLength:indices.byteLength,target:34963}],
 accessors:[{bufferView:0,componentType:5126,count:pos.length/3,type:'VEC3',min,max},{bufferView:1,componentType:5125,count:indices.length,type:'SCALAR'}]};
 const json=new TextEncoder().encode(JSON.stringify(doc)),len=(json.length+3)&~3;
 const out=new ArrayBuffer(28+len+pos.byteLength+indices.byteLength),dv=new DataView(out),u=new Uint8Array(out);
 dv.setUint32(0,0x46546c67,true);dv.setUint32(4,2,true);dv.setUint32(8,out.byteLength,true);dv.setUint32(12,len,true);dv.setUint32(16,0x4e4f534a,true);
 u.fill(32,20,20+len);u.set(json,20);dv.setUint32(20+len,pos.byteLength+indices.byteLength,true);dv.setUint32(24+len,0x004e4942,true);
 u.set(new Uint8Array(pos.buffer),28+len);u.set(new Uint8Array(indices.buffer),28+len+pos.byteLength);return out;
}
root.PulmoLocalCTCase=Object.freeze({candidate,glb});
})(typeof self!=='undefined'?self:globalThis);
