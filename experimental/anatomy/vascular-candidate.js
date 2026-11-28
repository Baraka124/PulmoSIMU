/* Research bright-tube candidate, not artery/vein segmentation.
 * Coarse analysis grid. No connection completion or lumen diameter claim.
 */
(function(root){
'use strict';
function response(values){
 const [l1,l2,l3]=values;
 if(l1>=-15||l2>=-15)return 0;
 const round=Math.abs(l2/l1),axial=Math.abs(l3/l2);
 if(round<.4||axial>.5)return 0;
 return (1-Math.exp(-(round**2)/(2*.5**2)))*Math.exp(-(axial**2)/(2*.3**2))*(1-Math.exp(-(l1*l1+l2*l2)/(2*65**2)));
}
function run(volume,shape,stride,support,airwayMask,progress=()=>{}){
 const d=volume.dims,[nx,ny,nz]=shape,plane=nx*ny,N=plane*nz,a=volume.affine;
 if(N>3000000||support.length!==N||airwayMask.length!==d.reduce((x,y)=>x*y,1))throw Error('Invalid vascular grid inputs');
 const h=[0,1,2].map(i=>Math.hypot(...a.slice(0,3).map(r=>r[i]))*stride[i]);
 const score=new Uint8Array(N),labels=new Uint8Array(N),scale=new Uint8Array(N),side=new Uint8Array(N);
 const quality={schema:'pulmo.vascular-candidate/1',grid_shape:shape,stride_vox:stride,step_mm:h,scales_mm:[1.5,2.5,4],
 threshold:90,score_encoding:'uint8 response / 255; zero includes unassessed',scale_encoding:'index + 1 into scales_mm; zero no response',
 label_encoding:'1 left support; 2 right support; 0 background or unassigned',review:'PENDING',clinical_navigation_allowed:false,
 arterial_venous_identity:'UNRESOLVED',limitations:['Bright tubular structures are not necessarily blood vessels; bronchial walls and artifacts may respond',
 'Analysis-grid response and voxel-cell surface are not a native lumen reconstruction',
 'Six-connected components are not a vascular branch graph; no missing connections are invented',
 'No artery/vein classification, vessel radius or haemodynamic boundary conditions inferred']};
 const result=(status,reason,parts=[],components=[])=>({score,labels,scale,parts,quality:{...quality,status,reason,components,
  retained_cells:labels.reduce((s,v)=>s+(v>0),0),strong_response_cells:score.reduce((s,v)=>s+(v>=quality.threshold),0)}});
 const orthogonal=[0,1,2].every(i=>[0,1,2].every(j=>i===j||Math.abs(a.slice(0,3).reduce((s,r)=>s+r[i]*r[j],0)*stride[i]*stride[j]/(h[i]*h[j]))<1e-4));
 if(!orthogonal||Math.max(...h)>4||Math.min(...shape)<5||!support.some(v=>v===1||v===2))return result('NOT_ASSESSED','Suitable bilateral support and orthogonal physical grid required');
 const image=new Float32Array(N),excluded=new Uint8Array(N);
 const at=(x,y,z)=>x+nx*(y+ny*z),coord=(i,k)=>(i*stride[k]+Math.min(d[k],(i+1)*stride[k])-1)/2;
 progress('Sampling CT and excluding recovered airway lumen');
 for(let z=0;z<nz;z++)for(let y=0;y<ny;y++)for(let x=0;x<nx;x++){
  const p=at(x,y,z),hu=volume.voxel(coord(x,0),coord(y,1),coord(z,2));
  if(!Number.isFinite(hu))throw Error('Nonfinite vessel source sample');
  image[p]=Math.max(-1000,Math.min(500,hu));
  const lo=[x,y,z].map((v,k)=>v*stride[k]),hi=lo.map((v,k)=>Math.min(d[k],v+stride[k]));
  let hit=false;
  for(let k=lo[2];k<hi[2]&&!hit;k++)for(let j=lo[1];j<hi[1]&&!hit;j++)for(let i=lo[0];i<hi[0];i++)if(airwayMask[i+d[0]*(j+d[1]*k)]){hit=true;break;}
  excluded[p]=hit?1:0;
 }
 const get=(x,y,z)=>x>=0&&x<nx&&y>=0&&y<ny&&z>=0&&z<nz?support[at(x,y,z)]:0;
 const lim=shape.map((_,i)=>Math.floor(d[i]/stride[i])-1);
 const {smooth,eigen}=root.PulmoFissureEvidence;
 for(let k=0;k<quality.scales_mm.length;k++){
  const sigma=quality.scales_mm[k],I=smooth(image,shape,h,sigma),s2=sigma*sigma;
  progress('Vascular Hessian enhancement · '+sigma+' mm');
  for(let z=1;z<lim[2];z++)for(let y=1;y<lim[1];y++)for(let x=1;x<lim[0];x++){
   const p=at(x,y,z);if(excluded[p]||image[p]<-650)continue;
   const v=I[p],xx=s2*(I[p+1]-2*v+I[p-1])/h[0]**2,yy=s2*(I[p+nx]-2*v+I[p-nx])/h[1]**2,zz=s2*(I[p+plane]-2*v+I[p-plane])/h[2]**2;
   if(xx+yy+zz>-30)continue;
   const mixed=(a,b,i,j)=>s2*(I[p+a+b]-I[p+a-b]-I[p-a+b]+I[p-a-b])/(4*h[i]*h[j]);
   const e=eigen(xx,yy,zz,mixed(1,nx,0,1),mixed(1,plane,0,2),mixed(nx,plane,1,2)),strength=Math.round(255*response(e.values));
   if(strength<=score[p])continue;
   // Require same-side airspace around the candidate along both transverse
   // eigendirections. Dense cores need not themselves belong to the air mask.
   const transverse=n=>{
    for(const mm of [3,5,8,12]){
     const v=n.map((a,i)=>Math.round(a*mm/h[i]));if(!v.some(Boolean))continue;
     const l=get(x+v[0],y+v[1],z+v[2]),r=get(x-v[0],y-v[1],z-v[2]);
     if(l&&l===r)return l;
    }return 0;
   };
   const s=transverse(e.normal);if(!s||s!==transverse(e.normal2)||(support[p]&&support[p]!==s))continue;
   score[p]=strength;scale[p]=k+1;side[p]=s;
  }
 }
 progress('Measuring connected vascular response regions');
 const seen=new Uint8Array(N),queue=new Int32Array(N),components=[],minCells=Math.max(3,Math.ceil(12/(h[0]*h[1]*h[2])));
 for(let start=0;start<N;start++)if(!seen[start]&&score[start]>=quality.threshold&&side[start]){
  const s=side[start];let head=0,tail=0,peak=0,sum=0,xyz=[0,0,0];queue[tail++]=start;seen[start]=1;
  while(head<tail){const p=queue[head++],x=p%nx,y=Math.floor(p/nx)%ny,z=Math.floor(p/plane);
   peak=Math.max(peak,score[p]);sum+=score[p];xyz[0]+=coord(x,0);xyz[1]+=coord(y,1);xyz[2]+=coord(z,2);
   const push=q=>{if(!seen[q]&&side[q]===s&&score[q]>=quality.threshold){seen[q]=1;queue[tail++]=q;}};
   if(x>0)push(p-1);if(x<nx-1)push(p+1);if(y>0)push(p-nx);if(y<ny-1)push(p+nx);if(z>0)push(p-plane);if(z<nz-1)push(p+plane);
  }
  if(tail<minCells)continue;
  if(components.length>=20000)return result('EVIDENCE_ONLY','Connected component budget exceeded; no candidate surface');
  for(let i=0;i<tail;i++)labels[queue[i]]=s;
  components.push({side:s===1?'left':'right',cells:tail,grid_volume_mm3:tail*h[0]*h[1]*h[2],mean_response:sum/tail/255,peak_response:peak/255,centroid_RAS_mm:volume.ras(...xyz.map(v=>v/tail))});
 }
 if(!components.length)return result('UNRESOLVED','No sufficiently large supported tubular component');
 // Independent bilateral candidate meshes. Grid boundary, not a fitted lumen.
 const center=volume.ras(...d.map(v=>(v-1)/2)),parts=[];
 const map=q=>{const r=volume.ras(...q);return [(r[0]-center[0])*.001,(r[2]-center[2])*.001,-(r[1]-center[1])*.001];};
 const det=a[0][0]*(a[1][1]*a[2][2]-a[1][2]*a[2][1])-a[0][1]*(a[1][0]*a[2][2]-a[1][2]*a[2][0])+a[0][2]*(a[1][0]*a[2][1]-a[1][1]*a[2][0]);
 let faces=0;
 for(const s of [1,2]){
  const pos=[],indices=[];
  for(let p=0;p<N;p++)if(labels[p]===s){
   const c=[p%nx,Math.floor(p/nx)%ny,Math.floor(p/plane)],lo=c.map((v,i)=>v*stride[i]-.5),hi=c.map((v,i)=>Math.min(d[i],(v+1)*stride[i])-.5);
   for(let axis=0;axis<3;axis++)for(const sign of [-1,1]){
    const n=c.slice();n[axis]+=sign;if(n.every((v,i)=>v>=0&&v<shape[i])&&labels[at(...n)]===s)continue;
    if(++faces>120000)return result('MASK_ONLY','Surface triangle budget exceeded',[],components);
    const b=(axis+1)%3,e=(axis+2)%3,base=pos.length/3;
    for(const [u,v] of [[0,0],[1,0],[1,1],[0,1]]){const q=lo.slice();q[axis]=sign>0?hi[axis]:lo[axis];q[b]=u?hi[b]:lo[b];q[e]=v?hi[e]:lo[e];pos.push(...map(q));}
    indices.push(...(sign*det>0?[base,base+1,base+2,base,base+2,base+3]:[base,base+2,base+1,base,base+3,base+2]));
   }
  }
  if(indices.length)parts.push({name:s===1?'left_vascular_candidate':'right_vascular_candidate',pos:new Float32Array(pos),indices:new Uint32Array(indices)});
 }
 quality.surface_components=parts.map(p=>({name:p.name,triangles:p.indices.length/3}));
 return result('CANDIDATE','Unclassified bright-tube regions',parts,components);
}
root.PulmoVascularCandidate=Object.freeze({run,response});
})(typeof self!=='undefined'?self:globalThis);
