/* Image-derived bright-sheet evidence, not a named-lobe segmentation.
 * All arrays are on the declared block-centre grid, not the native voxel grid.
 */
(function(root){
'use strict';
function eigen(a,b,c,d,e,f){
 const A=[[a,d,e],[d,b,f],[e,f,c]],V=[[1,0,0],[0,1,0],[0,0,1]];
 for(let it=0;it<12;it++){
  let p=0,q=1;for(const [i,j] of [[0,2],[1,2]])if(Math.abs(A[i][j])>Math.abs(A[p][q])){p=i;q=j;}
  const off=A[p][q];if(Math.abs(off)<1e-7)break;
  const t=Math.atan2(2*off,A[q][q]-A[p][p])/2,cs=Math.cos(t),sn=Math.sin(t);
  const aa=A[p][p],bb=A[q][q];
  A[p][p]=cs*cs*aa-2*cs*sn*off+sn*sn*bb;A[q][q]=sn*sn*aa+2*cs*sn*off+cs*cs*bb;
  A[p][q]=A[q][p]=0;
  for(let k=0;k<3;k++){
   if(k!==p&&k!==q){const x=A[k][p],y=A[k][q];A[k][p]=A[p][k]=cs*x-sn*y;A[k][q]=A[q][k]=sn*x+cs*y;}
   const x=V[k][p],y=V[k][q];V[k][p]=cs*x-sn*y;V[k][q]=sn*x+cs*y;
  }
 }
 const ids=[0,1,2].sort((i,j)=>Math.abs(A[j][j])-Math.abs(A[i][i]));
 return {values:ids.map(i=>A[i][i]),normal:V.map(row=>row[ids[0]]),normal2:V.map(row=>row[ids[1]]),axis:V.map(row=>row[ids[2]])};
}
function smooth(src,shape,h,sigma){
 const [nx,ny,nz]=shape,steps=[1,nx,nx*ny];let input=src;
 for(let axis=0;axis<3;axis++){
  const r=Math.ceil(3*sigma/h[axis]),weights=Array.from({length:r+1},(_,i)=>Math.exp(-.5*(i*h[axis]/sigma)**2));
  const norm=weights[0]+2*weights.slice(1).reduce((a,b)=>a+b,0),out=new Float32Array(src.length),step=steps[axis];
  for(let z=0;z<nz;z++)for(let y=0;y<ny;y++)for(let x=0;x<nx;x++){
   const p=x+nx*(y+ny*z),i=axis===0?x:axis===1?y:z;let v=input[p]*weights[0];
   for(let k=1;k<=r;k++)v+=weights[k]*(input[p+(Math.min(shape[axis]-1,i+k)-i)*step]+input[p+(Math.max(0,i-k)-i)*step]);
   out[p]=v/norm;
  }input=out;
 }return input;
}
function evaluate(volume,shape,stride,labelMap,progress=()=>{}){
 const [nx,ny,nz]=shape,d=volume.dims,N=nx*ny*nz,plane=nx*ny,a=volume.affine;
 if(N>3000000||labelMap.length!==d.reduce((a,b)=>a*b,1))throw Error('Invalid fissure grid or labels');
 const spacing=[0,1,2].map(j=>Math.hypot(...a.slice(0,3).map(r=>r[j]))),h=spacing.map((s,i)=>s*stride[i]);
 const score=new Uint8Array(N),regions=new Uint8Array(N),support=new Uint8Array(N),sheetSide=new Uint8Array(N);
 const report={schema:'pulmo.fissure-evidence/1',grid_shape:shape,stride_vox:stride,step_mm:h,
  sampling:'nearest native HU at block centre; final partial blocks excluded from differential stencil',
  scales_mm:[1.5,2.5],score_encoding:'uint8 sheet response / 255; zero also outside evaluated support',
  threshold:110,review:'PENDING',clinical_navigation_allowed:false};
 const orthogonal=[0,1,2].every(i=>[0,1,2].every(j=>i===j||Math.abs(a.slice(0,3).reduce((s,r)=>s+r[i]*r[j],0)/(spacing[i]*spacing[j]))<1e-4));
 if(!orthogonal||Math.max(...h)>4||Math.min(...shape)<5)return {score,regions,support,report:{...report,status:'NOT_ASSESSED',reason:'Physical grid unsuitable for bounded sheet analysis',sides:[]}};
 const image=new Float32Array(N);
 progress('Sampling CT for physical-scale fissure analysis');
 for(let z=0;z<nz;z++)for(let y=0;y<ny;y++)for(let x=0;x<nx;x++){
  const p=x+nx*(y+ny*z),lo=[x,y,z].map((i,k)=>i*stride[k]),hi=lo.map((i,k)=>Math.min(d[k],i+stride[k]));
  image[p]=Math.max(-1000,Math.min(300,volume.voxel(...lo.map((v,k)=>(v+hi[k]-1)/2))));
  let l=0,r=0,u=0;
  for(let k=lo[2];k<hi[2];k++)for(let j=lo[1];j<hi[1];j++)for(let i=lo[0];i<hi[0];i++){
   const v=labelMap[i+d[0]*(j+d[1]*k)];if(v===1)l++;else if(v===2)r++;else if(v)u++;
  }
  support[p]=l&&!r&&!u?1:r&&!l&&!u?2:0;
 }
 if(!support.some(x=>x===1||x===2))return {score,regions,support,report:{...report,status:'NOT_ASSESSED',reason:'No bilateral candidate support',sides:[]}};
 const at=(x,y,z)=>x+nx*(y+ny*z);
 const sampleSide=(x,y,z)=>x>=0&&x<nx&&y>=0&&y<ny&&z>=0&&z<nz?support[at(x,y,z)]:0;
 const lim=shape.map((n,i)=>Math.floor(d[i]/stride[i])-1);
 for(const sigma of report.scales_mm){
  progress('Evaluating bright-sheet Hessian at '+sigma+' mm');
  const I=smooth(image,shape,h,sigma),s2=sigma*sigma;
  for(let z=1;z<lim[2];z++)for(let y=1;y<lim[1];y++)for(let x=1;x<lim[0];x++){
   const p=at(x,y,z),v=I[p];if(v< -950||v>100)continue;
   const xx=s2*(I[p+1]-2*v+I[p-1])/h[0]**2,yy=s2*(I[p+nx]-2*v+I[p-nx])/h[1]**2,zz=s2*(I[p+plane]-2*v+I[p-plane])/h[2]**2;
   if(xx+yy+zz>-12)continue;
   const mixed=(a,b,i,j)=>s2*(I[p+a+b]-I[p+a-b]-I[p-a+b]+I[p-a-b])/(4*h[i]*h[j]);
   const eig=eigen(xx,yy,zz,mixed(1,nx,0,1),mixed(1,plane,0,2),mixed(nx,plane,1,2));
   const [l1,l2,l3]=eig.values;if(l1>=-20)continue;
   const ratio=Math.hypot(l2,l3)/Math.abs(l1);if(ratio>.65)continue;
   let side=0;
   for(const mm of [3,5,7]){
    const delta=eig.normal.map((n,i)=>Math.round(n*mm/h[i]));
    if(!delta.some(Boolean))continue;
    const a=sampleSide(x+delta[0],y+delta[1],z+delta[2]),b=sampleSide(x-delta[0],y-delta[1],z-delta[2]);
    if(a&&a===b){side=a;break;}
   }
   if(!side||(support[p]&&support[p]!==side))continue;
   const response=Math.exp(-(ratio**2)/(2*.32**2))*(1-Math.exp(-l1*l1/(2*65**2)));
   const strength=Math.round(255*response);if(strength>score[p]){score[p]=strength;sheetSide[p]=side;}
  }
 }
 // Split only when strong measured sheets already disconnect coarse support.
 // No geometric plane completion, no forced lobe count or named lobes.
 const sides=[],visited=new Uint8Array(N),queue=new Int32Array(N);
 for(const side of [1,2]){
  const total=support.reduce((n,v)=>n+(v===side),0);if(!total)continue;
  let barrier=0;const components=[];
  function isBarrier(p){return support[p]===side&&score[p]>=report.threshold&&sheetSide[p]===side;}
  function flood(start,mark,emit=0){
   let head=0,tail=0,contact=0;queue[tail++]=start;visited[start]=mark;
   while(head<tail){const p=queue[head++],x=p%nx,y=Math.floor(p/nx)%ny,z=Math.floor(p/plane);if(emit)regions[p]=emit;
    const push=q=>{if(score[q]>=report.threshold&&sheetSide[q]===side){contact++;return;}if(support[q]!==side)return;if(visited[q]!==mark){visited[q]=mark;queue[tail++]=q;}};
    if(x>0)push(p-1);if(x<nx-1)push(p+1);if(y>0)push(p-nx);if(y<ny-1)push(p+nx);if(z>0)push(p-plane);if(z<nz-1)push(p+plane);
   }return {start,count:tail,barrier_faces:contact};
  }
  for(let p=0;p<N;p++)if(support[p]===side){if(isBarrier(p)){barrier++;continue;}if(!visited[p])components.push(flood(p,1));}
  components.sort((a,b)=>b.count-a.count);
  const major=components.filter(c=>c.count>=total*.08),expected=side===1?2:3;
  const accepted=major.length===expected&&major.reduce((s,c)=>s+c.count,0)>=total*.9&&barrier/total<=.08&&major.every(c=>c.barrier_faces>=Math.max(4,Math.ceil(c.count**(2/3)*.05)));
  // Unresolved support and barrier remain explicit (10 left, 20 right).
  for(let p=0;p<N;p++)if(support[p]===side)regions[p]=side*10;
  if(accepted)major.forEach((c,i)=>flood(c.start,2,side*10+i+1));
  sides.push({side:side===1?'left':'right',support_cells:total,barrier_cells:barrier,major_regions:major.length,
   status:accepted?'UNNAMED_REGION_PROPOSAL':'UNRESOLVED',regions:major.map((c,i)=>({label:accepted?side*10+i+1:null,cells:c.count,barrier_faces:c.barrier_faces})),
   assigned_cells:accepted?major.reduce((s,c)=>s+c.count,0):0});
 }
 let strong=0;for(const v of score)if(v>=report.threshold)strong++;
 return {score,regions,support,report:{...report,status:'EVIDENCE_COMPUTED',strong_sheet_cells:strong,sides,
  limitations:['Bright planar structures can be fissures, vessels, scars or artifacts; score is not a probability',
   'Analysis grid and anisotropic CT limit resolution; no fissure completeness claim',
   'Coarse barrier region proposals are unnamed and are not native-resolution lobe masks',
   'No forced separation; original bilateral masks and surfaces are unchanged']}};
}
root.PulmoFissureEvidence=Object.freeze({evaluate,eigen,smooth});
})(typeof self!=='undefined'?self:globalThis);
