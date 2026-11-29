/* Advisory geometry budget preflight. Python rechecks all actual inputs. */
(function(root){
'use strict';
const limits={surface_grid:2000000,volume_grid:2000000,volume_foreground:50000,branch_grid:8000000,differential_grid:2000000};
function run(volume,labels,airway){
 const [nx,ny,nz]=volume.dims,N=nx*ny*nz;
 if(labels.length!==N||airway.length!==N)throw Error('Domain preflight shape mismatch');
 const a=volume.affine,h=[0,1,2].map(i=>Math.hypot(...a.slice(0,3).map(r=>r[i])));
 const orthogonal=h.every(s=>Number.isFinite(s)&&s>=.1&&s<=10)&&[0,1,2].every(i=>[0,1,2].every(j=>i===j||Math.abs(a.slice(0,3).reduce((s,r)=>s+r[i]*r[j],0)/(h[i]*h[j]))<1e-5));
 const accum=Array.from({length:6},()=>({count:0,min:[nx,ny,nz],max:[-1,-1,-1]}));
 const add=(g,x,y,z)=>{const t=accum[g];t.count++;if(x<t.min[0])t.min[0]=x;if(y<t.min[1])t.min[1]=y;if(z<t.min[2])t.min[2]=z;if(x>t.max[0])t.max[0]=x;if(y>t.max[1])t.max[1]=y;if(z>t.max[2])t.max[2]=z;};
 for(let p=0;p<N;p++){
  const l=labels[p],w=airway[p];if(l>4||w>1)throw Error('Invalid preflight labels');if(!l&&!w)continue;
  const x=p%nx,y=Math.floor(p/nx)%ny,z=Math.floor(p/(nx*ny));
  if(l){add(0,x,y,z);add(l,x,y,z);}if(w)add(5,x,y,z);
 }
 const crop=(t,margin)=>{const bounds=t.min.map((v,i)=>[Math.max(0,v-margin),Math.min(volume.dims[i],t.max[i]+margin+1)]),shape=bounds.map(p=>p[1]-p[0]);return {bounds,shape,voxels:shape.reduce((a,b)=>a*b,1)}};
 const objects=[];
 for(let i=0;i<accum.length;i++){
  const t=accum[i];if(!t.count)continue;const b=crop(t,1),d=crop(t,3);
  const fits=(b,limit,min=3)=>orthogonal&&Math.min(...b.shape)>=min&&b.voxels<=limit;
  const surface=fits(b,limits.surface_grid),volumeOK=fits(b,limits.volume_grid)&&t.count<=limits.volume_foreground;
  objects.push({id:i===0?'all_airspace':i===5?'proximal_airway_candidate':'airspace_label_'+i,region_label:i>=1&&i<=4?i:null,foreground_voxels:t.count,native_crop:b,
    surface:surface?'WITHIN_BUDGET':'PREPARATION_REQUIRED',volume:volumeOK?'WITHIN_BUDGET':'PREPARATION_REQUIRED',
    branch:i===5?(fits(b,limits.branch_grid)?'WITHIN_BUDGET':'PREPARATION_REQUIRED'):'NOT_APPLICABLE',
    differential:i===5?(fits(d,limits.differential_grid,5)?'WITHIN_BUDGET':'PREPARATION_REQUIRED'):'NOT_APPLICABLE',
    touches_source_boundary:t.min.some(v=>v===0)||t.max.some((v,i)=>v===volume.dims[i]-1),solver_ready:false});
 }
 return {schema:'pulmo.domain-preflight/1',engine_limits:limits,spacing_mm:h,orthogonal_grid:orthogonal,objects,
  note:'Advisory native crop budget only; no topology, surface quality, approval or solver readiness implied. Python must recheck.'};
}
root.PulmoDomainPreflight=Object.freeze({run});
})(typeof self!=='undefined'?self:globalThis);
