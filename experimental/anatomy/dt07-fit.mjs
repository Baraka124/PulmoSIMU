import {mapProfile,profileRunner} from './dt07-profile.mjs';
const dot=(x,y)=>x.reduce((s,v,i)=>s+v*y[i],0);
const clip=(x,i)=>Math.max(1,Math.min([6,5][i],x));
export function information(u,v){
 if(u.length!==v.length||![...u,...v].every(Number.isFinite))throw Error('Invalid sensitivities');
 const a=dot(u,u),b=dot(u,v),c=dot(v,v),det=Math.max(0,a*c-b*b);
 const hi=(a+c+Math.hypot(a-c,2*b))/2,lo=hi?det/hi:0;
 if(!Number.isFinite(hi+lo))throw Error('Unstable information');
 const rank=hi===0?0:lo<=hi*1e-12?1:2;
 if(rank<2)return {rank,sd:null,condition:null};
 return {rank,condition:Math.sqrt(hi/lo),sd:[Math.sqrt(c/det),Math.sqrt(a/det)],correlation:-b/Math.sqrt(a*c),covariance:[[c/det,-b/det],[-b/det,a/det]]};
}
export function fit(input,lobe){
 const profile=structuredClone(input),m=mapProfile(profile);
 const row=profile.lobes.find(r=>r.lobe===lobe);
 if(!row)throw Error('Select one known lobe');
 const train=m.observations.filter(o=>o.role==='training');
 const result={lobe,clinical_validated:false,parameter_order:['airway','vascular'],training:train.map(o=>o.key),estimates:null,absolute_conductance_calibrated:false};
 if(train.length<2)return {...result,status:'INSUFFICIENT_TRAINING'};
 profile.observations=[];
 const run=profileRunner(),cache=new Map();
 function evaluate(x){
  const key=x.join('/');
  if(!cache.has(key)){
   [row.airway.value,row.vascular.value]=x;
   const y=run(profile).summary;
   const r=train.map(o=>(y[o.key]-o.value)/o.sigma);
   const loss=dot(r,r);
   if(!Number.isFinite(loss))throw Error('Invalid weighted loss');
   cache.set(key,{y,r,loss});
  }
  return cache.get(key);
 }
 let x=[row.airway.value,row.vascular.value],base=evaluate(x);
 const history=[base.loss];
 for(let iter=0;iter<=10;iter++){
  const J=x.map((z,i)=>{
   const h=z+.005<=[6,5][i] ? .005 : -.005;
   const next=evaluate(x.map((w,j)=>j===i?w+h:w));
   return next.r.map((r,j)=>(r-base.r[j])/h);
  });
  const info=information(...J);
  Object.assign(result,{info,history,evaluations:cache.size});
  if(info.rank<2||info.condition>1e4)return {...result,status:'UNIDENTIFIABLE'};
  const gradient=J.map(col=>dot(col,base.r));
  const step=info.covariance.map(r=>-dot(r,gradient));
  const proposal=x.map((z,i)=>clip(z+step[i],i));
  if(Math.max(...proposal.map((z,i)=>Math.abs(z-x[i])))<.0001){
   if(x.some((z,i)=>z===1||z===[6,5][i]))return {...result,status:'BOUND_LIMITED'};
   const weak=info.sd.some((s,i)=>s>=[5,4][i]/2);
   if(weak)return {...result,status:'WEAK_INFORMATION'};
   const scores=m.observations.map(o=>({...o,predicted:base.y[o.key],standardized_error:(base.y[o.key]-o.value)/o.sigma}));
   return {...result,status:'LOCAL_FIT',estimates:x,scores};
  }
  if(iter===10)break;
  let accepted=false;
  for(const alpha of [1,.5,.25,.125]){
   const trial=x.map((z,i)=>z+alpha*(proposal[i]-z)),next=evaluate(trial);
   if(next.loss<base.loss){x=trial;base=next;history.push(base.loss);accepted=true;break;}
  }
  if(!accepted)break;
 }
 return {...result,evaluations:cache.size,status:'NOT_CONVERGED'};
}
