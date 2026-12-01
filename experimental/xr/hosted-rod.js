/* INT06F: 3D discrete extensible centreline equilibrium inside conservative
 * graph-centred balls. Fixed endpoints, no twist, tissue contact or insertion.
 * Bending uses rest-length finite differences, not a geometrically exact rod.
 */
(function(root){"use strict";
const check=(v,m)=>{if(!v)throw Error(m);},finite=Number.isFinite;
const sub=(a,b)=>a.map((x,k)=>x-b[k]),dot=(a,b)=>a.reduce((s,x,k)=>s+x*b[k],0),norm=a=>Math.hypot(...a);
function solve(model,candidate,bending,params){
 const {startIndex,endIndex,axialRigidityN:EA,parameterSource,sourceNote}=params||{};
 check(Number.isSafeInteger(startIndex)&&Number.isSafeInteger(endIndex)&&startIndex>=0&&endIndex<candidate?.path?.length&&endIndex-startIndex>=2&&endIndex-startIndex<=96,"Select a contiguous 3–97 node research window");
 check(finite(EA)&&EA>=.001&&EA<=1e8&&["ASSUMED","OPERATOR_REPORTED_MEASUREMENT"].includes(parameterSource)&&typeof sourceNote==="string"&&sourceNote.trim().length>=3&&sourceNote.length<=300,"Explicit axial properties and provenance required");
 const verified=root.PulmoHostedBiomechanics.analyze(model,candidate,bending.inputs),EI=verified.inputs.bendingRigidityNm2;
 check(bending.schema===verified.schema&&Math.abs(verified.energyJ-bending.energyJ)<=1e-10,"Bending report mismatch");
 const ids=candidate.path.slice(startIndex,endIndex+1),edges=candidate.edges.slice(startIndex,endIndex),n=ids.length,origin=model.nodes[ids[0]],p=ids.map(i=>sub(model.nodes[i],origin).map(x=>x/1000)),required=candidate.requiredRadiusMM/1000;
 check(new Set(ids).size===ids.length,"Repeated-node window not supported");
 const lengths=edges.map((_,i)=>norm(sub(p[i+1],p[i]))),L=lengths.reduce((s,x)=>s+x,0),h=L/(n-1);
 check(h>=.00005&&L<=2&&lengths.every(x=>x>=h*.2&&x<=h*5),"Window resolution outside numerical budget");
 // Endpoint displacement is zero; each interior ball is bounded by both adjacent
 // edge radii. Convex interpolation of displacements bounds every segment.
 const balls=ids.map((id,i)=>i===0||i===n-1?0:Math.max(0,Math.min(model.nodeBounds[id],model.edgeBounds[edges[i-1]],model.edgeBounds[edges[i]])/1000-required));
 const scale=EA*h*h/EI;check(finite(scale)&&scale<=1e5,"Axial-to-bending stiffness ratio outside numerical budget");
 const q=p.map(v=>v.map(x=>x/h)),l=lengths.map(x=>x/h),r=balls.map(x=>x/h);
 const project=(x,i)=>{const d=sub(x,q[i]),dlen=norm(d),f=dlen>r[i]?r[i]/dlen:1;return q[i].map((v,k)=>v+f*d[k]);};
 function evaluate(x){
  const g=x.map(()=>[0,0,0]);let axial=0,bend=0;
  for(let i=0;i<n-1;i++){const d=sub(x[i+1],x[i]),s=norm(d);check(s>1e-8,"Collapsed rod segment");const e=s-l[i],w=scale/l[i];axial+=.5*w*e*e;for(let k=0;k<3;k++){const v=w*e*d[k]/s;g[i][k]-=v;g[i+1][k]+=v;}}
  for(let i=1;i<n-1;i++){const a=l[i-1],b=l[i],dual=(a+b)/2,d=x[i].map((v,k)=>(x[i+1][k]-v)/b-(v-x[i-1][k])/a);bend+=.5*dot(d,d)/dual;for(let k=0;k<3;k++){const v=d[k]/dual;g[i-1][k]+=v/a;g[i][k]-=v*(1/a+1/b);g[i+1][k]+=v/b;}}
  return {energy:axial+bend,axial,bend,g};
 }
 let x=q.map(v=>v.slice()),st=evaluate(x),initial=st.energy,alpha=1/Math.max(1,scale,32),iterations=0,residual=Infinity;
 const tolerance=1e-6;
 // Projected gradient mapping with bounded backtracking; no unconverged result
 // is published as equilibrium. Objective scales by EI/h.
 for(;iterations<=3000;iterations++){
  residual=Math.max(...x.map((v,i)=>norm(sub(v,project(sub(v,st.g[i]),i)))));
  if(residual<=tolerance)break;
  let accepted=false;
  for(let j=0;j<40;j++){const y=x.map((v,i)=>project(v.map((u,k)=>u-alpha*st.g[i][k]),i)),delta=y.map((v,i)=>sub(v,x[i])),slope=delta.reduce((a,d,i)=>a+dot(d,st.g[i]),0);
   let trial;try{trial=evaluate(y);}catch{alpha*=.5;continue;}
   if(trial.energy<=st.energy+1e-4*slope+1e-14*Math.max(1,st.energy)){x=y;st=trial;alpha=Math.min(alpha*1.25,1);accepted=true;break;}alpha*=.5;
  }
  if(!accepted)break;
 }
 const base={schema:"pulmo.bounded-rod-equilibrium/1",model:"REST_LENGTH_FINITE_DIFFERENCE_EXTENSIBLE_CENTRELINE_FIXED_ENDPOINTS",inputs:Object.freeze({...params,bendingRigidityNm2:EI}),iterations,projectedResidual:residual,residualTolerance:tolerance,clinicalNavigationAllowed:false,anatomicalContactSolved:false,shaftClearanceVerified:false,torsionSolved:false,selfContactSolved:false,hardwareCommand:false};
 if(residual>tolerance)return Object.freeze({...base,status:"NOT_CONVERGED",equilibriumSolved:false});
 const displacement=x.map((v,i)=>norm(sub(v,q[i]))*h),strain=lengths.map((v,i)=>norm(sub(x[i+1],x[i]))*h/v-1),maxStrain=Math.max(...strain.map(Math.abs));
 const remaining=edges.map((e,i)=>model.edgeBounds[e]/1000-Math.max(displacement[i],displacement[i+1])-required);
 check(displacement.every((v,i)=>v<=balls[i]+1e-10)&&remaining.every(v=>v>=-1e-10)&&finite(st.energy)&&st.energy<=initial+1e-10,"Constraint or energy verification failed");
 if(maxStrain>.05)return Object.freeze({...base,status:"OUTSIDE_AXIAL_STRAIN_REGIME",equilibriumSolved:false,maxAbsAxialStrain:maxStrain});
 const rows=x.map((v,i)=>Object.freeze({nodeId:ids[i],referenceRASmm:Object.freeze(model.nodes[ids[i]].slice()),deformedRASmm:Object.freeze(v.map((u,k)=>origin[k]+u*h*1000)),displacementMM:displacement[i]*1000,boundMM:balls[i]*1000,constraintActive:i>0&&i<n-1&&balls[i]-displacement[i]<=1e-7}));
 return Object.freeze({...base,status:"BOUNDED_MODEL_STATIONARY",equilibriumSolved:true,localMinimumVerified:false,voxelUnionEnvelopeBoundVerified:true,rows:Object.freeze(rows),initialEnergyJ:initial*EI/h,bendingEnergyJ:st.bend*EI/h,axialEnergyJ:st.axial*EI/h,totalEnergyJ:st.energy*EI/h,maxAbsAxialStrain:maxStrain,maximumDisplacementMM:Math.max(...displacement)*1000,minimumRemainingBoundMM:Math.max(0,Math.min(...remaining))*1000,activeInteriorConstraints:rows.filter(v=>v.constraintActive).length});
}
root.PulmoHostedRod=Object.freeze({solve});if(typeof module!=="undefined")module.exports=root.PulmoHostedRod;
})(globalThis);
