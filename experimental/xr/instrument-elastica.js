/* Planar inextensible elastica, angle-based finite elements, dead tip loads.
 * SI units, large rotations, linear moment-curvature law, no contact.
 */
(function(root){"use strict";
const check=(v,m)=>{if(!v)throw Error(m);},finite=Number.isFinite;
function solve(p){
 const {lengthM:L,bendingRigidityNm2:EI,axialTipForceN:Fx,transverseTipForceN:Fy,tipMomentNm:M,elements:n,parameterSource,sourceNote}=p||{};
 check([L,EI,Fx,Fy,M].every(finite)&&L>=.001&&L<=2&&EI>=1e-10&&EI<=100&&Fx>=0&&Fx<=100&&Math.abs(Fy)<=100&&Math.abs(M)<=10&&Number.isInteger(n)&&n>=4&&n<=64,"Invalid input or budget; compressive dead loads excluded");
 check(["ASSUMED","OPERATOR_REPORTED_MEASUREMENT","MANUFACTURED_BENCHMARK"].includes(parameterSource)&&typeof sourceNote==="string"&&sourceNote.trim().length>=3&&sourceNote.length<=300,"Explicit provenance required");
 const fx=Fx*L*L/EI,fy=Fy*L*L/EI,m=M*L/EI,h=1/n;
 check(Math.hypot(fx,fy)<=20&&Math.abs(m)<=3,"Outside dimensionless load budget");
 const K=Array.from({length:n},()=>new Float64Array(n));
 for(let e=0;e<n;e++){const ids=[e-1,e];for(let i=0;i<2;i++)for(let j=0;j<2;j++)if(ids[i]>=0&&ids[j]>=0)K[ids[i]][ids[j]]+=(i===j?1:-1)/h;}
 function evaluate(t,load=1,jac=false){
  let energy=0;const r=new Float64Array(n),A=jac?K.map(v=>Float64Array.from(v)):null;
  for(let e=0;e<n;e++){
   const ids=[e-1,e],a=e?t[e-1]:0,b=t[e],d=b-a,mid=(a+b)/2,c=Math.cos(mid),s=Math.sin(mid);
   energy+=d*d/(2*h)-load*h*(fx*c+fy*s);
   const g=load*h*(fx*s-fy*c)/2,j=load*h*(fx*c+fy*s)/4;
   r[e]+=d/h+g;if(e)r[e-1]+=-d/h+g;
   if(jac)for(const i of ids)for(const k of ids)if(i>=0&&k>=0)A[i][k]+=j;
  }
  energy-=load*m*t[n-1];r[n-1]-=load*m;
  return {energy,r,A,residual:Math.max(...Array.from(r,Math.abs))};
 }
 let theta=new Float64Array(n),totalIterations=0;
 const tol=1e-9*(1+Math.hypot(fx,fy)+Math.abs(m)),steps=24;
 for(let s=1;s<=steps;s++){
  const load=s/steps;
  for(let i=0;i<80;i++){
   const st=evaluate(theta,load,true);if(st.residual<=tol)break;
   let d;try{d=root.PulmoInstrumentMechanics.solvePositiveDefinite(st.A,Float64Array.from(st.r,v=>-v));}catch{d=root.PulmoInstrumentMechanics.solvePositiveDefinite(K,Float64Array.from(st.r,v=>-v));}
   const descent=st.r.reduce((sum,v,i)=>sum+v*d[i],0);check(finite(descent)&&descent<0,"No descent direction");
   let accepted=false;for(let j=0;j<30;j++){const alpha=2**(-j),candidate=Float64Array.from(theta,(v,i)=>v+alpha*d[i]),c=evaluate(candidate,load);if(candidate.every(v=>finite(v)&&Math.abs(v)<=4)&&finite(c.energy)&&(c.energy<=st.energy+1e-4*alpha*descent||c.residual<=tol)){theta=candidate;accepted=true;break;}}
   check(accepted,"Elastica line search failed");totalIterations++;
  }
  check(evaluate(theta,load).residual<=tol,"Elastica continuation did not converge");
 }
 const final=evaluate(theta,1,true);
 // A positive-definite tangent is a local stability check, not global uniqueness.
 try{root.PulmoInstrumentMechanics.solvePositiveDefinite(final.A,new Float64Array(n));}catch{throw Error("Stationary branch failed local tangent stability check");}
 const ds=L/n,nodes=[{sM:0,xM:0,yM:0,angleRad:0}];let x=0,y=0,maxCurvature=0,bendingEnergy=0;
 for(let e=0;e<n;e++){const a=e?theta[e-1]:0,b=theta[e],mid=(a+b)/2,k=(b-a)/ds;check(Math.abs(b-a)<=.5,"Insufficient angle resolution; refine mesh");x+=ds*Math.cos(mid);y+=ds*Math.sin(mid);maxCurvature=Math.max(maxCurvature,Math.abs(k));bendingEnergy+=EI*k*k*ds/2;nodes.push({sM:(e+1)*ds,xM:x,yM:y,angleRad:b,elementCurvaturePerM:k,elementMomentNm:EI*k});}
 return {schema:"pulmo.planar-elastica/1",inputs:{...p},nodes,tipXM:x,tipYM:y,tipAngleRad:theta[n-1],maximumCurvaturePerM:maxCurvature,bendingEnergyJ:bendingEnergy,rootReactionXN:-Fx,rootReactionYN:-Fy,rootReactionMomentNm:-(M+x*Fy-y*Fx),scaledStationarityResidual:final.residual,residualTolerance:tol,iterations:totalIterations,localTangentPositiveDefinite:true,model:"PLANAR_INEXTENSIBLE_ELASTICA_DEAD_LOAD",contactSolved:false,selfContactSolved:false,materialCharacterized:false,clinicalValidated:false,hardwareCommand:false};
}
function fixture(){return {lengthM:.1,bendingRigidityNm2:.02,axialTipForceN:0,transverseTipForceN:0,tipMomentNm:.3,elements:32,parameterSource:"MANUFACTURED_BENCHMARK",sourceNote:"Pure-moment circular arc benchmark, not a measured medical instrument."};}
root.PulmoInstrumentElastica={solve,fixture};if(typeof module!=="undefined")module.exports=root.PulmoInstrumentElastica;
})(globalThis);