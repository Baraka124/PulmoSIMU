/* Quasistatic planar small-deflection beam with bilateral unilateral
 * elastic stops. Nodal quadrature of a distributed normal foundation.
 * SI units. No tangential friction, tissue constitutive law or device actuation.
 */
(function(root){"use strict";
const check=(v,m)=>{if(!v)throw Error(m);},finite=Number.isFinite;
function solve(p){
 const {lengthM:L,bendingRigidityNm2:EI,tipForceN:F,gapM:g,wallStiffnessNPerM2:k,wallStartFraction:s,elements:n,parameterSource,sourceNote}=p||{};
 check([L,EI,F,g,k,s].every(finite)&&L>=.001&&L<=2&&EI>=1e-10&&EI<=100&&Math.abs(F)<=100&&g>=0&&g<=.05*L&&k>=0&&k<=1e8&&s>=0&&s<=1&&Number.isInteger(n)&&n>=2&&n<=32,"Invalid input or budget");
 check(["ASSUMED","OPERATOR_REPORTED_MEASUREMENT","MANUFACTURED_BENCHMARK"].includes(parameterSource)&&typeof sourceNote==="string"&&sourceNote.trim().length>=3&&sourceNote.length<=300,"Explicit provenance required");
 // Conservative validity screen, even if the stops would limit free deflection.
 check(Math.abs(F*L**2/(3*EI))<=.05&&Math.abs(F*L**2/(2*EI))<=.1,"Free beam exceeds linear model regime");
 const h=1/n,N=2*n,B=EI/L**2;
 const K=Array.from({length:N},()=>new Float64Array(N)),b=new Float64Array(N);
 const eK=[[12,6*h,-12,6*h],[6*h,4*h*h,-6*h,2*h*h],[-12,-6*h,12,-6*h],[6*h,2*h*h,-6*h,4*h*h]];
 for(let e=0;e<n;e++){const ids=[2*e-2,2*e-1,2*e,2*e+1];for(let i=0;i<4;i++)for(let j=0;j<4;j++)if(ids[i]>=0&&ids[j]>=0)K[ids[i]][ids[j]]+=B*eK[i][j]/h**3;}
 b[N-2]=F;
 const stops=Array.from({length:n},(_,i)=>{const x=(i+1)/n;return {index:2*i,xM:x*L,kNPerM:x+1e-12>=s?k*L*h*(i===n-1?.5:1):0};});
 function state(u,jac=false){
  const r=new Float64Array(N),A=jac?K.map(row=>Float64Array.from(row)):null,forces=[];
  let energy=0;
  for(let i=0;i<N;i++){let v=0;for(let j=0;j<N;j++)v+=K[i][j]*u[j];r[i]=v-b[i];energy+=.5*u[i]*v-b[i]*u[i];}
  for(const stop of stops){const i=stop.index,y=u[i]*L,penetration=Math.max(0,Math.abs(y)-g),force=stop.kNPerM*penetration*Math.sign(y);
   r[i]+=force;energy+=.5*stop.kNPerM*penetration**2/L;
   if(jac&&penetration>0)A[i][i]+=stop.kNPerM*L;
   forces.push({...stop,deflectionM:y,compressionM:penetration,wallReactionN:-force});}
  return {r,A,forces,energy,residualN:Math.max(...Array.from(r,Math.abs))};
 }
 let u=new Float64Array(N),st,iterations=0;
 const tolerance=1e-9+1e-7*Math.abs(F);
 for(;iterations<60;iterations++){
  st=state(u,true);if(st.residualN<=tolerance)break;
  const d=root.PulmoInstrumentMechanics.solvePositiveDefinite(st.A,Float64Array.from(st.r,v=>-v));
  const descent=st.r.reduce((sum,v,i)=>sum+v*d[i],0);
  check(descent<0&&finite(descent),"Contact Newton direction failed");
  let accepted=false;
  for(let j=0;j<24;j++){const alpha=2**(-j),candidate=Float64Array.from(u,(v,i)=>v+alpha*d[i]),c=state(candidate);
   if(finite(c.energy)&&(c.energy<=st.energy+1e-4*alpha*descent||c.residualN<tolerance)){u=candidate;accepted=true;break;}}
  check(accepted,"Contact line search failed");
 }
 st=state(u);check(st.residualN<=tolerance,"Contact solver did not converge");
 const nodes=[{xM:0,deflectionM:0,slopeRad:0,wallReactionN:0,compressionM:0}];
 for(let i=0;i<n;i++){const q=st.forces[i];nodes.push({xM:q.xM,deflectionM:q.deflectionM,slopeRad:u[2*i+1],wallReactionN:q.wallReactionN,compressionM:q.kNPerM>0?q.compressionM:0});}
 check(nodes.every(v=>Math.abs(v.deflectionM)<=.05*L&&Math.abs(v.slopeRad)<=.1),"Solution outside linear regime");
 const sum=nodes.reduce((a,v)=>a+v.wallReactionN,0),moment=nodes.reduce((a,v)=>a+v.wallReactionN*v.xM,0);
 return {schema:"pulmo.instrument-normal-contact/1",inputs:{...p},nodes,tipDeflectionM:nodes.at(-1).deflectionM,freeTipDeflectionM:F*L**3/(3*EI),wallReactionN:sum,rootReactionN:-F-sum,rootReactionMomentNm:-F*L-moment,
  activeNodes:nodes.filter(v=>v.compressionM>0).length,maximumCompressionM:Math.max(...nodes.map(v=>v.compressionM)),iterations,equilibriumResidualN:st.residualN,residualToleranceN:tolerance,
  model:"PLANAR_LINEAR_BEAM_NORMAL_ELASTIC_STOPS",frictionSolved:false,tissueModel:false,clinicalValidated:false,calibrationVerified:false,hardwareCommand:false};
}
function fixture(){return {lengthM:.1,bendingRigidityNm2:.02,tipForceN:.1,gapM:.0005,wallStiffnessNPerM2:10000,wallStartFraction:.4,elements:16,parameterSource:"MANUFACTURED_BENCHMARK",sourceNote:"Mathematical beam and elastic stops, not airway or instrument measurements."};}
root.PulmoInstrumentContact={solve,fixture};if(typeof module!=="undefined")module.exports=root.PulmoInstrumentContact;
})(globalThis);