/* Quasistatic axial rod with fixed normal loads and Jenkins spring-sliders.
 * SI units; no tissue constitutive law, two-way contact or device actuation.
 */
(function(root){"use strict";
const check=(v,m)=>{if(!v)throw Error(m);},finite=Number.isFinite,clip=(v,c)=>Math.max(-c,Math.min(c,v));
function solveCore(p,nr,L,n){
 const {axialRigidityN:EA,tangentialStiffnessNPerM2:kt,frictionCoefficient:mu,historyM:history,parameterSource,sourceNote}=p||{};
 check([EA,kt,mu].every(finite)&&EA>=.001&&EA<=1e8&&kt>0&&kt<=1e9&&mu>=0&&mu<=2,"Invalid axial/friction parameters");
 check(["ASSUMED","OPERATOR_REPORTED_MEASUREMENT","MANUFACTURED_BENCHMARK"].includes(parameterSource)&&typeof sourceNote==="string"&&sourceNote.trim().length>=3&&sourceNote.length<=300,"Explicit friction provenance required");
 const dx=L/n,k=EA/dx;
 check(Array.isArray(history)&&history.length>=2&&history.length<=201&&history[0]===0&&history.every(v=>finite(v)&&Math.abs(v)<=.05*L),"History must start at zero; max 201 steps within 5% free length");
 const nodes=nr.nodes.slice(1),caps=nodes.map(v=>mu*Math.abs(v.wallReactionN)),ks=nodes.map((v,i)=>caps[i]>0?kt*dx*(i===n-1?.5:1):0);
 let slip=new Float64Array(n),u=new Float64Array(n),totalDissipation=0;
 const K=Array.from({length:n},()=>new Float64Array(n));
 for(let e=0;e<n;e++){const ids=[e-1,e];for(let i=0;i<2;i++)for(let j=0;j<2;j++)if(ids[i]>=0&&ids[j]>=0)K[ids[i]][ids[j]]+=(i===j?1:-1)*k;}
 function state(x,base,jac=false){
  const r=new Float64Array(n),A=jac?K.map(row=>Float64Array.from(row)):null,q=new Float64Array(n);let potential=0;
  for(let i=0;i<n;i++){let v=0;for(let j=0;j<n;j++)v+=K[i][j]*x[j];const b=i===0?k*base:0;r[i]=v-b;potential+=.5*x[i]*v-b*x[i];
   if(ks[i]>0){const trial=ks[i]*(x[i]-slip[i]);q[i]=clip(trial,caps[i]);r[i]+=q[i];const e=Math.abs(x[i]-slip[i]),limit=caps[i]/ks[i];
    potential+=e<=limit?.5*ks[i]*e*e:caps[i]*(e-.5*limit);if(jac&&Math.abs(trial)<caps[i])A[i][i]+=ks[i];}
  }
  return {r,A,q,potential,residualN:Math.max(...Array.from(r,Math.abs))};
 }
 const steps=[];
 for(const [index,base] of history.entries()){
  const prior=index?history[index-1]:0;u=Float64Array.from(u,v=>v+base-prior);
  const tolerance=1e-9+1e-7*Math.max(1,...caps);
  let st,iterations=0;
  for(;iterations<60;iterations++){
   st=state(u,base,true);if(st.residualN<=tolerance)break;
   const d=root.PulmoInstrumentMechanics.solvePositiveDefinite(st.A,Float64Array.from(st.r,v=>-v));
   const descent=st.r.reduce((sum,v,i)=>sum+v*d[i],0);check(descent<0&&finite(descent),"Friction Newton direction failed");
   let accepted=false;for(let j=0;j<24;j++){const alpha=2**(-j),candidate=Float64Array.from(u,(v,i)=>v+alpha*d[i]),c=state(candidate,base);
    if(finite(c.potential)&&(c.potential<=st.potential+1e-4*alpha*descent||c.residualN<=tolerance)){u=candidate;accepted=true;break;}}
   check(accepted,"Friction line search failed");
  }
  st=state(u,base);check(st.residualN<=tolerance,"Friction equilibrium did not converge");
  let dissipation=0,maxStrain=0,sliding=0,sticking=0;
  const profile=nodes.map((v,i)=>{
   const old=slip[i],next=ks[i]>0?u[i]-st.q[i]/ks[i]:u[i],increment=next-old;
   if(ks[i]>0){dissipation+=caps[i]*Math.abs(increment);if(Math.abs(increment)>1e-12)sliding++;else sticking++;}
   slip[i]=next;const strain=(u[i]-(i?u[i-1]:base))/dx;maxStrain=Math.max(maxStrain,Math.abs(strain));
   return {xM:v.xM,axialDisplacementM:u[i],normalReactionMagnitudeN:Math.abs(v.wallReactionN),frictionLimitN:caps[i],tangentialReactionN:-st.q[i],slipM:ks[i]>0?next:null,axialStrain:strain};
  });
  check(maxStrain<=.02,"Axial strain outside linear regime");totalDissipation+=dissipation;
  const drive=k*(base-u[0]),wall=-st.q.reduce((s,v)=>s+v,0);
  check(Math.abs(drive+wall)<=n*tolerance,"Global axial equilibrium failed");
  steps.push({index,baseDisplacementM:base,tipDisplacementM:u[n-1],driveForceN:drive,wallTangentialReactionN:wall,slidingNodes:sliding,stickingNodes:sticking,maxAbsStrain:maxStrain,incrementalDissipationJ:dissipation,cumulativeDissipationJ:totalDissipation,equilibriumResidualN:st.residualN,iterations,profile});
 }
 return {schema:"pulmo.instrument-friction-bench/1",inputs:{...p},normalResult:nr,steps,totalDissipationJ:totalDissipation,model:"AXIAL_ROD_FIXED_NORMAL_REACTIONS_JENKINS_COULOMB",coupling:"ONE_WAY_FIXED_NORMAL",largeDeformationSolved:false,tissueModel:false,clinicalValidated:false,calibrationVerified:false,hardwareCommand:false};
}
function solve(p){const normal=p?.normal;const nr=root.PulmoInstrumentContact.solve(normal);return solveCore(p,nr,normal.lengthM,normal.elements);}
function solveFixedNormal(p,profile){
 const L=profile?.lengthM,n=profile?.elements,loads=profile?.normalLoadsN;
 check(profile?.schema==="pulmo.fixed-normal-profile/1"&&profile.source==="LOCAL_CIRCULAR_CHANNEL_SURROGATE"&&profile.anatomicalContactSolved===false&&profile.clinicalNavigationAllowed===false&&finite(L)&&L>=.001&&L<=2&&Number.isSafeInteger(n)&&n>=8&&n<=32&&Array.isArray(loads)&&loads.length===n+1&&loads[0]===0&&loads.every(x=>finite(x)&&x>=0),"Invalid fixed normal profile");
 const nr={schema:profile.schema,source:profile.source,nodes:loads.map((v,i)=>({xM:i*L/n,wallReactionN:v})),clinicalValidated:false};
 return solveCore(p,nr,L,n);
}
function fixture(){return {normal:root.PulmoInstrumentContact.fixture(),axialRigidityN:20,tangentialStiffnessNPerM2:50000,frictionCoefficient:.25,historyM:[0,.0005,.001,.0015,.002,.0015,.001,.0005,0,-.0005,-.001,0],parameterSource:"MANUFACTURED_BENCHMARK",sourceNote:"Manufactured axial friction fixture, not measured instrument or airway."};}
root.PulmoInstrumentFriction={solve,solveFixedNormal,fixture};if(typeof module!=="undefined")module.exports=root.PulmoInstrumentFriction;
})(globalThis);