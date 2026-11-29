/* Linear Euler-Bernoulli beam + Saint-Venant torsion, SI units.
 * Straight homogeneous effective beam, clamped-free, static end loads.
 * No contact, friction, large rotations, tendon actuation or tissue coupling.
 */
(function(root){"use strict";
const finite=Number.isFinite;
function check(ok,msg){if(!ok)throw Error(msg);}
function solveLinear(A,b){
 const n=b.length,L=Array.from({length:n},()=>new Float64Array(n)),y=new Float64Array(n),x=new Float64Array(n);
 for(let i=0;i<n;i++)for(let j=0;j<=i;j++){let s=A[i][j];for(let k=0;k<j;k++)s-=L[i][k]*L[j][k];if(i===j){check(s>0&&finite(s),"Non-positive stiffness");L[i][j]=Math.sqrt(s);}else L[i][j]=s/L[j][j];}
 for(let i=0;i<n;i++){let s=b[i];for(let j=0;j<i;j++)s-=L[i][j]*y[j];y[i]=s/L[i][i];}
 for(let i=n-1;i>=0;i--){let s=y[i];for(let j=i+1;j<n;j++)s-=L[j][i]*x[j];x[i]=s/L[i][i];}
 check(Array.from(x).every(finite),"Nonfinite solution");return x;
}
function solve(p){
 const {lengthM:L,bendingRigidityNm2:EI,torsionalRigidityNm2:GJ,tipForceN:F,tipTorqueNm:T,elements:n,parameterSource,sourceNote}=p||{};
 check([L,EI,GJ,F,T].every(finite)&&L>=.001&&L<=2&&EI>=1e-10&&EI<=100&&GJ>=1e-10&&GJ<=100&&Math.abs(F)<=100&&Math.abs(T)<=10&&Number.isInteger(n)&&n>=2&&n<=32,"Invalid input or numerical budget");
 check(["ASSUMED","OPERATOR_REPORTED_MEASUREMENT","MANUFACTURED_BENCHMARK"].includes(parameterSource)&&typeof sourceNote==="string"&&sourceNote.trim().length>=3&&sourceNote.length<=300,"Explicit parameter provenance required");
 // Preflight small-displacement and small-rotation validity based on closed-form values.
 const exact={tipDeflectionM:F*L**3/(3*EI),tipSlopeRad:F*L**2/(2*EI),tipTwistRad:T*L/GJ};
 check(Math.abs(exact.tipDeflectionM)/L<=.05&&Math.abs(exact.tipSlopeRad)<=.1&&Math.abs(exact.tipTwistRad)<=.1,"Outside linear small-displacement/rotation regime");
 // Dimensionless coordinate x/L; generalized DOFs displacement/L, slope.
 // Matrix uses nondimensional element length to improve conditioning.
 const h=1/n,N=2*n,K=Array.from({length:N},()=>new Float64Array(N)),b=new Float64Array(N);
 const k=[[12,6*h,-12,6*h],[6*h,4*h*h,-6*h,2*h*h],[-12,-6*h,12,-6*h],[6*h,2*h*h,-6*h,4*h*h]];
 for(let e=0;e<n;e++){const ids=[2*e-2,2*e-1,2*e,2*e+1];for(let i=0;i<4;i++)for(let j=0;j<4;j++)if(ids[i]>=0&&ids[j]>=0)K[ids[i]][ids[j]]+=k[i][j]/h**3;}
 b[N-2]=F*L**2/EI;const d=solveLinear(K,b);
 const H=Array.from({length:n},()=>new Float64Array(n)),q=new Float64Array(n);
 for(let e=0;e<n;e++){const ids=[e-1,e];for(let i=0;i<2;i++)for(let j=0;j<2;j++)if(ids[i]>=0&&ids[j]>=0)H[ids[i]][ids[j]]+=(i===j?1:-1)/h;}
 q[n-1]=T*L/GJ;const twist=solveLinear(H,q);
 const nodes=[{xM:0,displacementM:0,slopeRad:0,twistRad:0}];
 for(let i=1;i<=n;i++)nodes.push({xM:i*h*L,displacementM:d[2*i-2]*L,slopeRad:d[2*i-1],twistRad:twist[i-1]});
 const tip=nodes.at(-1),computed={tipDeflectionM:tip.displacementM,tipSlopeRad:tip.slopeRad,tipTwistRad:tip.twistRad};
 const errors=Object.fromEntries(Object.keys(exact).map(k=>[k,Math.abs(computed[k]-exact[k])]));
 check(Object.keys(exact).every(k=>errors[k]<=1e-9+Math.abs(exact[k])*1e-6),"Analytical verification mismatch");
 return {schema:"pulmo.instrument-linear-bench/1",inputs:{...p},computed,analytical:exact,absoluteErrors:errors,nodes,
 rootReactionForceN:-F,rootReactionMomentNm:-F*L,rootReactionTorqueNm:-T,verification:"ANALYTICAL_BENCHMARK_AGREEMENT",
 patientSpecific:false,clinicalValidated:false,contactSolved:false,calibrationVerified:false,hardwareCommand:false};
}
root.PulmoInstrumentMechanics={solve,solvePositiveDefinite:solveLinear};if(typeof module!=="undefined")module.exports=root.PulmoInstrumentMechanics;
})(globalThis);
