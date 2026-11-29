/* Planar inextensible rod in an ideal circular channel with compliant normal
 * foundation. Actual geometry determines the contact direction at each node.
 * No anatomical tissue, friction, self-contact, axial insertion or 3D torsion.
 */
(function(root){"use strict";
const finite=Number.isFinite,check=(v,m)=>{if(!v)throw Error(m);};
function solve(p){
 const {lengthM:L,bendingRigidityNm2:EI,channelRadiusM:R,halfWidthM:w,instrumentRadiusM:r,wallStiffnessNPerM2:k,tipMomentNm:M,transverseTipForceN:F,elements:n,parameterSource,sourceNote}=p||{};
 check([L,EI,R,w,r,k,M,F].every(finite)&&L>=.001&&L<=2&&EI>=1e-10&&EI<=100&&R>=L/2.5&&R<=100*L&&r>0&&w>r&&w<R*.3&&k>=0&&k<=1e8&&Number.isInteger(n)&&n>=8&&n<=32,"Invalid geometry, parameters or budget");
 check(Math.abs(M*L/EI)<=3&&Math.abs(F*L*L/EI)<=10&&k*L**4/EI<=5000,"Outside dimensionless load/stiffness budget");
 check(["ASSUMED","OPERATOR_REPORTED_MEASUREMENT","MANUFACTURED_BENCHMARK"].includes(parameterSource)&&typeof sourceNote==="string"&&sourceNote.trim().length>=3&&sourceNote.length<=300,"Explicit provenance required");
 const h=1/n,C=R/L,g=(w-r)/L,beta=k*L**4/EI,m=M*L/EI,f=F*L**2/EI;
 const K=Array.from({length:n},()=>new Float64Array(n));
 for(let e=0;e<n;e++){const ids=[e-1,e];for(let i=0;i<2;i++)for(let j=0;j<2;j++)if(ids[i]>=0&&ids[j]>=0)K[ids[i]][ids[j]]+=(i===j?1:-1)/h;}
 function evaluate(t,scale=1){
  const grad=new Float64Array(n),xs=[],ys=[],cs=[],ss=[],qx=[],qy=[],rows=[];let x=0,y=0,energy=0,be=0,ce=0;
  for(let e=0;e<n;e++){
   const a=e?t[e-1]:0,b=t[e],d=b-a,mid=(a+b)/2,c=Math.cos(mid),s=Math.sin(mid);
   x+=h*c;y+=h*s;xs.push(x);ys.push(y);cs.push(c);ss.push(s);
   const bend=d*d/(2*h);energy+=bend;be+=bend;grad[e]+=d/h;if(e)grad[e-1]-=d/h;
   const rho=Math.hypot(x,y-C);check(rho>1e-7,"Channel radial direction singular");
   const offset=rho-C,compression=Math.max(0,Math.abs(offset)-g),weight=h*(e===n-1?.5:1),q=scale*beta*weight*compression*Math.sign(offset);
   const ux=x/rho,uy=(y-C)/rho,penalty=scale*beta*weight*compression**2/2;
   energy+=penalty;ce+=penalty;qx.push(q*ux);qy.push(q*uy);
   rows.push({sM:(e+1)*h*L,xM:x*L,yM:y*L,angleRad:b,clearanceM:(g-Math.abs(offset))*L,compressionM:k>0?compression*L:0,wallReactionXN:-qx[e]*EI/L**2,wallReactionYN:-qy[e]*EI/L**2});
  }
  energy-=scale*(f*y+m*t[n-1]);grad[n-1]-=scale*m;
  let sx=0,sy=-scale*f;
  for(let e=n-1;e>=0;e--){sx+=qx[e];sy+=qy[e];const v=h*(-ss[e]*sx+cs[e]*sy)/2;grad[e]+=v;if(e)grad[e-1]+=v;}
  return {energy,grad,rows,bendingEnergyJ:be*EI/L,contactEnergyJ:ce*EI/L,residual:Math.max(...Array.from(grad,Math.abs))};
 }
 function tangent(t,scale){const A=Array.from({length:n},()=>new Float64Array(n)),eps=1e-5;for(let j=0;j<n;j++){const a=Float64Array.from(t),b=Float64Array.from(t);a[j]+=eps;b[j]-=eps;const ga=evaluate(a,scale).grad,gb=evaluate(b,scale).grad;for(let i=0;i<n;i++)A[i][j]=(ga[i]-gb[i])/(2*eps);}for(let i=0;i<n;i++)for(let j=0;j<i;j++)A[i][j]=A[j][i]=(A[i][j]+A[j][i])/2;return A;}
 let theta=new Float64Array(n),iterations=0;
 const tol=2e-8*(1+Math.abs(m)+Math.abs(f)),steps=24;
 for(let j=1;j<=steps;j++){const scale=j/steps;for(let i=0;i<80;i++){
  const st=evaluate(theta,scale);if(st.residual<=tol)break;
  let d;try{d=root.PulmoInstrumentMechanics.solvePositiveDefinite(tangent(theta,scale),Float64Array.from(st.grad,v=>-v));}catch{d=root.PulmoInstrumentMechanics.solvePositiveDefinite(K,Float64Array.from(st.grad,v=>-v));}
  const slope=st.grad.reduce((s,v,i)=>s+v*d[i],0);check(slope<0&&finite(slope),"No descent direction");let accepted=false;
  for(let b=0;b<32;b++){const alpha=2**(-b),candidate=Float64Array.from(theta,(v,i)=>v+alpha*d[i]);if(!candidate.every(v=>finite(v)&&Math.abs(v)<=3))continue;let q;try{q=evaluate(candidate,scale);}catch{continue;}if(q.energy<=st.energy+1e-4*alpha*slope||q.residual<=tol){theta=candidate;accepted=true;break;}}
  check(accepted,"Contact continuation line search failed");iterations++;
 }check(evaluate(theta,scale).residual<=tol,"Contact continuation failed to converge");}
 const st=evaluate(theta),nodes=[{sM:0,xM:0,yM:0,angleRad:0,clearanceM:w-r,compressionM:0,wallReactionXN:0,wallReactionYN:0},...st.rows];
 try{root.PulmoInstrumentMechanics.solvePositiveDefinite(tangent(theta,1),new Float64Array(n));}catch{throw Error("Local numerical tangent is not positive definite");}
 check(nodes.every((v,i)=>!i||Math.abs(v.angleRad-nodes[i-1].angleRad)<=.5),"Insufficient angle resolution");
 // Independently sample chords for envelope clearance; nodal force quadrature is not exact contact.
 let sampledMin=Infinity;
 for(let i=1;i<nodes.length;i++){const a=nodes[i-1],b=nodes[i];for(let j=0;j<=8;j++){const t=j/8,x=a.xM+(b.xM-a.xM)*t,y=a.yM+(b.yM-a.yM)*t;sampledMin=Math.min(sampledMin,w-r-Math.abs(Math.hypot(x,y-R)-R));}}
 const tip=nodes.at(-1),wx=nodes.reduce((s,v)=>s+v.wallReactionXN,0),wy=nodes.reduce((s,v)=>s+v.wallReactionYN,0),wm=nodes.reduce((s,v)=>s+v.xM*v.wallReactionYN-v.yM*v.wallReactionXN,0);
 return {schema:"pulmo.curved-channel-contact/1",inputs:{...p},nodes,tipXM:tip.xM,tipYM:tip.yM,tipAngleRad:tip.angleRad,wallReactionXN:wx,wallReactionYN:wy,rootReactionXN:-wx,rootReactionYN:-F-wy,rootReactionMomentNm:-M-tip.xM*F-wm,activeNodes:nodes.filter(v=>v.compressionM>0).length,minSampledClearanceM:sampledMin,maximumNodalCompressionM:Math.max(...nodes.map(v=>v.compressionM)),bendingEnergyJ:st.bendingEnergyJ,contactEnergyJ:st.contactEnergyJ,scaledStationarityResidual:st.residual,residualTolerance:tol,iterations,model:"PLANAR_ELASTICA_CIRCULAR_CHANNEL_COMPLIANT_NORMAL_CONTACT",localTangentPositiveDefinite:true,frictionSolved:false,patientAnatomy:false,clinicalValidated:false,calibrationVerified:false,hardwareCommand:false};
}
function fixture(){return {lengthM:.1,bendingRigidityNm2:.02,channelRadiusM:.08,halfWidthM:.006,instrumentRadiusM:.002,wallStiffnessNPerM2:20000,tipMomentNm:.12,transverseTipForceN:0,elements:24,parameterSource:"MANUFACTURED_BENCHMARK",sourceNote:"Ideal curved channel and elastic foundation; not a measured airway."};}
root.PulmoCurvedChannel={solve,fixture};if(typeof module!=="undefined")module.exports=root.PulmoCurvedChannel;
})(globalThis);