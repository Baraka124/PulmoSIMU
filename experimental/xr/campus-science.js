/* Reference-only room console. All numeric results from existing source/solvers.
 * No patient data, hardware commands or clinical validation.
 */
(function(root){"use strict";
const finite=Number.isFinite,fmt=(v,n=3)=>finite(v)?v.toPrecision(n):"Unavailable";
function morphometry(segments,curves,mm,index=0){
 if(!Array.isArray(segments)||!segments.length||!finite(mm)||mm<=0)throw Error("Reference geometry unavailable");
 const i=((index%segments.length)+segments.length)%segments.length,s=segments[i],c=curves[s.id],length=c?.getLength();
 if(![length,s.r0,s.r1].every(v=>finite(v)&&v>0))throw Error("Reference dimensions unavailable");
 return {index:i,id:s.id,name:s.name,lengthMm:length*mm,proximalDiameterMm:2*s.r0*mm,distalDiameterMm:2*s.r1*mm,generation:s.gen,children:s.children.length,source:"SYNTHETIC_REFERENCE",clinicalValidated:false};
}
function physiology(s){
 if(s?.schema!=="pulmosimu.xr.reference-physics.v1"||!s.validation||s.validation.patientSpecific!==false||s.validation.clinicalValidated!==false||![s.tSeconds,s.pressurePa,s.flowM3PerS,s.volumeM3,s.conservationResidualM3PerS].every(finite))return null;
 return {timeS:s.tSeconds,pressurePa:s.pressurePa,flowLs:s.flowM3PerS*1000,volumeMl:s.volumeM3*1e6,residualLs:s.conservationResidualM3PerS*1000,source:"ASSUMED_R3_LINEAR_RC",clinicalValidated:false};
}
function benchmark(kind){
 let r,rows;
 if(kind==="linear"){r=root.PulmoInstrumentMechanics.solve({lengthM:.1,bendingRigidityNm2:.02,torsionalRigidityNm2:.03,tipForceN:.1,tipTorqueNm:.001,elements:12,parameterSource:"MANUFACTURED_BENCHMARK",sourceNote:"Manufactured mathematical fixture only"});rows=[["Tip deflection",fmt(r.computed.tipDeflectionM*1000,6)+" mm"],["Tip twist",fmt(r.computed.tipTwistRad,5)+" rad"],["Displacement error",fmt(r.absoluteErrors.tipDeflectionM)+" m"]];}
 else if(kind==="normal"){const m=root.PulmoInstrumentContact;r=m.solve(m.fixture());rows=[["Tip deflection",fmt(r.tipDeflectionM*1000,5)+" mm"],["Wall reaction",fmt(r.wallReactionN,5)+" N"],["Active nodes",String(r.activeNodes)]];}
 else if(kind==="friction"){const m=root.PulmoInstrumentFriction;r=m.solve(m.fixture());rows=[["Peak drive",fmt(Math.max(...r.steps.map(s=>Math.abs(s.driveForceN))),5)+" N"],["Dissipation",fmt(r.totalDissipationJ*1e6,5)+" µJ"],["History steps",String(r.steps.length)]];}
 else if(kind==="elastica"){const m=root.PulmoInstrumentElastica;r=m.solve(m.fixture());rows=[["Tip rotation",fmt(r.tipAngleRad*180/Math.PI,5)+"°"],["Tip x",fmt(r.tipXM*1000,5)+" mm"],["Tip y",fmt(r.tipYM*1000,5)+" mm"]];}
 else if(kind==="channel"){const m=root.PulmoCurvedChannel;r=m.solve(m.fixture());rows=[["Nominal clearance",fmt(r.minSampledClearanceM*1000,5)+" mm"],["Contact nodes",String(r.activeNodes)],["Scaled residual",fmt(r.scaledStationarityResidual)]];}
 else throw Error("Unknown benchmark");
 if(r.clinicalValidated!==false||r.hardwareCommand!==false)throw Error("Unexpected evidence classification");
 return {kind,source:"MANUFACTURED_BENCHMARK",rows,result:r,clinicalValidated:false,hardwareCommand:false};
}
function page(zone){return ["anatomy","physiology","engineering","intervention","hub"].includes(zone)?"campus-"+zone+"-science":null;}
function permitted(zone,action){const allowed={anatomy:["morph-prev","morph-next"],physiology:["physics-reset"],engineering:["bench-linear","bench-normal","bench-friction","bench-elastica","bench-channel"],intervention:["procedure"],hub:[]};return !!allowed[zone]?.includes(action);}
function transferYaw(forward,id){if(!Array.isArray(forward)||forward.length!==3||!forward.every(finite)||Math.hypot(forward[0],forward[2])<.001)throw Error("Heading unavailable");const current=Math.atan2(-forward[0],-forward[2]),desired=["intervention","engineering"].includes(id)?Math.PI:0;return Math.atan2(Math.sin(current-desired),Math.cos(current-desired));}
root.PulmoCampusScience={morphometry,physiology,benchmark,page,permitted,transferYaw};if(typeof module!=="undefined")module.exports=root.PulmoCampusScience;
})(globalThis);