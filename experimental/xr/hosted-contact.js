/* INT06E: source-linked equivalent circular channel experiment.
 * This is a local planar surrogate, not reconstructed airway wall contact.
 */
(function(root){"use strict";
const check=(v,m)=>{if(!v)throw Error(m);};
function solve(model,candidate,bending,params){
 const {nodeIndex,diameterMM,wallStiffnessNPerM2,tipMomentNm,transverseTipForceN,frictionCoefficient,elements=24,parameterSource,sourceNote}=params||{};
 check(Number.isSafeInteger(nodeIndex)&&nodeIndex>0&&nodeIndex<candidate?.path?.length-1&&Number.isFinite(diameterMM)&&diameterMM>0&&diameterMM/2<=candidate.requiredRadiusMM&&Number.isFinite(frictionCoefficient)&&frictionCoefficient>=0&&frictionCoefficient<=2,"Explicit local station and envelope parameters required");
 check(["ASSUMED","OPERATOR_REPORTED_MEASUREMENT"].includes(parameterSource)&&typeof sourceNote==="string"&&sourceNote.trim().length>=3&&sourceNote.length<=300,"Explicit contact parameter provenance required");
 // Recompute the prescribed-path report rather than trusting a stale peak.
 const verified=root.PulmoHostedBiomechanics.analyze(model,candidate,bending.inputs);
 check(verified.schema===bending.schema&&Math.abs(verified.energyJ-bending.energyJ)<=1e-10,"Bending report changed");
 const row=verified.rows[nodeIndex-1],left=model.edgeBounds[candidate.edges[nodeIndex-1]],right=model.edgeBounds[candidate.edges[nodeIndex]];
 check(row.nodeId===candidate.path[nodeIndex]&&row.curvaturePerM>0,"A nonzero local bend is required");
 const L=row.supportMM/1000,R=1/row.curvaturePerM,w=Math.min(left,right)/1000,r=diameterMM/2000;
 check(w>r,"Conservative local bound does not leave a positive gap");
 const inputs={lengthM:L,bendingRigidityNm2:verified.inputs.bendingRigidityNm2,channelRadiusM:R,halfWidthM:w,instrumentRadiusM:r,wallStiffnessNPerM2,tipMomentNm,transverseTipForceN,elements,parameterSource,sourceNote};
 // Existing solver enforces channel geometry, load budget and stationarity.
 const result=root.PulmoCurvedChannel.solve(inputs);
 check(result.model==="PLANAR_ELASTICA_CIRCULAR_CHANNEL_COMPLIANT_NORMAL_CONTACT"&&result.localTangentPositiveDefinite===true&&result.scaledStationarityResidual<=result.residualTolerance,"Local solver equilibrium not established");
 const rows=result.nodes.map(n=>{const normal=Math.hypot(n.wallReactionXN,n.wallReactionYN);return Object.freeze({...n,normalReactionMagnitudeN:normal,coulombCapacityN:frictionCoefficient*normal});});
 const sum=rows.reduce((s,n)=>s+n.normalReactionMagnitudeN,0),cap=rows.reduce((s,n)=>s+n.coulombCapacityN,0);
 check(Number.isFinite(sum)&&Number.isFinite(cap),"Nonfinite reaction summary");
 return Object.freeze({schema:"pulmo.local-channel-surrogate/1",model:"IDEAL_PLANAR_CIRCULAR_CHANNEL_FROM_DISCRETE_PATH",nodeIndex,nodeId:row.nodeId,sourceArcMM:row.arcMM,localSupportMM:row.supportMM,channelRadiusMM:R*1000,channelHalfWidthMM:w*1000,instrumentDiameterMM:diameterMM,inputs:Object.freeze(inputs),frictionCoefficient,normalReactionSumN:sum,coulombCapacitySumN:cap,activeNodes:result.activeNodes,minimumSampledGapMM:result.minSampledClearanceM*1000,maximumCompressionMM:result.maximumNodalCompressionM*1000,bendingEnergyJ:result.bendingEnergyJ,contactEnergyJ:result.contactEnergyJ,residual:result.scaledStationarityResidual,residualTolerance:result.residualTolerance,rows:Object.freeze(rows),localSurrogateEquilibriumSolved:true,anatomicalContactSolved:false,frictionSolved:false,shaftClearanceVerified:false,clinicalNavigationAllowed:false,hardwareCommand:false});
}
function friction(report,params){
 check(report?.schema==="pulmo.local-channel-surrogate/1"&&report.localSurrogateEquilibriumSolved===true&&report.anatomicalContactSolved===false&&report.clinicalNavigationAllowed===false,"Solved local surrogate required");
 const {axialRigidityN,tangentialStiffnessNPerM2,historyMM,parameterSource,sourceNote}=params||{};
 check(Array.isArray(historyMM)&&historyMM.length>=2&&historyMM.length<=201&&historyMM.every(Number.isFinite),"Explicit displacement history required");
 const profile={schema:"pulmo.fixed-normal-profile/1",source:"LOCAL_CIRCULAR_CHANNEL_SURROGATE",lengthM:report.inputs.lengthM,elements:report.inputs.elements,normalLoadsN:report.rows.map(r=>r.normalReactionMagnitudeN),anatomicalContactSolved:false,clinicalNavigationAllowed:false};
 const result=root.PulmoInstrumentFriction.solveFixedNormal({axialRigidityN,tangentialStiffnessNPerM2,frictionCoefficient:report.frictionCoefficient,historyM:historyMM.map(v=>v/1000),parameterSource,sourceNote},profile);
 check(result.coupling==="ONE_WAY_FIXED_NORMAL"&&result.steps.every(s=>Number.isFinite(s.driveForceN)&&s.incrementalDissipationJ>=0),"Invalid fixed-normal result");
 return Object.freeze({schema:"pulmo.local-channel-friction/1",sourceNodeId:report.nodeId,model:result.model,coupling:result.coupling,steps:result.steps,totalDissipationJ:result.totalDissipationJ,peakAbsoluteDriveForceN:Math.max(...result.steps.map(s=>Math.abs(s.driveForceN))),peakResidualN:Math.max(...result.steps.map(s=>s.equilibriumResidualN)),anatomicalContactSolved:false,twoWayCouplingSolved:false,clinicalNavigationAllowed:false,hardwareCommand:false});
}
root.PulmoHostedContact=Object.freeze({solve,friction});if(typeof module!=="undefined")module.exports=root.PulmoHostedContact;
})(globalThis);
