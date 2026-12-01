/* INT06D: prescribed centreline bending demand and independent elastica benchmark.
 * No inferred wall loads, patient-specific equilibrium, insertion or actuation.
 */
(function(root){"use strict";
const check=(v,m)=>{if(!v)throw Error(m);};
const finite=Number.isFinite;
const sub=(a,b)=>a.map((x,i)=>x-b[i]),dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0),norm=a=>Math.hypot(...a);
const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
function analyze(model,candidate,params){
 const {bendingRigidityNm2:EI,maximumCurvaturePerM:limit,parameterSource,sourceNote}=params||{};
 check(finite(EI)&&EI>=1e-10&&EI<=100&&finite(limit)&&limit>0&&limit<=1e5&&["ASSUMED","OPERATOR_REPORTED_MEASUREMENT"].includes(parameterSource)&&typeof sourceNote==="string"&&sourceNote.trim().length>=3&&sourceNote.length<=300,"Explicit mechanical properties and provenance required");
 check(model?.clinicalNavigationAllowed===false&&model.shaftClearanceVerified===false&&candidate?.status==="VOXEL_MODEL_CANDIDATE"&&candidate.clinicalNavigationAllowed===false&&candidate.shaftClearanceVerified===false&&candidate.actualLumenClearanceVerified===false,"Research passage candidate required");
 const path=candidate.path,edges=candidate.edges,required=candidate.requiredRadiusMM;
 check(Array.isArray(path)&&path.length>=2&&path.length<=100001&&Array.isArray(edges)&&edges.length===path.length-1&&finite(required)&&required>0,"Invalid candidate");
 const p=path.map(i=>{check(Number.isSafeInteger(i)&&i>=0&&i<model.nodes.length,"Invalid node");const q=model.nodes[i];check(Array.isArray(q)&&q.length===3&&q.every(finite)&&finite(model.nodeBounds[i])&&model.nodeBounds[i]>=required,"Invalid node or envelope bound");return q.map(x=>x/1000);});
 const ds=[];let min=Infinity;
 for(let i=0;i<edges.length;i++){
  const k=edges[i],e=model.edges[k];check(Number.isSafeInteger(k)&&e&&((e[0]===path[i]&&e[1]===path[i+1])||(e[1]===path[i]&&e[0]===path[i+1])),"Candidate edge mismatch");
  check(finite(model.edgeBounds[k])&&model.edgeBounds[k]>=required,"Envelope bound mismatch");
  min=Math.min(min,model.edgeBounds[k]);const l=norm(sub(p[i+1],p[i]));check(finite(l)&&l>0,"Zero length edge");ds.push(l);
 }
 const length=ds.reduce((s,x)=>s+x,0);check(Math.abs(length*1000-candidate.lengthMM)<=1e-6*Math.max(1,candidate.lengthMM)&&Math.abs(min-candidate.minimumBoundMM)<=1e-7,"Candidate summary mismatch");
 const rows=[];let energy=0,peak=0,peakRow=null,turnPeak=0,arc=0,exceed=0;
 for(let i=1;i<p.length-1;i++){
  arc+=ds[i-1];const a=sub(p[i],p[i-1]),b=sub(p[i+1],p[i]),angle=Math.atan2(norm(cross(a,b)),dot(a,b)),support=(ds[i-1]+ds[i])/2;
  const curvature=angle/support,moment=EI*curvature,localEnergy=.5*EI*curvature*curvature*support;
  check([curvature,moment,localEnergy].every(finite),"Nonfinite bending demand");
  const row=Object.freeze({nodeId:path[i],arcMM:arc*1000,turnDeg:angle*180/Math.PI,supportMM:support*1000,curvaturePerM:curvature,momentNm:moment,bendingEnergyJ:localEnergy,exceedsDeclaredCurvature:curvature>limit});
  rows.push(row);energy+=localEnergy;turnPeak=Math.max(turnPeak,row.turnDeg);if(curvature>limit)exceed++;if(!peakRow||curvature>peak){peak=curvature;peakRow=row;}
 }
 check(finite(energy)&&Math.abs(turnPeak-candidate.maximumDiscreteTurnDeg)<=1e-5,"Candidate turn summary mismatch");
 return Object.freeze({schema:"pulmo.prescribed-path-bending/1",model:"DISCRETE_TANGENT_ROTATION_OVER_DUAL_ARC_LENGTH",inputs:Object.freeze({...params}),lengthMM:length*1000,minimumVoxelBoundMM:min,peakCurvaturePerM:peak,peakMomentNm:EI*peak,energyJ:energy,exceedCount:exceed,peakNodeId:peakRow?.nodeId??null,rows:Object.freeze(rows),equilibriumSolved:false,contactSolved:false,shaftClearanceVerified:false,clinicalNavigationAllowed:false,hardwareCommand:false});
}
function benchmark(report,elements=24){
 check(report?.schema==="pulmo.prescribed-path-bending/1"&&report.equilibriumSolved===false&&report.contactSolved===false,"Prescribed path report required");
 const row=report.rows.find(r=>r.nodeId===report.peakNodeId);
 if(!row)return Object.freeze({status:"NO_INTERIOR_BEND"});
 const L=row.supportMM/1000,EI=report.inputs.bendingRigidityNm2,M=row.momentNm;
 if(L<.001||L>2||Math.abs(M)>10||Math.abs(M*L/EI)>3)return Object.freeze({status:"OUTSIDE_ELASTICA_BUDGET"});
 const solved=root.PulmoInstrumentElastica.solve({lengthM:L,bendingRigidityNm2:EI,axialTipForceN:0,transverseTipForceN:0,tipMomentNm:M,elements,parameterSource:"ASSUMED",sourceNote:"Equivalent planar pure-moment benchmark from prescribed path, not anatomical equilibrium."});
 const expected=M*L/EI;
 check(Math.abs(solved.tipAngleRad-expected)<1e-6&&Math.abs(solved.maximumCurvaturePerM-row.curvaturePerM)<=1e-5*Math.max(1,row.curvaturePerM),"Pure moment benchmark mismatch");
 return Object.freeze({status:"INDEPENDENT_PLANAR_BENCHMARK",nodeId:row.nodeId,expectedAngleRad:expected,solvedAngleRad:solved.tipAngleRad,solvedCurvaturePerM:solved.maximumCurvaturePerM,energyJ:solved.bendingEnergyJ,residual:solved.scaledStationarityResidual,contactSolved:false,patientAnatomy:false,clinicalNavigationAllowed:false,hardwareCommand:false});
}
root.PulmoHostedBiomechanics=Object.freeze({analyze,benchmark});if(typeof module!=="undefined")module.exports=root.PulmoHostedBiomechanics;
})(globalThis);
