/* INT06G: independent metric rod research display and deterministic replay.
 * No GLB overlay, physical instrument animation or clinical navigation.
 */
(function(root){"use strict";
const check=(v,m)=>{if(!v)throw Error(m);};
const names=Object.freeze(["anatomy-receipt.json","geometry.json","branches/branch-analysis.json","branches/branch-graph.json","branches/spatial-evidence.json","branches/passage-bounds.json"]);
function replay(d,inventory,sourceSha,settings){
 check(d&&settings&&Array.isArray(inventory)&&inventory.length<=32,"Invalid rod evidence");
 const receipt=d[names[0]],graph=d[names[3]];
 const report=root.PulmoHostedAirway.lineage(graph,d[names[2]],d[names[1]],receipt,inventory,sourceSha);
 const spatial=root.PulmoHostedAirway.spatial(report,d[names[4]],receipt,inventory);
 const model=root.PulmoHostedPassage.validate(graph,report,spatial,d[names[5]],receipt,inventory);
 const candidate=root.PulmoHostedPassage.search(model,settings.passage);
 check(candidate.status==="VOXEL_MODEL_CANDIDATE","Candidate replay failed");
 const bending=root.PulmoHostedBiomechanics.analyze(model,candidate,settings.bending);
 const result=root.PulmoHostedRod.solve(model,candidate,bending,settings.rod);
 check(result.equilibriumSolved===true&&result.status==="BOUNDED_MODEL_STATIONARY"&&result.clinicalNavigationAllowed===false&&result.anatomicalContactSolved===false,"Stationary research geometry required");
 return result;
}
function prepare(result){
 check(result?.schema==="pulmo.bounded-rod-equilibrium/1"&&result.equilibriumSolved===true&&result.status==="BOUNDED_MODEL_STATIONARY"&&result.clinicalNavigationAllowed===false&&result.anatomicalContactSolved===false&&Array.isArray(result.rows)&&result.rows.length>=3&&result.rows.length<=97,"Invalid rod review");
 const rows=result.rows,lo=[Infinity,Infinity,Infinity],hi=[-Infinity,-Infinity,-Infinity];
 for(const row of rows)for(const p of [row.referenceRASmm,row.deformedRASmm]){check(Array.isArray(p)&&p.length===3&&p.every(x=>Number.isFinite(x)&&Math.abs(x)<=10000),"Invalid RAS coordinates");for(let k=0;k<3;k++){lo[k]=Math.min(lo[k],p[k]);hi[k]=Math.max(hi[k],p[k]);}}
 const center=lo.map((x,k)=>(x+hi[k])/2),convert=p=>[(p[0]-center[0])/1000,(p[2]-center[2])/1000,(center[1]-p[1])/1000],reference=[],deformed=[],constraints=[];
 for(const r of rows){const distance=Math.hypot(...r.referenceRASmm.map((x,k)=>x-r.deformedRASmm[k]));check(Number.isFinite(r.boundMM)&&r.boundMM>=0&&Number.isFinite(r.displacementMM)&&Math.abs(distance-r.displacementMM)<1e-6&&distance<=r.boundMM+1e-6,"Displacement mismatch");reference.push(...convert(r.referenceRASmm));deformed.push(...convert(r.deformedRASmm));if(r.constraintActive)constraints.push(...convert(r.deformedRASmm));}
 return {reference:new Float32Array(reference),deformed:new Float32Array(deformed),constraints:new Float32Array(constraints),centerRASmm:center};
}
function create(T,result){
 const data=prepare(result),group=new T.Group(),objects=[];
 function add(points,color,isLine){if(!points.length)return null;const g=new T.BufferGeometry();g.setAttribute("position",new T.BufferAttribute(points,3));g.computeBoundingBox();g.computeBoundingSphere();const m=isLine?new T.LineBasicMaterial({color}):new T.PointsMaterial({color,size:.00035,sizeAttenuation:true});const obj=isLine?new T.Line(g,m):new T.Points(g,m);group.add(obj);objects.push(obj);return obj;}
 const reference=add(data.reference,0xefbd72,true),refPoints=add(data.reference,0xefbd72,false),deformed=add(data.deformed,0x66d8ee,true),defPoints=add(data.deformed,0x66d8ee,false),constraints=add(data.constraints,0xf3a9a0,false);
 let mode=0,disposed=false;
 function snapshot(){return {mode:["Both","Reference","Stationary"][mode],nodes:result.rows.length,active:result.activeInteriorConstraints,maximumDisplacementMM:result.maximumDisplacementMM,minimumRemainingBoundMM:result.minimumRemainingBoundMM,initialEnergyJ:result.initialEnergyJ,totalEnergyJ:result.totalEnergyJ,residual:result.projectedResidual};}
 function cycle(){check(!disposed,"Viewer closed");mode=(mode+1)%3;reference.visible=refPoints.visible=mode!==2;deformed.visible=defPoints.visible=mode!==1;if(constraints)constraints.visible=mode!==1;return snapshot();}
 return {group,snapshot,cycle,dispose(){if(disposed)return;disposed=true;for(const o of objects){group.remove(o);o.geometry.dispose();o.material.dispose();}}};
}
root.PulmoHostedRodView=Object.freeze({names,replay,prepare,create});if(typeof module!=="undefined")module.exports=root.PulmoHostedRodView;
})(globalThis);
