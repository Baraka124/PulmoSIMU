/* R3-02C: independent geometric audit; no clinical clearance claims. */
(function(root){"use strict";
const version="R3-02C.0",finite=Number.isFinite,sub=(a,b)=>a.map((v,i)=>v-b[i]),norm=a=>Math.hypot(...a),dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0),distance=(a,b)=>norm(sub(a,b)),clamp=(v,l,h)=>Math.max(l,Math.min(h,v));
function samples(b,step){let arc=0;const out=[];for(let i=1;i<b.points.length;i++){const a=b.points[i-1],z=b.points[i],d=distance(a,z),n=Math.ceil(d/step);for(let j=0;j<n;j++){const t=j/n;out.push({p:a.map((x,k)=>x+(z[k]-x)*t),r:b.radii[i-1]+(b.radii[i]-b.radii[i-1])*t,arc:arc+d*t});}arc+=d;}out.push({p:b.end.slice(),r:b.radii.at(-1),arc});return out;}
function audit(m,options={}){
 const step=options.stepMm??.5;if(!finite(step)||step<.25||step>1)throw Error("SAMPLE_STEP");const g=root.PulmoR3Geometry,k=root.PulmoR3Lobes;if(!g||!k||!g.validate(m).ok)throw Error("INVALID_GEOMETRY");
 const map=new Map(m.branches.map(b=>[b.id,b])),sampled=m.branches.map(b=>({b,s:samples(b,step)})),pairs=[],junctions=[];
 const maxRadius=b=>Math.max(...b.radii);
 for(let i=0;i<sampled.length;i++)for(let j=i+1;j<sampled.length;j++){const A=sampled[i],B=sampled[j];let relation="unrelated",anchor=null,limit=0;
 if(A.b.parent===B.b.id){relation="parent-child";anchor=A.b.start;}else if(B.b.parent===A.b.id){relation="parent-child";anchor=B.b.start;}else if(A.b.parent===B.b.parent&&A.b.parent){relation="siblings";anchor=A.b.start;}
 if(anchor)limit=2.5*Math.max(A.b.radii[0],B.b.radii[0],map.get(A.b.parent)?.radii.at(-1)||0,map.get(B.b.parent)?.radii.at(-1)||0);
 let worst=Infinity,where=null,compared=0,excluded=0;
 for(const a of A.s)for(const b of B.s){if(anchor&&Math.max(distance(a.p,anchor),distance(b.p,anchor))<=limit){excluded++;continue;}const margin=distance(a.p,b.p)-a.r-b.r;compared++;if(margin<worst){worst=margin;where={aArcMm:a.arc,bArcMm:b.arc,aPoint:a.p,bPoint:b.p,aRadiusMm:a.r,bRadiusMm:b.r};}}
 // The sampled balls are witnesses only; positive margins are not a proof of
 // separation of the continuous tapered field. Junction exclusion is a review heuristic.
 const status=!compared?"JUNCTION_ONLY":worst<0?"SAMPLED_BALL_OVERLAP":worst<1?"NEAR_CONTACT":"NO_SAMPLED_OVERLAP";
 pairs.push({a:A.b.id,b:B.b.id,relation,junctionExclusionMm:limit,compared,excluded,marginMm:compared?worst:null,where,status});
 }
 for(const b of m.branches){if(!b.parent)continue;const p=map.get(b.parent),u=sub(p.points.at(-1),p.points.at(-2)),v=sub(b.points[1],b.points[0]);const angle=Math.acos(clamp(dot(u,v)/(norm(u)*norm(v)),-1,1))*180/Math.PI;junctions.push({parent:p.id,child:b.id,angleDeg:angle,gapMm:distance(p.end,b.start),childToParentDiameter:b.diameterStartMm/p.diameterEndMm,review:angle>100?"SHARP_TURN_REVIEW":"UNVALIDATED"});}
 const domains=k.containment(m),transitions=domains.records.filter(x=>x.exceptions.length).map(x=>{const first=x.exceptions.every((e,i)=>e.index===i);return {id:x.id,lobe:x.lobe,exceptionCount:x.exceptions.length,proximalOnly:first,endpointInside:x.endpointInside,observed:[...new Set(x.exceptions.map(e=>e.observed))],status:first&&x.endpointInside?"PROXIMAL_TRANSITION_REVIEW":"DISTAL_TERRITORY_REVIEW"};});
 const overlaps=pairs.filter(p=>p.status==="SAMPLED_BALL_OVERLAP"),near=pairs.filter(p=>p.status==="NEAR_CONTACT");
 return {version,stepMm:step,pairCount:pairs.length,pairs,overlaps,near,junctions,transitions,terminalEndpoints:domains.terminalEndpointsInside,terminalCount:domains.terminalCount,continuousSeparationCertified:false,wallContainmentVerified:false,procedureReady:false,clinicalValidated:false};
}
function topology(s){const edges=new Map();let signedVolume=0;for(let i=0;i<s.indices.length;i+=3){const [a,b,c]=s.indices.subarray(i,i+3);const A=Array.from(s.positions.subarray(a*3,a*3+3)),B=Array.from(s.positions.subarray(b*3,b*3+3)),C=Array.from(s.positions.subarray(c*3,c*3+3));signedVolume+=dot(A,[B[1]*C[2]-B[2]*C[1],B[2]*C[0]-B[0]*C[2],B[0]*C[1]-B[1]*C[0]])/6;for(const [x,y] of [[a,b],[b,c],[c,a]]){const key=x<y?x+":"+y:y+":"+x;edges.set(key,(edges.get(key)||0)+(x<y?1:-1));}}
 const V=s.positions.length/3,E=edges.size,F=s.indices.length/3,chi=V-E+F,inconsistentEdges=[...edges.values()].filter(x=>x!==0).length;
 return {vertices:V,edges:E,faces:F,eulerCharacteristic:chi,inconsistentEdges,signedVolumeMm3:signedVolume,orientationConsistent:inconsistentEdges===0&&signedVolume>0,expectedTreeShellEuler:2,treeShellTopology:chi===2&&inconsistentEdges===0&&signedVolume>0,selfIntersectionVerified:false};
}
root.PulmoR3Junctions=Object.freeze({version,audit,topology});if(typeof module!=="undefined")module.exports=root.PulmoR3Junctions;
})(typeof window!=="undefined"?window:globalThis);