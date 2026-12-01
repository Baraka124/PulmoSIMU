/* INT06C: graph-only research path search, never clinical instrument control. */
(function(root){"use strict";
const hash=x=>typeof x==="string"&&/^[a-f0-9]{64}$/.test(x);
const near=(x,y)=>Number.isFinite(x)&&Math.abs(x-y)<=1e-5*Math.max(1,Math.abs(y));
function validate(graph,report,spatial,e,receipt,inventory){
 const names=["branches/passage-bounds.json","branches/spatial-evidence.json","branches/branch-graph.json"];
 for(const name of names){const a=inventory.filter(x=>x.group==="anatomy"&&x.name===name);if(a.length!==1||!hash(a[0].sha256)||receipt.assets?.[name]?.sha256!==a[0].sha256||receipt.assets[name].bytes!==a[0].bytes)throw Error("Passage artifact identity mismatch");}
 if(!report?.producerLineageVerified||!spatial?.producerEvidenceVerified||spatial.nodesInside!==report.nodes||spatial.surfaceFailures!==0||e?.schema!=="pulmo.airway-passage-bounds/1"||e.review!=="PENDING"||e.model!=="UNION_OF_FOREGROUND_VOXEL_BOXES_WITH_ZERO_PADDED_CROP"||e.continuous_voxel_union_ball_bound!==true||e.actual_lumen_clearance_verified!==false||e.shaft_clearance_verified!==false||e.clinical_navigation_allowed!==false||e.graph_sha256!==report.graphSha256||e.graph_sha256!==receipt.assets[names[2]].sha256||e.spatial_sha256!==receipt.assets[names[1]].sha256||e.source_sha256!==report.sourceSha256||!hash(e.mask_raw_sha256)||e.mask_raw_sha256!==receipt.assets["airway-mask/mask.raw"]?.sha256)throw Error("Passage lineage mismatch");
 const p=graph.nodes_ras_mm,edges=graph.edges,n=e.node_lower_bound_mm,b=e.edge_lower_bound_mm,s=e.spacing_mm;
 if(e.node_count!==report.nodes||e.edge_count!==report.edges||!Array.isArray(n)||n.length!==report.nodes||!Array.isArray(b)||b.length!==report.edges||!Array.isArray(s)||s.length!==3||!s.every(x=>Number.isFinite(x)&&x>0))throw Error("Invalid passage dimensions");
 const spacing=[0,1,2].map(j=>Math.hypot(...graph.voxel_to_ras_mm.slice(0,3).map(row=>row[j])));
 if(s.some((x,i)=>!near(x,spacing[i]))||!near(e.half_voxel_diagonal_mm,Math.hypot(...s)/2))throw Error("Voxel spacing mismatch");
 const bad=new Set(spatial.unsupportedEdges),half=Math.hypot(...s)/2;
 for(let i=0;i<n.length;i++)if(!near(n[i],Math.max(0,graph.node_EDT_radius_mm[i]-half))||n[i]<0)throw Error("Node bound mismatch");
 for(let i=0;i<b.length;i++){const [x,y]=edges[i],len=Math.hypot(...p[x].map((v,k)=>v-p[y][k])),expected=bad.has(i)?0:Math.max(0,(n[x]+n[y]-len)/2,n[x]-len,n[y]-len);if(!near(b[i],expected)||b[i]<0)throw Error("Edge bound mismatch");}
 return Object.freeze({nodes:Object.freeze(p.map(x=>Object.freeze(x.slice()))),edges:Object.freeze(edges.map(x=>Object.freeze(x.slice()))),nodeBounds:Object.freeze(n.slice()),edgeBounds:Object.freeze(b.slice()),model:e.model,clinicalNavigationAllowed:false,shaftClearanceVerified:false});
}
function search(model,{start,end,diameterMM,marginMM,maxTurnDeg}){
 const p=model.nodes,n=p.length;if(!Number.isSafeInteger(start)||!Number.isSafeInteger(end)||start<0||end<0||start>=n||end>=n||start===end||!Number.isFinite(diameterMM)||diameterMM<=0||diameterMM>30||!Number.isFinite(marginMM)||marginMM<0||marginMM>10||!Number.isFinite(maxTurnDeg)||maxTurnDeg<=0||maxTurnDeg>180)throw Error("Explicit bounded research parameters required");
 const required=diameterMM/2+marginMM,base={requiredRadiusMM:required,clinicalNavigationAllowed:false,shaftClearanceVerified:false,actualLumenClearanceVerified:false};
 if(model.nodeBounds[start]<required||model.nodeBounds[end]<required)return {...base,status:"ENDPOINT_BOUND_INSUFFICIENT"};
 const adj=Array.from({length:n},()=>[]);for(let i=0;i<model.edges.length;i++){if(model.edgeBounds[i]<required)continue;const [u,v]=model.edges[i],len=Math.hypot(...p[u].map((x,k)=>x-p[v][k]));if(len<=0)continue;adj[u].push([v,i,len]);adj[v].push([u,i,len]);}
 const heap=[],best=new Map(),records=new Map(),key=(u,v)=>u+":"+v;
 function push(x){let i=heap.length;heap.push(x);while(i){const j=(i-1)>>1;if(heap[j].cost<=x.cost)break;heap[i]=heap[j];i=j;}heap[i]=x;}
 function pop(){const a=heap[0],x=heap.pop();if(heap.length){let i=0;while(i*2+1<heap.length){let j=i*2+1;if(j+1<heap.length&&heap[j+1].cost<heap[j].cost)j++;if(heap[j].cost>=x.cost)break;heap[i]=heap[j];i=j;}heap[i]=x;}return a;}
 function angle(u,v,w){const a=p[v].map((x,i)=>x-p[u][i]),b=p[w].map((x,i)=>x-p[v][i]);const cosine=a.reduce((s,x,i)=>s+x*b[i],0)/(Math.hypot(...a)*Math.hypot(...b));return Math.acos(Math.max(-1,Math.min(1,cosine)))*180/Math.PI;}
 const first=key(-1,start);best.set(first,0);records.set(first,{prev:null,node:start,edge:null,turn:0});push({u:-1,v:start,cost:0,k:first});let steps=0;
 while(heap.length){const q=pop();if(best.get(q.k)!==q.cost)continue;if(q.v===end){const path=[],edges=[],turns=[];let k=q.k;while(k!==null){const r=records.get(k);path.push(r.node);if(r.edge!==null){edges.push(r.edge);turns.push(r.turn);}k=r.prev;}path.reverse();edges.reverse();return {...base,status:"VOXEL_MODEL_CANDIDATE",path,edges,lengthMM:q.cost,minimumBoundMM:edges.reduce((m,i)=>Math.min(m,model.edgeBounds[i]),Infinity),maximumDiscreteTurnDeg:turns.reduce((m,t)=>Math.max(m,t),0)};}
 for(const [w,i,len] of adj[q.v]){if(++steps>1000000||best.size>250000)return {...base,status:"SEARCH_BUDGET_EXCEEDED"};if(w===q.u)continue;const turn=q.u<0?0:angle(q.u,q.v,w);if(turn>maxTurnDeg+1e-9)continue;const k=key(q.v,w),cost=q.cost+len;if(cost>=(best.get(k)??Infinity))continue;best.set(k,cost);records.set(k,{prev:q.k,node:w,edge:i,turn});push({u:q.v,v:w,cost,k});}}
 return {...base,status:"NO_CANDIDATE_WITHIN_BOUNDS"};
}
root.PulmoHostedPassage=Object.freeze({validate,search});if(typeof module!=="undefined")module.exports=root.PulmoHostedPassage;
})(globalThis);
