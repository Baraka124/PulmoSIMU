/* INT06A: audit the actual candidate airway skeleton. Never force a tree. */
(function(root){"use strict";
const hash=x=>typeof x==="string"&&/^[a-f0-9]{64}$/.test(x);
const fail=m=>{throw Error(m);};
const near=(a,b)=>Number.isFinite(a)&&Number.isFinite(b)&&Math.abs(a-b)<=1e-5*Math.max(1,Math.abs(a),Math.abs(b));
const vector=p=>Array.isArray(p)&&p.length===3&&p.every(Number.isFinite);
const key=(a,b)=>Math.min(a,b)+":"+Math.max(a,b);
function audit(g){
 if(g?.schema!=="pulmo.anatomical-branch-graph/1"||g.structure!=="airway_lumen"||g.review!=="PENDING"||g.clinical_navigation_allowed!==false)fail("Unreviewed airway candidate required");
 const p=g.nodes_ras_mm,v=g.nodes_voxel_ijk,r=g.node_EDT_radius_mm,d=g.node_degree,labels=g.node_mask_component,n=p?.length;
 if(!Number.isSafeInteger(n)||n<1||n>100000||![v,r,d,labels].every(a=>Array.isArray(a)&&a.length===n)||!Array.isArray(g.edges)||g.edges.length>300000||!Array.isArray(g.branches)||g.branches.length>300000||!Array.isArray(g.graph_components)||!Array.isArray(g.shape)||g.shape.length!==3||!g.shape.every(x=>Number.isSafeInteger(x)&&x>=3))fail("Invalid graph dimensions");
 const a=g.voxel_to_ras_mm;if(!Array.isArray(a)||a.length!==4||!a.every(row=>Array.isArray(row)&&row.length===4&&row.every(Number.isFinite))||!a[3].every((x,i)=>x===[0,0,0,1][i]))fail("Invalid crop frame");
 const adj=Array.from({length:n},()=>[]),vox=new Set(),edges=new Set(),covered=new Set();
 for(let i=0;i<n;i++){if(!vector(p[i])||!vector(v[i])||!v[i].every((x,k)=>Number.isSafeInteger(x)&&x>=0&&x<g.shape[k])||!Number.isFinite(r[i])||r[i]<=0||!Number.isSafeInteger(labels[i])||labels[i]<1||!Number.isSafeInteger(d[i])||d[i]<0||d[i]>26)fail("Invalid node");const k=v[i].join(":");if(vox.has(k))fail("Duplicate voxel");vox.add(k);for(let j=0;j<3;j++)if(!near(p[i][j],a[j][3]+a[j][0]*v[i][0]+a[j][1]*v[i][1]+a[j][2]*v[i][2]))fail("Voxel/RAS mismatch");}
 for(const e of g.edges){if(!Array.isArray(e)||e.length!==2||!e.every(i=>Number.isSafeInteger(i)&&i>=0&&i<n)||e[0]>=e[1])fail("Invalid edge");const [i,j]=e,k=key(i,j);if(edges.has(k)||labels[i]!==labels[j]||v[i].some((x,t)=>Math.abs(x-v[j][t])>1))fail("Duplicate or nonlocal edge");edges.add(k);adj[i].push(j);adj[j].push(i);}
 if(adj.some((x,i)=>x.length!==d[i]))fail("Node degree mismatch");
 const seen=new Uint8Array(n),components=[],nodeComponent=new Int32Array(n);
 for(let i=0;i<n;i++){if(seen[i])continue;const stack=[i];seen[i]=1;let count=0,degree=0;while(stack.length){const j=stack.pop();nodeComponent[j]=components.length;count++;degree+=adj[j].length;for(const k of adj[j])if(!seen[k]){seen[k]=1;stack.push(k);}}components.push({id:components.length,nodes:count,edges:degree/2,cycle_rank:degree/2-count+1,anchor:i});}
 if(components.length!==g.graph_components.length||components.some((c,i)=>Object.keys(c).some(k=>c[k]!==g.graph_components[i]?.[k])))fail("Component mismatch");
 let total=0;const branches=g.branches.map((b,i)=>{const path=b.voxel_node_ids;if(b.id!==i||!Array.isArray(path)||path.length<2||path.length>edges.size+1||!path.every(j=>Number.isSafeInteger(j)&&j>=0&&j<n)||b.start!==path[0]||b.end!==path.at(-1)||b.closed!==(b.start===b.end))fail("Invalid branch chain");let length=0,min=Infinity,sum=0;
 for(let k=0;k<path.length;k++){const j=path[k];min=Math.min(min,r[j]);sum+=r[j];if(k>0){const prev=path[k-1],e=key(prev,j);if(!edges.has(e)||covered.has(e))fail("Branch edge partition mismatch");covered.add(e);length+=Math.hypot(...p[j].map((x,t)=>x-p[prev][t]));}if(k>0&&k<path.length-1&&d[j]!==2)fail("Internal branch junction");}
 const chord=Math.hypot(...p[b.end].map((x,t)=>x-p[b.start][t]));if(!near(length,b.length_mm)||!near(chord,b.chord_mm)||!near(min,b.minimum_EDT_radius_mm)||!near(sum/path.length,b.mean_EDT_radius_mm)||(chord===0?b.tortuosity!==null:!near(length/chord,b.tortuosity)))fail("Branch metric mismatch");
 total+=length;return Object.freeze({id:i,component:nodeComponent[b.start],start:b.start,end:b.end,closed:b.closed,lengthMM:length,minRadiusMM:min,meanRadiusMM:sum/path.length,path:Object.freeze(path.slice())});});
 const cycles=components.reduce((s,c)=>s+c.cycle_rank,0),isolated=d.filter(x=>x===0).length;
 if(covered.size!==edges.size||!near(total,g.total_voxel_edge_length_mm)||cycles!==g.cycle_rank||isolated!==g.isolated_nodes)fail("Graph summary mismatch");
 return Object.freeze({nodes:n,edges:edges.size,components:components.length,cycles,isolated,branches:Object.freeze(branches),totalLengthMM:total,clinicalNavigationAllowed:false,rooted:false,maskOccupancyVerified:false});
}
function lineage(graph,analysis,geometry,receipt,inventory,sourceSha){
 const paths=["geometry.json","branches/branch-analysis.json","branches/branch-graph.json","airway.nii.gz"];
 if(!hash(sourceSha)||receipt?.schema!=="pulmo.hosted-anatomy/1"||receipt.request?.normalized_sha256!==sourceSha||geometry?.schema!=="pulmo.hosted-geometry/1"||geometry.ct_sha256!==sourceSha||geometry.structure!=="airway_lumen"||geometry.resampling!==false||geometry.branches?.state!=="REVIEW_PENDING"||analysis?.schema!=="pulmo.branch-analysis/1"||analysis.structure!=="airway_lumen"||analysis.review!=="PENDING"||analysis.clinical_navigation_allowed!==false)fail("Anatomy lineage unavailable");
 for(const name of paths){const found=inventory.filter(x=>x.group==="anatomy"&&x.name===name);if(found.length!==1||!hash(found[0].sha256)||receipt.assets?.[name]?.sha256!==found[0].sha256||receipt.assets[name].bytes!==found[0].bytes)fail("Anatomy receipt artifact mismatch");}
 const ga=receipt.assets[paths[2]];if(analysis.assets?.["branch-graph.json"]?.sha256!==ga.sha256||analysis.assets["branch-graph.json"].bytes!==ga.bytes||geometry.mask_sha256!==receipt.assets["airway.nii.gz"].sha256)fail("Graph manifest mismatch");
 if(!hash(geometry.branch_crop_ct_sha256)||!hash(geometry.branch_crop_mask_sha256)||graph.ct_sha256!==geometry.branch_crop_ct_sha256||graph.mask_sha256!==geometry.branch_crop_mask_sha256||analysis.ct_sha256!==graph.ct_sha256||analysis.mask_sha256!==graph.mask_sha256||JSON.stringify(graph.shape)!==JSON.stringify(geometry.branch_crop_shape)||JSON.stringify(analysis.shape)!==JSON.stringify(graph.shape)||JSON.stringify(analysis.voxel_to_ras_mm)!==JSON.stringify(graph.voxel_to_ras_mm))fail("Crop lineage mismatch");
 const report=audit(graph);if(report.branches.length!==analysis.branch_count||report.components!==analysis.graph_component_count||report.cycles!==analysis.cycle_rank||geometry.branches.branch_count!==report.branches.length)fail("Branch manifest summary mismatch");
 return Object.freeze({...report,sourceSha256:sourceSha,graphSha256:ga.sha256,producerLineageVerified:true,sourceGeometryRegistrationVerified:false});
}
root.PulmoHostedAirway=Object.freeze({audit,lineage});if(typeof module!=="undefined")module.exports=root.PulmoHostedAirway;
})(globalThis);
