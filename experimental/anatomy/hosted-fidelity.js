/* C.02: verified-source topology and representation audit. No branch repair,
 * geometry editing, invented labels, or clinical anatomical accuracy claims. */
(function(root,factory){const api=factory();if(typeof module==="object"&&module.exports)module.exports=api;else root.PulmoAnatomyFidelity=api;})(globalThis,function(){
"use strict";
const L=["LUL","LLL","RUL","RML","RLL"],N=["airway","artery","vein"],MASK={airway:"airway.nii.gz",artery:"atlas/artery-mask.nii.gz",vein:"atlas/vein-mask.nii.gz",lobes:"lung-model/lobes.nii.gz"};
const finite=Number.isFinite,count=x=>Number.isSafeInteger(x)&&x>=0,nn=x=>finite(x)&&x>=0,req=(ok,m)=>{if(!ok)throw Error(m);};
function topology(g){
 const n=g.nodes_ijk.length,parent=new Int32Array(n),size=new Uint32Array(n);for(let i=0;i<n;i++){parent[i]=i;size[i]=1;}
 function find(a){while(parent[a]!==a){parent[a]=parent[parent[a]];a=parent[a];}return a;}
 for(const [a,b] of g.edges){let x=find(a),y=find(b);if(x===y)continue;if(size[x]<size[y])[x,y]=[y,x];parent[y]=x;size[x]+=size[y];}
 const rows=new Map(),componentOf=new Int32Array(n);
 for(let i=0;i<n;i++){const r=find(i);if(!rows.has(r))rows.set(r,{id:i,nodes:0,edges:0,length_mm:0,branches:0,endpoints:0,seam_nodes:0,junctions:0,isolated_nodes:0,first_node:i,first_endpoint:null,lobe_nodes:Array(6).fill(0)});const c=rows.get(r);componentOf[i]=c.id;c.nodes++;c.lobe_nodes[g.node_lobes[i]]++;if(g.seam_nodes[i])c.seam_nodes++;if(g.degrees[i]===1){c.endpoints++;if(c.first_endpoint===null)c.first_endpoint=i;}if(g.degrees[i]>2)c.junctions++;if(g.degrees[i]===0)c.isolated_nodes++;}
 const byId=new Map([...rows.values()].map(c=>[c.id,c]));
 for(const [a,b] of g.edges){const c=byId.get(componentOf[a]);c.edges++;const p=g.nodes_ras_mm[a],q=g.nodes_ras_mm[b];c.length_mm+=Math.hypot(p[0]-q[0],p[1]-q[1],p[2]-q[2]);}
 for(const b of g.branches)byId.get(componentOf[b.nodes[0]]).branches++;
 const components=[...byId.values()].map(c=>({...c,cycle_rank:c.edges-c.nodes+1})).sort((a,b)=>b.length_mm-a.length_mm||b.nodes-a.nodes||a.id-b.id),length=components.reduce((s,c)=>s+c.length_mm,0);
 const mismatch=[];for(const [k,v] of [["graph_components",components.length],["cycle_rank",g.edges.length-n+components.length]])if(g[k]!==undefined&&g[k]!==v)mismatch.push(k);
 if(g.total_branch_length_mm!==undefined&&(!nn(g.total_branch_length_mm)||Math.abs(g.total_branch_length_mm-length)>.0002*Math.max(1,length)))mismatch.push("total_branch_length_mm");
 return {components,componentOf,byId,summary:{nodes:n,edges:g.edges.length,branches:g.branches.length,components:components.length,cycle_rank:g.edges.length-n+components.length,total_length_mm:length,largest_length_fraction:length?components[0].length_mm/length:null,isolated_nodes:components.reduce((s,c)=>s+c.isolated_nodes,0),seam_nodes:components.reduce((s,c)=>s+c.seam_nodes,0),endpoints:g.degrees.reduce((s,d)=>s+(d===1),0),published_summary_mismatches:mismatch}};
}
/* Compare distinct-component same-lobe degree-one endpoints in a bounded 5 mm
 * grid. Never propose connectivity. Sample limit explicitly reported. */
function endpointProximity(g,top,{radius=5,pairBudget=250000,outputLimit=50}={}){
 req(finite(radius)&&radius>0&&radius<=10&&count(pairBudget)&&pairBudget<=250000&&count(outputLimit)&&outputLimit<=50,"Proximity budget");
 const cells=new Map(),endpoints=[],cmap=top.componentOf,cell=p=>p.map(x=>Math.floor(x/radius)),key=(l,x,y,z)=>[l,x,y,z].join(":");
 for(let i=0;i<g.nodes_ijk.length;i++)if(g.degrees[i]===1&&g.node_lobes[i]>0&&!g.seam_nodes[i]){endpoints.push(i);const p=cell(g.nodes_ras_mm[i]),k=key(g.node_lobes[i],...p);if(!cells.has(k))cells.set(k,[]);cells.get(k).push(i);}
 let compared=0,stopped=false,found=0;const out=[];
 outer:for(const i of endpoints){const p=g.nodes_ras_mm[i],[x,y,z]=cell(p),l=g.node_lobes[i];for(let dx=-1;dx<=1;dx++)for(let dy=-1;dy<=1;dy++)for(let dz=-1;dz<=1;dz++){const group=cells.get(key(l,x+dx,y+dy,z+dz));if(!group)continue;for(const j of group){if(j<=i)continue;if(compared>=pairBudget){stopped=true;break outer;}compared++;if(cmap[i]===cmap[j])continue;const q=g.nodes_ras_mm[j],d=Math.hypot(q[0]-p[0],q[1]-p[1],q[2]-p[2]);if(d<=radius){found++;if(outputLimit){out.push({node_a:i,node_b:j,component_a:cmap[i],component_b:cmap[j],lobe:L[l-1],distance_mm:d,relation:"DISCONNECTED_PROXIMITY_ONLY"});out.sort((a,b)=>a.distance_mm-b.distance_mm||a.node_a-b.node_a||a.node_b-b.node_b);if(out.length>outputLimit)out.pop();}}}}}
 return {radius_mm:radius,eligible_endpoints:endpoints.length,comparisons:compared,found,partial:stopped,truncated:found>out.length,rows:out};
}
function surfaceRows(model,quality,atlas,inventory){
 const same=(a,b)=>a&&b&&a.sha256===b.sha256&&a.bytes===b.bytes;
 const one=name=>{const a=inventory.filter(x=>x.group==="anatomy"&&x.name===name);return a.length===1&&/^[a-f0-9]{64}$/.test(a[0].asset_id)&&/^[a-f0-9]{64}$/.test(a[0].sha256)&&count(a[0].bytes)&&a[0].bytes>0?a[0]:null;};
 const q=one("atlas/surfaces/quality.json"),native=one("atlas/surfaces/atlas.glb"),display=one("atlas/surfaces/atlas-display.glb");
 req(q&&same(atlas.assets?.[q.name],q)&&quality?.schema==="pulmo.atlas-surfaces/1"&&quality.ct_sha256===model.ct&&quality.clinical_navigation_allowed===false,"Surface audit identity unavailable");
 const required=[q],rows=[...L,...N].map((name,i)=>{
  const src=i<5?"lobes":name,mask=one(MASK[src]),s=atlas.sources?.[src],v=quality.layers?.[name],expectedLabel=i<5?i+1:null;
  if(!mask||s?.state!=="AVAILABLE"||s.path!==mask.name||s.sha256!==mask.sha256||(["artery","vein"].includes(src)&&!same(mask,atlas.assets?.[mask.name]))||v?.source_mask_sha256!==mask.sha256||v.source_label!==expectedLabel||!count(v.source_voxels))return {name,state:"UNRESOLVED_SOURCE"};
  const expected=model.territory?.rows?.find(r=>r.lobe===name)?.lobe_voxels??model.networks[name]?.foreground_voxels;
  if(expected!==undefined&&expected!==v.source_voxels)return {name,state:"SOURCE_COUNT_MISMATCH"};
  if(!required.some(x=>x.asset_id===mask.asset_id))required.push(mask);
  const volume=v.source_voxels*model.spacing.reduce((a,b)=>a*b,1)/1000,hasNative=v.state==="SURFACE_REVIEW_PENDING"&&count(v.faces)&&v.faces>0&&quality.glb==="atlas.glb"&&quality.glb_units==="m"&&atlas.stages?.["R4.6"]?.layers?.[name]?.state==="SURFACE_REVIEW_PENDING"&&same(native,atlas.assets?.[native?.name]),hasDisplay=quality.display_only===true&&quality.display_glb==="atlas-display.glb"&&same(display,atlas.assets?.[display?.name])&&typeof v.display_refinement?.state==="string";
  if(hasNative&&!required.includes(native))required.push(native);if(hasDisplay&&!required.includes(display))required.push(display);
  return {name,state:v.state,source_voxels:v.source_voxels,volume_ml:volume,source_mask_sha256:mask.sha256,faces:hasNative?v.faces:null,native_audit_bound:!!hasNative,acquisition_contact:typeof v.source_boundary_contact==="boolean"?v.source_boundary_contact:null,mask_components:count(v.source_components_6)?v.source_components_6:count(v.component_count_6)?v.component_count_6:null,closed_oriented_manifold:typeof v.closed_oriented_edge_vertex_manifold==="boolean"?v.closed_oriented_edge_vertex_manifold:null,mesh_volume_difference_fraction:finite(v.mesh_minus_mask_volume_fraction)?v.mesh_minus_mask_volume_fraction:null,display_state:hasDisplay?v.display_refinement.state:null,intersection_screen:typeof v.nonincident_intersection_screen?.state==="string"?v.nonincident_intersection_screen.state:null};
 });
 return {rows,required};
}
/* Narrow angular normal diffusion on existing lobar triangles. No positions,
 * connectivity, source normals, masks or measured/derived fields are changed.
 * Use triangle-edge neighbors only; preserve strong creases, cap angular drift.
 * All dimensions are metres in published GLB; thin networks are never filtered. */
function softNormals(layer){
 if(!L.includes(layer.name)||!(layer.pos instanceof Float32Array)||!(layer.nor instanceof Float32Array)||!(layer.idx instanceof Uint32Array)||layer.pos.length!==layer.nor.length||layer.idx.length%3||layer.pos.length>1800000||layer.idx.length>1800000)return null;
 const n=layer.nor.length/3,src=new Float32Array(layer.nor.length),p=layer.pos,idx=layer.idx;let changed=0,maxAngle=0;
 for(let i=0;i<src.length;i+=3){const q=Math.hypot(layer.nor[i],layer.nor[i+1],layer.nor[i+2]);if(!finite(q)||q<.5)return null;src[i]=layer.nor[i]/q;src[i+1]=layer.nor[i+1]/q;src[i+2]=layer.nor[i+2]/q;}
 let current=src;const minDot=.65,limit=Math.cos(20*Math.PI/180),radius2=.003*.003;
 for(let pass=0;pass<2;pass++){const sums=new Float32Array(current);
  function edge(a,b){if(a>=n||b>=n||a===b)return;const i=a*3,j=b*3,dx=p[i]-p[j],dy=p[i+1]-p[j+1],dz=p[i+2]-p[j+2],d2=dx*dx+dy*dy+dz*dz;if(!finite(d2)||d2<=0||d2>radius2)return;
   const dot=src[i]*src[j]+src[i+1]*src[j+1]+src[i+2]*src[j+2];if(dot<minDot)return;const w=.35*(1-d2/radius2)*dot;for(let k=0;k<3;k++){sums[i+k]+=w*current[j+k];sums[j+k]+=w*current[i+k];}}
  for(let i=0;i<idx.length;i+=3){edge(idx[i],idx[i+1]);edge(idx[i+1],idx[i+2]);edge(idx[i+2],idx[i]);}
  for(let i=0;i<sums.length;i+=3){const q=Math.hypot(sums[i],sums[i+1],sums[i+2]);if(!finite(q)||q<.00001){sums.set(src.subarray(i,i+3),i);continue;}for(let k=0;k<3;k++)sums[i+k]/=q;const dot=src[i]*sums[i]+src[i+1]*sums[i+1]+src[i+2]*sums[i+2];if(dot<limit)sums.set(src.subarray(i,i+3),i);}
  current=sums;
 }
 for(let i=0;i<src.length;i+=3){const dot=Math.max(-1,Math.min(1,src[i]*current[i]+src[i+1]*current[i+1]+src[i+2]*current[i+2])),a=Math.acos(dot)*180/Math.PI;if(a>.1)changed++;maxAngle=Math.max(maxAngle,a);}
 return {normals:current,audit:{vertices:n,changed,max_angle_deg:maxAngle,positions_changed:false,indices_changed:false,profile:"BOUNDED_LOBAR_NORMAL_FILTER/1"}};
}
return {topology,endpointProximity,surfaceRows,softNormals};
});
