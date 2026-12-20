/* LL.16–18: strictly source-linked anonymous graph explorer. Operator drafts
 * are hypotheses, never automatic anatomical labels or provider publications. */
(function(root,factory){const api=factory();if(typeof module==="object"&&module.exports)module.exports=api;else root.PulmoMultiscale=api;})(globalThis,function(){
"use strict";
const L=["LUL","LLL","RUL","RML","RLL"],N=["airway","artery","vein"],MASK={airway:"airway.nii.gz",artery:"atlas/artery-mask.nii.gz",vein:"atlas/vein-mask.nii.gz",lobes:"lung-model/lobes.nii.gz"},COL={airway:"#d8caa5",artery:"#559bcf",vein:"#db8797"},hash=x=>typeof x==="string"&&/^[a-f0-9]{64}$/.test(x),req=(ok,m)=>{if(!ok)throw Error(m);},same=(a,b)=>JSON.stringify(a)===JSON.stringify(b),vec=x=>Array.isArray(x)&&x.length===3&&x.every(Number.isFinite),count=x=>Number.isSafeInteger(x)&&x>=0,dist=(a,b)=>Math.hypot(...a.map((v,i)=>v-b[i])),near=(a,b,tol=.0002)=>Math.abs(a-b)<=tol*Math.max(1,Math.abs(a),Math.abs(b));
function meta(inv,name){const a=inv.filter(x=>x.group==="anatomy"&&x.name===name);return a.length===1&&hash(a[0].sha256)&&hash(a[0].asset_id)&&Number.isSafeInteger(a[0].bytes)&&a[0].bytes>0?a[0]:null;}
function matches(atlas,asset){const a=asset&&atlas.assets?.[asset.name];return !!a&&a.sha256===asset.sha256&&a.bytes===asset.bytes;}
function contract({caseId,ct,inventory,atlas,graph,territories=null,vascular=null}){
 req(caseId&&hash(ct)&&atlas?.schema==="pulmo.computational-atlas/1"&&atlas.ct_sha256===ct&&atlas.clinical_navigation_allowed===false,"Atlas identity rejected");
 const at=meta(inventory,"atlas/quality.json"),gt=meta(inventory,"atlas/network-graph.json");req(at&&matches(atlas,gt)&&gt.bytes<=64*1024*1024,"Graph publication identity / budget");
 const shape=atlas.source_shape,a=atlas.voxel_to_ras_mm;
 req(Array.isArray(shape)&&shape.length===3&&shape.every(v=>Number.isInteger(v)&&v>=2&&v<=2048)&&Array.isArray(a)&&a.length===4&&a.every(r=>Array.isArray(r)&&r.length===4&&r.every(Number.isFinite))&&same(a[3],[0,0,0,1]),"Invalid native geometry contract");
 const spacing=[0,1,2].map(j=>Math.hypot(a[0][j],a[1][j],a[2][j]));req(spacing.every(v=>v>=.1&&v<=10)&&[0,1,2].every(j=>[0,1,2].every(k=>j===k||Math.abs([0,1,2].reduce((s,i)=>s+a[i][j]*a[i][k],0)/(spacing[j]*spacing[k]))<=1e-5)),"Nonorthogonal source geometry");
 req(graph?.schema==="pulmo.atlas-networks/1"&&graph.ct_sha256===ct&&same(graph.source_shape,shape)&&same(graph.voxel_to_ras_mm,a)&&graph.review==="PENDING"&&graph.clinical_navigation_allowed===false&&graph.cross_network_connectivity_inferred===false&&graph.tile_seams_connected===false,"Source graph frame / safety mismatch");
 const required=[at,gt],networks={},errors=[],lm=meta(inventory,MASK.lobes),ls=atlas.sources?.lobes;
 const lobarBound=!!(lm&&ls?.state==="AVAILABLE"&&ls.path===lm.name&&ls.sha256===lm.sha256&&graph.sources?.lobes?.sha256===lm.sha256);
 if(lobarBound)required.push(lm);
 for(const n of N){
  const g=graph.networks?.[n];if(!g)continue;
  const source=atlas.sources?.[n],gm=graph.sources?.[n],m=meta(inventory,MASK[n]);
  try{
   req(m&&source?.state==="AVAILABLE"&&source.path===m.name&&source.sha256===m.sha256&&gm?.sha256===m.sha256,"Source mask identity mismatch");
   const p=g.nodes_ijk,r=g.nodes_ras_mm,sz=p?.length;req(count(sz)&&sz<=100000&&Array.isArray(r)&&r.length===sz&&Array.isArray(g.edges)&&g.edges.length<=300000&&Array.isArray(g.branches)&&g.branches.length<=300000&&[g.radii_mm,g.degrees,g.seam_nodes,g.node_lobes].every(v=>Array.isArray(v)&&v.length===sz),"Network budget or shape rejected");
   for(let i=0;i<sz;i++){req(vec(p[i])&&p[i].every((v,k)=>Number.isInteger(v)&&v>=0&&v<shape[k])&&vec(r[i])&&dist(r[i],a.slice(0,3).map(row=>row[3]+row.slice(0,3).reduce((s,v,k)=>s+v*p[i][k],0)))<=.0002&&Number.isFinite(g.radii_mm[i])&&g.radii_mm[i]>=0&&count(g.degrees[i])&&typeof g.seam_nodes[i]==="boolean"&&count(g.node_lobes[i])&&g.node_lobes[i]<=5&&(g.node_lobes[i]===0||lobarBound),"Invalid source node / lobe identity");}
   req(new Set(p.map(v=>v.join(","))).size===sz,"Duplicate native graph node");
   const edgeSet=new Set(),degree=new Uint32Array(sz),key=(i,j)=>Math.min(i,j)*sz+Math.max(i,j);
   for(const e of g.edges){req(Array.isArray(e)&&e.length===2&&e.every(v=>count(v)&&v<sz)&&e[0]!==e[1]&&p[e[0]].every((v,k)=>Math.abs(v-p[e[1]][k])<=1)&&!edgeSet.has(key(...e)),"Invalid, nonadjacent or duplicate native edge");edgeSet.add(key(...e));degree[e[0]]++;degree[e[1]]++;}
   req(g.degrees.every((v,i)=>v===degree[i]),"Published degrees disagree with edges");
   let steps=0;const usedEdges=new Set(),branches=g.branches.map((b,i)=>{const path=b.nodes;req(b.id===i&&Array.isArray(path)&&path.length>=2&&path.length<=sz+1&&path.every(v=>count(v)&&v<sz)&&typeof b.closed==="boolean"&&typeof b.seam_contact==="boolean"&&Number.isFinite(b.length_mm)&&b.length_mm>0,"Invalid branch chain");
    req(b.closed===(path[0]===path.at(-1))&&new Set(b.closed?path.slice(0,-1):path).size===(b.closed?path.length-1:path.length),"Invalid branch closure or repeated node");
    steps+=path.length;req(steps<=2*g.edges.length+2*g.branches.length,"Branch path budget");let length=0;const counts=Array(6).fill(0);
    for(let k=0;k<path.length;k++){counts[g.node_lobes[path[k]]]++;if(k){const k1=key(path[k-1],path[k]);req(edgeSet.has(k1)&&!usedEdges.has(k1),"Branch crosses missing or already assigned source edge");usedEdges.add(k1);length+=dist(r[path[k-1]],r[path[k]]);}}
    req(near(length,b.length_mm)&&b.seam_contact===path.some(v=>g.seam_nodes[v]),"Branch metric / seam mismatch");
    const lobe=counts.slice(1).findIndex(v=>v===path.length)+1,terminal=path.filter(v=>g.degrees[v]===1&&!g.seam_nodes[v]);
    return {...b,exact_lobe:lobe?L[lobe-1]:null,terminal_nodes:[...new Set(terminal)],min_radius_mm:path.reduce((min,v)=>Math.min(min,g.radii_mm[v]),Infinity),seam:b.seam_contact};});
   req(usedEdges.size===edgeSet.size,"Branch chains do not partition source edges");networks[n]={...g,branches,mask:m,terminalCount:g.degrees.filter((v,i)=>v===1&&!g.seam_nodes[i]&&g.node_lobes[i]>0).length};required.push(m);
  }catch(e){errors.push(n+": "+e.message);}
 }
 req(Object.keys(networks).length>0,"No eligible source network: "+errors.join("; "));
 let territory=null,proximity=new Map();
 try{
  const t=meta(inventory,"atlas/territories.json"),lobes=meta(inventory,MASK.lobes),v=meta(inventory,"atlas/vascular.json");
  req(matches(atlas,t)&&lobes&&atlas.sources?.lobes?.sha256===lobes.sha256&&territories?.schema==="pulmo.atlas-territories/1"&&territories.ct_sha256===ct&&territories.source_lobes_sha256===lobes.sha256&&territories.review==="PENDING"&&territories.clinical_navigation_allowed===false,"Territory evidence unavailable or mismatched");
  const tr=territories.territories,ag=networks.airway;
  req(ag&&Array.isArray(tr?.seeds)&&tr.seeds.length<=4096&&count(tr.assigned_voxels)&&count(tr.unassigned_voxels),"Terminal territory budget or graph unavailable");
  const seeds=new Map();for(const [i,s] of tr.seeds.entries()){const j=s.airway_node_id;req(s.id===i+1&&count(j)&&j<ag.nodes_ijk.length&&ag.degrees[j]===1&&!ag.seam_nodes[j]&&L[ag.node_lobes[j]-1]===s.lobe&&same(s.ijk,ag.nodes_ijk[j])&&vec(s.ras_mm)&&dist(s.ras_mm,ag.nodes_ras_mm[j])<=.0002&&!seeds.has(j),"Terminal seed identity mismatch");seeds.set(j,s);}
  const rows=L.map(l=>{const x=tr.lobes?.[l],g=territories.lobar_geometry?.lobes?.[l];req(x&&g&&count(x.lobe_voxels)&&x.lobe_voxels===g.voxels&&count(x.assigned_voxels)&&count(x.unassigned_voxels)&&x.assigned_voxels+x.unassigned_voxels===x.lobe_voxels&&x.seed_count===tr.seeds.filter(s=>s.lobe===l).length,"Lobar territory accounting mismatch");return {lobe:l,...x};});
  req(rows.reduce((s,x)=>s+x.assigned_voxels,0)===tr.assigned_voxels&&rows.reduce((s,x)=>s+x.unassigned_voxels,0)===tr.unassigned_voxels,"Territory totals mismatch");
  required.push(t);if(!required.some(x=>x.asset_id===lobes.asset_id))required.push(lobes);territory={...tr,rows,seeds,occupancy:null};
  if(vascular){const c=vascular.regional_correspondence;
   req(matches(atlas,v)&&vascular.schema==="pulmo.atlas-vascular/1"&&vascular.ct_sha256===ct&&vascular.review==="PENDING"&&vascular.clinical_navigation_allowed===false&&c?.perfusion_inferred===false&&c.ventilation_inferred===false&&c.connectivity_inferred===false&&Array.isArray(c.terminal_occupancy)&&c.terminal_occupancy.length===tr.seeds.length,"Vascular occupancy evidence mismatch");
   const occupancy=new Map();for(const [i,x] of c.terminal_occupancy.entries()){const s=tr.seeds[i];req(x.id===s.id&&x.lobe===s.lobe&&N.every(n=>x.structures?.[n]===null||count(x.structures?.[n])),"Terminal occupancy identity mismatch");occupancy.set(x.id,x.structures);}
   territory.occupancy=occupancy;required.push(v);
  }
 }catch(e){errors.push("Territories / occupancy: "+e.message);}
 // Graph proximity is verified against the actual source coordinates. It is not a connection.
 try{const links=graph.cross_network_proximity;req(Array.isArray(links)&&links.length<=100000,"Proximity budget");const ag=networks.airway;for(const x of links){const v=networks[x.vascular_network],i=x.airway_node,j=x.vascular_node;if(!ag||!v)continue;req(x.kind==="PROXIMITY_ONLY"&&L.includes(x.lobe)&&["artery","vein"].includes(x.vascular_network)&&count(i)&&i<ag.nodes_ijk.length&&count(j)&&j<v.nodes_ijk.length&&L[ag.node_lobes[i]-1]===x.lobe&&L[v.node_lobes[j]-1]===x.lobe&&Number.isFinite(x.distance_mm)&&x.distance_mm>=0&&near(x.distance_mm,dist(ag.nodes_ras_mm[i],v.nodes_ras_mm[j])),"Invalid proximity sample");if(!proximity.has(i))proximity.set(i,[]);proximity.get(i).push(x);}}catch(e){proximity=new Map();errors.push("Proximity: "+e.message);}
 return {caseId,ct,atlasSha:at.sha256,graphSha:gt.sha256,shape,spacing,networks,territory,proximity,required,errors};
}
function referenceNames(registry){const seg=registry?.taxonomy?.filter(x=>x.kind==="segmental bronchus")||[],out=[];for(const s of seg){let node=s,lobe=null;while(node){if(/^(LUL|LLL|RUL|RML|RLL)-bronchus$/.test(node.id)){lobe=node.id.slice(0,3);break;}node=registry.taxonomy.find(x=>x.id===node.parent);}if(lobe){out.push({id:s.id,name:s.name,lobe,variant:s.variant||"",kind:"segmental",segment:s.id.replace("B","S"),arterial:s.id.replace("B","A")});if(/^RB(1|2|3|4|5|6|7|8|9|10)$/.test(s.id)){const suffix=["RB6","RB10"].includes(s.id)?["a","b","c"]:["a","b"];for(const q of suffix)out.push({id:s.id+q,name:s.id+q+" · example subsegment",lobe,kind:"reference example",segment:s.id.replace("B","S"),arterial:"Parent segment supply only",variant:"Example reference nomenclature only; actual divisions vary."});}}}return out;}
function draft(model,network,branchId,label,attested,note,ref){const g=model.networks[network],b=g?.branches[branchId];req(network==="airway"&&b&&b.exact_lobe&&!b.seam&&!b.closed&&attested===true&&ref?.id===label&&ref.lobe===b.exact_lobe&&typeof note==="string"&&note.trim().length>=3&&note.length<=240,"Review requires an eligible same-lobe non-seam airway chain, reference name, CT review and rationale");return {schema:"pulmo.branch-localization-draft/1",status:"OPERATOR_PROPOSED_UNVALIDATED",case_id:model.caseId,ct_sha256:model.ct,atlas_sha256:model.atlasSha,graph_sha256:model.graphSha,source_mask_sha256:g.mask.sha256,network,branch_id:branchId,reference_label:label,reference_kind:ref.kind,lobe:b.exact_lobe,first_node:b.nodes[0],last_node:b.nodes.at(-1),first_ijk:g.nodes_ijk[b.nodes[0]],last_ijk:g.nodes_ijk[b.nodes.at(-1)],ct_review_attested:true,rationale:note.trim(),clinical_navigation_allowed:false};}
return {L,N,COL,meta,matches,contract,referenceNames,draft};
});
