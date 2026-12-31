/* A5.5: bounded, source-linked manual candidate correction; never modifies native masks or admitted graph. */
(function(root){'use strict';
const G=root.PulmoSegGraph,L=G.lattice,need=(x,m)=>{if(!x)throw Error(m)},same=(a,b)=>JSON.stringify(a)===JSON.stringify(b),prod=d=>d.reduce((a,b)=>a*b,1),dist=(a,b,sp)=>Math.hypot(...a.map((v,i)=>(v-b[i])*sp[i])),face=(a,b)=>a.reduce((s,v,i)=>s+Math.abs(v-b[i]),0)===1,link=(a,b)=>Math.min(a,b)+':'+Math.max(a,b);
async function source(input){
 const {dims,affine,mask,graph,ctSha,baseSha,version,structure}=input,sp=L.geometry(dims,affine),n=prod(dims);
 need(mask instanceof Uint8Array&&mask.length===Math.ceil(n/8)&&(! (n%8)||!(mask.at(-1)>>(n%8))),'Invalid packed native mask');
 need(L.isHash(ctSha)&&L.isHash(baseSha)&&Number.isSafeInteger(version)&&version>=0&&G.kinds.includes(structure),'Exact source and session revision required');
 const r=graph?.report;need(r?.graph_integrity_pass===true&&r.topology_candidate_pass!==false&&r.structure===structure&&r.source_ct_sha256===ctSha&&r.base_mask_sha256===baseSha&&same(r.source_dimensions,dims)&&same(r.voxel_to_ras_mm,affine),'Graph not current or graph integrity withheld');
 const digest=await L.sha(mask);need(digest===r.packed_mask_sha256,'Graph is stale against current mask');
 need(graph.graph_sha256===await L.jsonHash({nodes:graph.nodes,edges:graph.edges,report:r}),'Graph checksum mismatch');
 const nodes=new Map(),edges=new Map(),occupied=new Map(),links=new Set(),degree=new Map();
 const inside=p=>L.inside(p,dims)&&L.bit(mask,L.idx(p,dims));
 for(const node of graph.nodes){need(!nodes.has(node.id)&&inside(node.voxel),'Invalid graph node');const i=L.idx(node.voxel,dims);need(!occupied.has(i),'Duplicate graph node voxel');nodes.set(node.id,node);occupied.set(i,{node:node.id});degree.set(node.id,0);}
 let points=0;
 for(const edge of graph.edges){const p=edge.voxel_path,a=nodes.get(edge.from),b=nodes.get(edge.to);need(!edges.has(edge.id)&&a&&b&&p?.length>=2&&same(p[0],a.voxel)&&same(p.at(-1),b.voxel),'Invalid branch endpoints');edges.set(edge.id,edge);degree.set(edge.from,degree.get(edge.from)+1);degree.set(edge.to,degree.get(edge.to)+1);
  for(let j=0;j<p.length;j++){need(++points<=50000&&inside(p[j]),'Graph exceeds audit bound or leaves mask');const i=L.idx(p[j],dims);if(j>0&&j<p.length-1){need(!occupied.has(i),'Unreported graph intersection');occupied.set(i,{edge:edge.id,index:j});}if(j){const k=L.idx(p[j-1],dims),key=link(i,k);need(face(p[j],p[j-1])&&!links.has(key),'Duplicate or non-face graph link');links.add(key);}}
 }
 for(const [id,node] of nodes)need(degree.get(id)===node.degree,'Graph degree mismatch');
 return {sp,n,nodes,edges,occupied,links,identity:{source_ct_sha256:ctSha,base_mask_sha256:baseSha,packed_mask_sha256:digest,session_revision:version,structure,graph_sha256:graph.graph_sha256,source_dimensions:dims,voxel_to_ras_mm:affine}};
}
async function receipt(body){return {...body,receipt_sha256:await L.jsonHash(body)};}
async function propose(input){
 const {dims,affine,mask,branchId,startIndex,endIndex,waypoint,corridorMm}=input,s=await source(input),{sp}=s,e=s.edges.get(branchId);
 need(e&&e.from!==e.to,'Select an open branch; closed-loop correction is not supported');
 need(Number.isInteger(startIndex)&&Number.isInteger(endIndex)&&startIndex>=0&&endIndex<e.voxel_path.length&&endIndex-startIndex>=2&&endIndex-startIndex<=128,'Select two ordered anchors, separated by 2–128 native links');
 need([1,2,3,4].includes(corridorMm)&&L.inside(waypoint,dims)&&L.bit(mask,L.idx(waypoint,dims)),'Waypoint must be an exact foreground voxel; corridor 1–4 mm');
 const original=e.voxel_path.slice(startIndex,endIndex+1),a=original[0],b=original.at(-1),len=p=>p.slice(1).reduce((t,v,i)=>t+dist(v,p[i],sp),0),oldLength=len(original);
 need(oldLength<=80&&!same(waypoint,a)&&!same(waypoint,b),'Choose a segment ≤80 mm and waypoint distinct from anchors');
 const lo=sp.map((v,j)=>Math.max(0,Math.min(...original.map(p=>p[j]))-Math.ceil(corridorMm/v))),hi=sp.map((v,j)=>Math.min(dims[j]-1,Math.max(...original.map(p=>p[j]))+Math.ceil(corridorMm/v))),shape=hi.map((v,j)=>v-lo[j]+1),N=prod(shape);
 need(N<=180000,'Correction ROI exceeds 180,000 voxels; shorten the segment or corridor');
 const local=p=>L.idx(p.map((v,j)=>v-lo[j]),shape),native=i=>L.coord(i,shape).map((v,j)=>v+lo[j]),within=p=>p.every((v,j)=>v>=lo[j]&&v<=hi[j]),ai=local(a),bi=local(b);
 need(within(waypoint),'Waypoint outside correction corridor');
 const wi=local(waypoint),ref=new Uint8Array(N).fill(1);for(const p of original)ref[local(p)]=0;
 const deviation=G.edt(ref,shape,sp),allowed=new Uint8Array(N),oldInterior=new Set(original.slice(1,-1).map(p=>L.idx(p,dims))),fixed=new Set([...s.occupied.keys()].filter(i=>!oldInterior.has(i)));
 const aNative=L.idx(a,dims),bNative=L.idx(b,dims);
 for(let i=0;i<N;i++){const p=native(i),ni=L.idx(p,dims);if(deviation[i]<=corridorMm**2+1e-8&&L.bit(mask,ni)&&(!fixed.has(ni)||ni===aNative||ni===bNative))allowed[i]=1;}
 need(allowed[wi],'Waypoint outside permitted lumen corridor or on another fixed branch');
 // Distances are clipped at 3 mm. Include a physical halo so artificial ROI borders cannot lower them.
 const pad=sp.map(v=>Math.ceil(3/v)),pl=lo.map((v,j)=>Math.max(0,v-pad[j])),ph=hi.map((v,j)=>Math.min(dims[j]-1,v+pad[j])),ps=ph.map((v,j)=>v-pl[j]+1),pn=prod(ps);need(pn<=2000000,'Clearance halo exceeds 2 million native voxels');
 const binary=new Uint8Array(pn);for(let i=0;i<pn;i++){const p=L.coord(i,ps).map((v,j)=>v+pl[j]);binary[i]=L.bit(mask,L.idx(p,dims));}
 const edt=G.edt(binary,ps,sp),clearance=new Float32Array(N);for(let i=0;i<N;i++){const p=native(i),j=L.idx(p.map((v,k)=>v-pl[k]),ps);clearance[i]=Math.min(3,Math.sqrt(edt[j]),...p.map((v,k)=>Math.min(v+1,dims[k]-v)*sp[k]));}
 function route(start,end,blocked){const cost=new Float64Array(N).fill(Infinity),prev=new Int32Array(N).fill(-1),q=L.heap();cost[start]=0;q.push([0,start]);while(q.size){const [c,i]=q.pop();if(c!==cost[i])continue;if(i===end)break;L.for6(i,shape,(j,axis)=>{if(!allowed[j]||blocked.has(j))return;const r=Math.max(Math.min(...sp)*.5,Math.min(clearance[i],clearance[j])),next=c+sp[axis]*(1+(.75/r)**2);if(next+1e-10<cost[j]){cost[j]=next;prev[j]=i;q.push([next,j]);}});}
  need(Number.isFinite(cost[end]),'No permitted face-connected route through waypoint; choose another point or corridor');const p=[end];while(p.at(-1)!==start){need(prev[p.at(-1)]>=0,'Broken route');p.push(prev[p.at(-1)]);}return p.reverse();}
 const first=route(ai,wi,new Set([bi])),blocked=new Set(first.slice(0,-1));for(const i of first.slice(0,-1))L.for6(i,shape,j=>{if(j!==wi)blocked.add(j);});let second;try{second=route(wi,bi,blocked);}catch{second=route(wi,bi,new Set(first.slice(0,-1)));}const path=[...first,...second.slice(1)].map(native),newLength=len(path);
 need(newLength<=Math.max(oldLength*1.5,oldLength+2)+1e-8,'Candidate exceeds length budget; use smaller correction');
 const ns=path.map(p=>L.idx(p,dims));need(new Set(ns).size===ns.length&&path.every((p,i)=>!i||face(p,path[i-1]))&&path.some(p=>same(p,waypoint)),'Candidate integrity failed');
 // Audit face contacts to the fixed graph and nonconsecutive self-contacts, relative to original.
 function contacts(p){const ids=p.map(v=>L.idx(v,dims)),pos=new Map(ids.map((v,i)=>[v,i])),extra=new Set();for(let j=1;j<ids.length-1;j++)L.for6(ids[j],dims,k=>{if(fixed.has(k)&&k!==ids[j-1]&&k!==ids[j+1]||pos.has(k)&&Math.abs(pos.get(k)-j)>1)extra.add(link(ids[j],k));});return extra;}
 const oldContacts=contacts(original),newContacts=contacts(path),introduced=[...newContacts].filter(k=>!oldContacts.has(k)),stats=p=>{const c=p.map(v=>clearance[local(v)]);return {point_count:p.length,length_mm:len(p),bounded_center_clearance_min_mm:Math.min(...c),bounded_center_clearance_mean_mm:c.reduce((x,y)=>x+y,0)/c.length};};
 return receipt({schema:'pulmosimu.guided-centerline-candidate/1',identity:s.identity,selection:{branch_id:branchId,start_index:startIndex,end_index:endIndex,waypoint_voxel:waypoint,corridor_mm:corridorMm},original_voxel_path:original,candidate_voxel_path:path,candidate_ras_path_mm:path.map(p=>affine.slice(0,3).map(r=>r[0]*p[0]+r[1]*p[1]+r[2]*p[2]+r[3])),metrics:{original:stats(original),candidate:stats(path),max_center_deviation_mm:Math.sqrt(Math.max(...path.map(p=>deviation[local(p)]))),new_extra_face_contacts:introduced.length,old_extra_face_contacts:oldContacts.size,candidate_extra_face_contacts:newContacts.size},status:same(original,path)?'UNCHANGED':introduced.length?'WITHHELD_NEW_FACE_CONTACT':'GUIDED_REVIEW_REQUIRED',mask_modified:false,graph_modified:false,simulation_admission:'WITHHELD',limitations:['Bounded native 6-neighbour route through explicit waypoint; sequential search may reject a feasible alternate path.','Clearance to background voxel centers clipped at 3 mm; CT exterior conservatively treated as background. Not validated lumen radius.','Anchors and all other graph vertices fixed; no mask writes, topology recertification or hydraulic promotion.']});
}
async function junction(input){
 const s=await source(input),node=s.nodes.get(input.nodeId);need(node&&node.degree>=3,'Select an actual graph junction');
 const {sp}=s,incident=[];for(const e of s.edges.values()){const sides=[];if(e.from===node.id)sides.push(e.voxel_path);if(e.to===node.id)sides.push([...e.voxel_path].reverse());for(const p of sides){let length=0,j=0;while(j<p.length-1&&length<3){length+=dist(p[j],p[j+1],sp);j++;}const ras=p[j].map((v,k)=>v-node.voxel[k]),v=input.affine.slice(0,3).map(r=>r[0]*ras[0]+r[1]*ras[1]+r[2]*ras[2]),norm=Math.hypot(...v);incident.push({branch_id:e.id,sample_voxel:p[j],sample_path_length_mm:length,branch_length_mm:e.length_mm,direction_ras:norm>0?v.map(x=>x/norm):null,closed_loop:e.from===e.to});}}
 const angles=[];for(let i=0;i<incident.length;i++)for(let j=i+1;j<incident.length;j++){const a=incident[i].direction_ras,b=incident[j].direction_ras;angles.push({incidence_a:i,incidence_b:j,angle_deg:a&&b?Math.acos(Math.max(-1,Math.min(1,a.reduce((x,v,k)=>x+v*b[k],0))))*180/Math.PI:null});}
 const nearby=[...s.nodes.values()].filter(n=>n.id!==node.id&&n.degree>=3&&dist(n.voxel,node.voxel,sp)<=3).map(n=>({node_id:n.id,distance_mm:dist(n.voxel,node.voxel,sp)}));
 return receipt({schema:'pulmosimu.junction-review/1',identity:s.identity,node:{id:node.id,voxel:node.voxel,degree:node.degree},incident,angles,nearby_junctions:nearby,findings:{short_incident_branches:incident.filter(x=>x.branch_length_mm<3).length,acute_pairs_below_25deg:angles.filter(x=>x.angle_deg!==null&&x.angle_deg<25).length,unresolved_directions:incident.filter(x=>!x.direction_ras).length},status:'JUNCTION_REVIEW_REQUIRED',simulation_admission:'WITHHELD',limitations:['Directions sampled outward along 3 mm native chain (or shorter branch); discrete angle is a screening measurement, not anatomically calibrated.','No automatic merging, branch labels, junction relocation or graph changes.']});
}
async function verify(r,input){const {receipt_sha256,...body}=r;need(await L.jsonHash(body)===receipt_sha256,'Receipt checksum mismatch');const replay=r.schema==='pulmosimu.guided-centerline-candidate/1'?await propose({...input,branchId:r.selection.branch_id,startIndex:r.selection.start_index,endIndex:r.selection.end_index,waypoint:r.selection.waypoint_voxel,corridorMm:r.selection.corridor_mm}):r.schema==='pulmosimu.junction-review/1'?await junction({...input,nodeId:r.node.id}):null;need(replay?.receipt_sha256===receipt_sha256,'Receipt differs from exact current source or canonical replay');return true;}
root.PulmoCenterlineRefinement=Object.freeze({propose,junction,verify,source});
})(typeof window!=='undefined'?window:globalThis);
