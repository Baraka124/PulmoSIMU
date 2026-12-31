/* A5.6b: ordered waypoint and junction relocation candidates; immutable source. */
(function(root){'use strict';
const G=root.PulmoSegGraph,L=G.lattice,C=root.PulmoCenterlineRefinement,R=root.PulmoReviewedCenterline;
const need=(v,m)=>{if(!v)throw Error(m)},same=(a,b)=>JSON.stringify(a)===JSON.stringify(b),dist=(a,b,sp)=>Math.hypot(...a.map((v,k)=>(v-b[k])*sp[k])),length=(p,sp)=>p.slice(1).reduce((s,v,i)=>s+dist(v,p[i],sp),0),prod=a=>a.reduce((s,v)=>s*v,1);
const schema='pulmosimu.joint-centerline-candidate/1';
async function propose(input){
 const {dims,mask,affine,graph,corridorMm,mode}=input,s=await C.source(input),sp=s.sp,idx=p=>L.idx(p,dims),inside=p=>L.inside(p,dims)&&L.bit(mask,idx(p)),nodes=graph.nodes.map(n=>({id:n.id,voxel:n.voxel.slice(),degree:n.degree,role:n.role})),original=graph.edges.map(e=>({id:e.id,from:e.from,to:e.to,voxel_path:e.voxel_path})),after=original.map(e=>({...e})),jobs=[],removed=new Set(),fixed=new Set(s.occupied.keys());
 need([1,2,3,4].includes(corridorMm),'Corridor must be 1–4 mm');
 let selection;
 if(mode==='waypoints'){
  const e=s.edges.get(input.branchId),a=input.startIndex,b=input.endIndex,w=input.waypoints;
  need(e&&e.from!==e.to&&Number.isInteger(a)&&Number.isInteger(b)&&a>=0&&b<e.voxel_path.length&&b-a>=2&&b-a<=128,'Select ordered anchors on an open branch (2–128 links)');
  need(Array.isArray(w)&&w.length>=2&&w.length<=6&&w.every(inside),'Choose 2–6 foreground waypoints');
  const old=e.voxel_path.slice(a,b+1);need(length(old,sp)<=80,'Original interval exceeds 80 mm');
  for(const p of old.slice(1,-1))removed.add(idx(p));
  jobs.push({edge:e,old,targets:[old[0],...w,old.at(-1)],a,b,reversed:false});
  selection={mode,branch_id:e.id,start_index:a,end_index:b,waypoint_voxels:w,corridor_mm:corridorMm};
 }else if(mode==='junction'){
  const n=s.nodes.get(input.nodeId),target=input.targetVoxel,arm=input.armMm;
  need(n&&n.degree>=3&&n.degree<=6&&n.role!=='user-root','Select a non-root junction of degree 3–6');need(inside(target)&&!same(target,n.voxel)&&dist(target,n.voxel,sp)<=corridorMm,'Junction target must be distinct foreground within the corridor');
  need([4,6,8,10].includes(arm),'Select an incident arm length of 4, 6, 8 or 10 mm');
  for(const e of s.edges.values()){
   if(e.from!==n.id&&e.to!==n.id)continue;need(e.from!==e.to,'Closed-loop junction incidence is not supported');
   const rev=e.to===n.id,p=rev?[...e.voxel_path].reverse():e.voxel_path;let k=0,mm=0;while(k<p.length-1&&mm<arm){mm+=dist(p[k],p[k+1],sp);k++;}
   need(k>=2&&k<=128&&mm<=80,'Incident arm is too short or exceeds editing budget');
   const old=p.slice(0,k+1);for(const v of old.slice(0,-1))removed.add(idx(v));jobs.push({edge:e,old,targets:[target,old.at(-1)],a:0,b:k,reversed:rev,oriented:p});
  }
  need(jobs.length===n.degree,'Junction incident branches do not match degree');nodes.find(v=>v.id===n.id).voxel=target.slice();selection={mode,node_id:n.id,target_voxel:target,arm_mm:arm,corridor_mm:corridorMm};
 }else throw Error('Unsupported joint edit mode');
 for(const i of removed)fixed.delete(i);
 // Fixed graph cannot be occupied by any new interior, including another arm's anchor.
 if(mode==='junction')need(!fixed.has(idx(input.targetVoxel)),'Target intersects fixed graph');
 const claimed=new Set(),edits=[];
 for(const j of jobs){
  const old=j.old,targets=j.targets,originalLength=length(old,sp),lo=sp.map((d,k)=>Math.max(0,Math.min(...old.map(p=>p[k]))-Math.ceil(corridorMm/d))),hi=sp.map((d,k)=>Math.min(dims[k]-1,Math.max(...old.map(p=>p[k]))+Math.ceil(corridorMm/d))),shape=hi.map((x,k)=>x-lo[k]+1),N=prod(shape);
  need(N<=180000,'Arm ROI exceeds 180,000 native voxels');
  const bound=p=>p.every((v,k)=>v>=lo[k]&&v<=hi[k]),local=p=>L.idx(p.map((v,k)=>v-lo[k]),shape),native=i=>L.coord(i,shape).map((v,k)=>v+lo[k]);
  need(targets.every(p=>inside(p)&&bound(p))&&new Set(targets.map(idx)).size===targets.length,'Targets must be distinct foreground points within the arm box');
  const ref=new Uint8Array(N).fill(1);for(const p of old)ref[local(p)]=0;
  const deviation=G.edt(ref,shape,sp),allowed=new Uint8Array(N),a=idx(targets[0]),b=idx(targets.at(-1));
  const preferred=mode==='junction'?old.map((v,k)=>v.map((x,h)=>x+(targets[0][h]-old[0][h])*(1-k/(old.length-1)))):null;
  for(let i=0;i<N;i++){const p=native(i),ni=idx(p);if(!inside(p)||deviation[i]>corridorMm*corridorMm+1e-8||((fixed.has(ni)||claimed.has(ni))&&ni!==a&&ni!==b))continue;
   if(mode==='junction'&&ni!==a&&ni!==b){let contact=false;L.for6(ni,dims,n=>{if((claimed.has(n)||fixed.has(n))&&n!==b)contact=true;});if(contact)continue;}allowed[i]=1;}
  const t=targets.map(local);need(t.every(i=>allowed[i]),'Target lies outside permitted lumen corridor or meets fixed graph');
  const visited=new Set(),path=[];
  for(let k=1;k<t.length;k++){
   const start=t[k-1],end=t[k],future=new Set(t.slice(k+1)),cost=new Float64Array(N).fill(Infinity),prev=new Int32Array(N).fill(-1),q=L.heap();cost[start]=0;q.push([0,start]);
   while(q.size){const [c,i]=q.pop();if(c!==cost[i])continue;if(i===end)break;L.for6(i,shape,(n,axis)=>{if(!allowed[n]||visited.has(n)||future.has(n))return;const preference=preferred?Math.min(...preferred.map(v=>dist(v,native(n),sp)**2)):deviation[n];const next=c+sp[axis]*(1+(preferred?3:.25)*preference/(corridorMm*corridorMm));if(next+1e-10<cost[n]){cost[n]=next;prev[n]=i;q.push([next,n]);}});}
   need(Number.isFinite(cost[end]),'No simple permitted ordered route; adjust anchors, targets or corridor');
   const chain=[end];while(chain.at(-1)!==start){need(prev[chain.at(-1)]>=0,'Broken route');chain.push(prev[chain.at(-1)]);}chain.reverse();
   for(const v of chain.slice(0,-1))visited.add(v);path.push(...(k===1?chain:chain.slice(1)));
  }
  const route=path.map(native),newLength=length(route,sp);need(newLength<=Math.max(originalLength*1.5,originalLength+2)+1e-8,'Candidate exceeds bounded arm length');
  need(new Set(route.map(idx)).size===route.length,'Candidate repeats an occupied voxel');
  for(const v of route.slice(1,-1))claimed.add(idx(v));
  let p;if(mode==='waypoints')p=[...j.edge.voxel_path.slice(0,j.a),...route,...j.edge.voxel_path.slice(j.b+1)];else{p=[...route,...j.oriented.slice(j.b+1)];if(j.reversed)p.reverse();}
  after.find(e=>e.id===j.edge.id).voxel_path=p;
  edits.push({branch_id:j.edge.id,original_voxel_path:old,candidate_voxel_path:route,original_length_mm:originalLength,candidate_length_mm:newLength,max_deviation_mm:Math.sqrt(Math.max(...path.map(i=>deviation[i])))});
 }
 need(edits.some(e=>!same(e.original_voxel_path,e.candidate_voxel_path)),'Route is unchanged');
 const sourceNodes=graph.nodes.map(n=>({id:n.id,voxel:n.voxel,degree:n.degree,role:n.role})),before=R.auditGraph(sourceNodes,original,dims,mask,sp),next=R.auditGraph(nodes,after,dims,mask,sp),a=before.report,b=next.report,newContacts=[...next.extra].filter(k=>!before.extra.has(k)),removedContacts=[...before.extra].filter(k=>!next.extra.has(k));
 need(a.connected_components===b.connected_components&&a.cycle_rank===b.cycle_rank&&same(a.degree_signature,b.degree_signature)&&a.induced_connected_components===b.induced_connected_components&&a.induced_cycle_rank===b.induced_cycle_rank&&newContacts.length===0&&removedContacts.length===0,'Joint topology withheld: declared or induced face contacts changed');
 const r={schema,identity:s.identity,selection,edits,topology:{before:a,after:b,new_extra_face_contacts:0,removed_extra_face_contacts:0,mask_topology_recertified:false},derived_path_set:{schema:'pulmosimu.joint-path-set/1',nodes,edges:after.map(e=>({...e,ras_path_mm:e.voxel_path.map(p=>affine.slice(0,3).map(row=>row[0]*p[0]+row[1]*p[1]+row[2]*p[2]+row[3])),length_mm:length(e.voxel_path,sp)}))},status:'JOINT_CANDIDATE_REVIEW_REQUIRED',source_graph_modified:false,mask_modified:false,simulation_admission:'WITHHELD',limitations:['Deterministic sequential route search may reject feasible alternatives; no merge or automatic graph promotion.','Relative declared and induced face graph checks only; no anatomical validation, mask topology or radius inference.','Junction relocation excludes root, closed-loop incidence, and degree >6.']};r.receipt_sha256=await L.jsonHash(r);return r;
}
async function retain(input){const p=input.proposal;need(input.reviewed===true&&typeof input.note==='string'&&input.note.length<=500,'Explicit review and a note of 500 characters or fewer required');need(p?.schema===schema,'Invalid joint proposal');const {receipt_sha256,...body}=p;need(await L.jsonHash(body)===receipt_sha256,'Proposal checksum mismatch');const s=p.selection,r=await propose({...input,mode:s.mode,corridorMm:s.corridor_mm,branchId:s.branch_id,startIndex:s.start_index,endIndex:s.end_index,waypoints:s.waypoint_voxels,nodeId:s.node_id,targetVoxel:s.target_voxel,armMm:s.arm_mm});need(r.receipt_sha256===receipt_sha256,'Joint proposal differs from exact current source or canonical replay');const result={schema:'pulmosimu.reviewed-joint-centerline/1',proposal:r,review:{acknowledged:true,note:input.note,independent_reviewer_verified:false},status:'RETAINED_JOINT_REVIEW_CANDIDATE',simulation_admission:'WITHHELD'};result.revision_sha256=await L.jsonHash(result);return result;}
async function reopen(input){const r=input.revision;need(r?.schema==='pulmosimu.reviewed-joint-centerline/1'&&r.review?.acknowledged===true,'Invalid reviewed joint receipt');const {revision_sha256,...body}=r;need(await L.jsonHash(body)===revision_sha256,'Revision checksum mismatch');const result=await retain({...input,version:r.proposal.identity.session_revision,proposal:r.proposal,reviewed:true,note:r.review.note});need(result.revision_sha256===revision_sha256,'Joint receipt differs from canonical replay');return result;}
root.PulmoJointCenterline=Object.freeze({propose,retain,reopen});
})(typeof window!=='undefined'?window:globalThis);
