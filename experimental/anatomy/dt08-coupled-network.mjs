/* DT.08.5: exact pressure solution on a resistive tree with grouped boundary
 * ports. Flow-directed perfect mixing at zero-storage junctions. Research only.
 * This implementation is independent of the case's review status/segmentation.
 */
export const LOBES=['LUL','LLL','RUL','RML','RLL'];
const check=(v,m)=>{if(!v)throw Error(m)},sum=a=>a.reduce((s,v)=>s+v,0);
const int=Number.isSafeInteger;
export const NETWORKS=['airway','artery','vein'];
export const PROFILE='DT08.5-TREE-COUPLING-REFERENCE/1';

// Native graph audit: do not infer hydraulic edges from the DT08.4 path candidates.
// This independently recounts original graph topology, not anatomical accuracy.
export function inspectNativeGraph(graph,report,source){
 check(graph?.schema==='pulmo.atlas-networks/1'&&graph.ct_sha256===report.source_ct_sha256&&graph.review==='PENDING'&&graph.clinical_navigation_allowed===false&&graph.cross_network_connectivity_inferred===false&&graph.tile_seams_connected===false,'Native graph identity/review mismatch');
 const shape=report.native_shape,a=report.voxel_to_ras_mm;
 check(JSON.stringify(graph.source_shape)===JSON.stringify(shape)&&Array.isArray(a)&&a.length===4&&graph.voxel_to_ras_mm?.length===4&&a.every((r,i)=>r.length===4&&r.every((v,j)=>Number.isFinite(v)&&Math.abs(v-graph.voxel_to_ras_mm[i]?.[j])<=1e-5)),'Graph native coordinate frame mismatch');
 for(const [key,name] of Object.entries({lobes:'lung-model/lobes.nii.gz',airway:'airway.nii.gz',artery:'atlas/artery-mask.nii.gz',vein:'atlas/vein-mask.nii.gz'})){
  const entry=source.find(v=>v.name===name);check(entry&&graph.sources?.[key]?.state==='AVAILABLE'&&graph.sources[key].sha256===entry.sha256,'Graph source mask receipt mismatch: '+key);
 }
 const rows=[];
 for(const name of NETWORKS){
  const n=graph.networks?.[name],N=n?.nodes_ijk?.length,E=n?.edges?.length;
  check(int(N)&&N>=2&&N<=100000&&int(E)&&E>=1&&E<=300000&&['nodes_ras_mm','radii_mm','degrees','seam_nodes','node_lobes'].every(k=>Array.isArray(n[k])&&n[k].length===N),'Native graph budget or arrays invalid: '+name);
  const parent=Int32Array.from({length:N},(_,i)=>i),sizes=new Int32Array(N).fill(1),degree=new Int32Array(N),seenNodes=new Set(),seenEdges=new Set();
  const root=i=>{while(parent[i]!==i){parent[i]=parent[parent[i]];i=parent[i]}return i};
  let components=N,largest=1;
  for(let i=0;i<N;i++){
   const p=n.nodes_ijk[i],xyz=n.nodes_ras_mm[i],r=n.radii_mm[i],l=n.node_lobes[i];
   check(Array.isArray(p)&&p.length===3&&p.every((v,j)=>int(v)&&v>=0&&v<shape[j])&&Array.isArray(xyz)&&xyz.length===3&&xyz.every((v,j)=>Number.isFinite(v)&&Math.abs(v-(a[j][3]+p.reduce((s,x,k)=>s+x*a[j][k],0)))<=1e-4)&&Number.isFinite(r)&&r>0&&int(l)&&l>=0&&l<=5&&typeof n.seam_nodes[i]==='boolean','Invalid node coordinates or metadata: '+name);
   const key=p.join(',');check(!seenNodes.has(key),'Duplicate native node');seenNodes.add(key);
  }
  for(const edge of n.edges){check(Array.isArray(edge)&&edge.length===2&&edge.every(i=>int(i)&&i>=0&&i<N)&&edge[0]!==edge[1],'Invalid native edge');const [u,v]=edge,k=Math.min(u,v)*N+Math.max(u,v);check(!seenEdges.has(k)&&n.nodes_ijk[u].every((x,j)=>Math.abs(x-n.nodes_ijk[v][j])<=1),'Duplicate or non-neighbor edge');seenEdges.add(k);degree[u]++;degree[v]++;let i=root(u),j=root(v);if(i!==j){if(sizes[i]<sizes[j])[i,j]=[j,i];parent[j]=i;sizes[i]+=sizes[j];largest=Math.max(largest,sizes[i]);components--;}}
  const cycles=E-N+components,terminals=Array(6).fill(0);let seams=0;
  check(cycles>=0&&n.graph_components===components&&n.cycle_rank===cycles&&degree.every((d,i)=>d===n.degrees[i]),'Native graph topology receipt mismatch: '+name);
  for(let i=0;i<N;i++){if(n.seam_nodes[i])seams++;if(degree[i]===1&&!n.seam_nodes[i])terminals[n.node_lobes[i]]++;}
  const r=report.R3?.[name];check(r?.before?.components===components&&r.before.largest_nodes===largest&&Math.abs(r.before.largest_fraction-largest/N)<1e-9&&r.original_cycle_rank===cycles&&r.candidate_cycle_rank===cycles&&int(r.added_paths)&&r.added_paths>=0&&r.after?.components===components-r.added_paths,'Refinement topology audit mismatch: '+name);
  const problems=[];if(components!==1)problems.push('DISCONNECTED');if(cycles)problems.push('CYCLES');if(seams||n.tiles?.length!==1||n.tile_seams_connected!==false)problems.push('PARTITION_OR_SEAM');if(n.state!=='REVIEW_PENDING'||n.blocked_input_voxels!==0||!(n.foreground_voxels>0)||n.skeletonized_input_voxels!==n.foreground_voxels)problems.push('SOURCE_GRAPH_INCOMPLETE');if(terminals.slice(1).some(x=>x===0))problems.push('LOBAR_TERMINAL_COVERAGE');if(terminals[0]>1)problems.push('UNASSIGNED_TERMINAL_CANDIDATES');
  rows.push({network:name,nodes:N,edges:E,components,cycles,seams,largest_fraction:largest/N,terminal_lobes:terminals.slice(1),unassigned_terminals:terminals[0],candidate_components:r.after.components,mask_paths:r.added_paths,problems});
 }
 return {schema:'pulmo.dt08.5-source-readiness/1',source_ct_sha256:report.source_ct_sha256,source_receipt_sha256:report.source_receipt_sha256,graph_sha256:source.find(x=>x.name==='atlas/network-graph.json')?.sha256,rows,topology_ready:rows.every(r=>!r.problems.length),anatomical_review:'PENDING',root_review:'NOT_ATTESTED',distal_pair_review:'NOT_ATTESTED',independent_physiology:'NOT_ESTABLISHED',source_coupling_allowed:false,clinical_validated:false,source_paths_used_as_edges:false};
}

/* Build rooted acyclic topology (no silent removal of subgraphs/edges). The
 * supplied boundary port for every leaf is an explicit assumption. All five
 * distal groups and inlet required; multiple leaves may share one port. */
export function makeTree(port,edges){
 const n=port.length;check(n>=7&&n<=100000&&port.every(x=>int(x)&&x>=-1&&x<=5)&&[0,1,2,3,4,5].every(p=>port.includes(p))&&port.filter(p=>p===0).length===1&&edges.length===n-1,'Complete rooted six-port tree required');
 const adjacency=Array.from({length:n},()=>[]);for(let i=0;i<edges.length;i++){const e=edges[i];check(e.length===2&&e.every(x=>int(x)&&x>=0&&x<n)&&e[0]!==e[1],'Invalid edge');adjacency[e[0]].push([e[1],i]);adjacency[e[1]].push([e[0],i]);}
 check(port.every((p,i)=>(p>=0)===(adjacency[i].length===1)),'Every leaf must be a reviewed boundary and internal nodes must be junctions');
 const root=port.indexOf(0),parent=new Int32Array(n).fill(-2),pe=new Int32Array(n).fill(-1),order=[root];parent[root]=-1;
 for(let k=0;k<order.length;k++){const u=order[k];for(const [v,i] of adjacency[u]){if(v===parent[u])continue;check(parent[v]===-2,'Cycle or duplicated edge');parent[v]=u;pe[v]=i;order.push(v);}}
 check(order.length===n,'Disconnected tree');
 // Each internal node's descendants are summarized as an equivalent
 // conductance and Thevenin pressure; then back-substitution recovers all node pressures.
 function solve(pressures,resistances){
  check(pressures.length===6&&pressures.every(Number.isFinite)&&resistances.length===edges.length&&resistances.every(x=>Number.isFinite(x)&&x>0),'Invalid pressure/resistance inputs');
  const g=new Float64Array(n),b=new Float64Array(n),p=new Float64Array(n),out=new Float64Array(6),q=new Float64Array(edges.length);
  for(let k=n-1;k>0;k--){const u=order[k],par=parent[u],R=resistances[pe[u]];
   if(port[u]>=0){g[u]=1/R;b[u]=g[u]*pressures[port[u]];}
   else{check(g[u]>0&&Number.isFinite(g[u])&&Number.isFinite(b[u]),'Singular branch');const denom=1+R*g[u];g[u]/=denom;b[u]/=denom;}
   g[par]+=g[u];b[par]+=b[u];
  }
  p[root]=pressures[0];for(let k=1;k<n;k++){const u=order[k],par=parent[u],R=resistances[pe[u]];p[u]=port[u]>=0?pressures[port[u]]:p[par]+R*(b[u]-g[u]*p[par]);}
  const net=new Float64Array(n),outgoing=Array.from({length:n},()=>[]);
  let max=0,power=0;for(let i=0;i<edges.length;i++){const [u,v]=edges[i],f=(p[u]-p[v])/resistances[i];check(Number.isFinite(f),'Nonfinite flow');q[i]=f;max=Math.max(max,Math.abs(f));net[u]+=f;net[v]-=f;power+=f*f*resistances[i];if(f>0){outgoing[u].push([v,f]);}if(f<0){outgoing[v].push([u,-f]);}}
  let residual=0;for(let i=0;i<n;i++){if(port[i]>=0)out[port[i]]+=net[i];else residual=Math.max(residual,Math.abs(net[i]));}
  const tol=Math.max(1e-12,max*1e-8),boundaryResidual=Math.abs(sum(out));check(residual<=tol&&boundaryResidual<=tol*n,'Junction conservation failed');
  const expectedPower=sum(out.map((f,i)=>f*(pressures[i]-pressures[0])));check(Math.abs(power-expectedPower)<=Math.max(1e-10,power*1e-7),'Pressure power identity failed');
  // Passive mixing: propagate each originating port's flow fractions in
  // decreasing pressure order. No storage, no artificial inter-port source.
  const mix=Array.from({length:n},()=>new Float64Array(6)),links=Array.from({length:6},()=>new Float64Array(6));
  const sorted=Array.from({length:n},(_,i)=>i).sort((i,j)=>p[j]-p[i]);
  for(const u of sorted){if(port[u]>=0){if(net[u]>0)mix[u][port[u]]=1;else if(net[u]<0)for(let k=0;k<6;k++)links[k][port[u]]+=mix[u][k];}
   else{const tot=sum(mix[u]);if(tot>0)for(let k=0;k<6;k++)mix[u][k]/=tot;}
   for(const [v,f] of outgoing[u])for(let k=0;k<6;k++)mix[v][k]+=f*mix[u][k];
  }
  const transfers=[];let transportResidual=0;for(let i=0;i<6;i++)for(let j=0;j<6;j++)if(links[i][j]>0){check(i!==j,'Same pressure port cannot transfer to itself');transfers.push([i,j,links[i][j]]);}
  for(let i=0;i<6;i++){const delta=sum(links[i])-sum(links.map(r=>r[i]));transportResidual=Math.max(transportResidual,Math.abs(delta-out[i]));}
  check(transportResidual<=tol*n,'Mixing conservation failed');
  return {out:Array.from(out),transfers,pressure:Array.from(p),flow:Array.from(q),residual,boundaryResidual,transportResidual,power};
 }
 return Object.freeze({solve});
}
// Manufactured star. The shared trunks are deliberate reference assumptions,
// NOT derived from CT and not anatomical diameters. Air: cmH2O/(L/s);
// blood: mmHg/(mL/s). The two vascular trees remain independent.
export function referenceNetwork(){
 const tree=makeTree([0,-1,1,2,3,4,5],[[0,1],[1,2],[1,3],[1,4],[1,5],[1,6]]);
 const audit={max_air_junction_residual_L_s:0,max_blood_junction_residual_ml_s:0,max_air_mixing_residual_L_s:0,max_blood_mixing_residual_ml_s:0,max_air_boundary_residual_L_s:0,max_blood_boundary_residual_ml_s:0};
 function record(r,kind){const unit=kind==='air'?'L_s':'ml_s';for(const [key,v] of [['junction',r.residual],['mixing',r.transportResidual],['boundary',r.boundaryResidual]]){const k='max_'+kind+'_'+key+'_residual_'+unit;audit[k]=Math.max(audit[k],v)}}
 return {profile:PROFILE,origin:'MANUFACTURED_REFERENCE_ONLY',audit,air(p,r){const v=tree.solve([0,...p],[.7,...r]);record(v,'air');return {q:v.out.slice(1).map(x=>-x),tr:v.pressure[1],transfers:v.transfers};},blood(pa,la,cap,ra,rv){const a=tree.solve([pa,...cap],[.002,...ra]),v=tree.solve([la,...cap],[.002,...rv]);record(a,'blood');record(v,'blood');const map=(t,root)=>t.map(([i,j,q])=>[i===0?root:i+5,j===0?root:j+5,q]);return {edges:[...map(a.transfers,1),...map(v.transfers,2)],flows:cap.map((_,j)=>[-a.out[j+1],v.out[j+1]])};}};
}
