/* DT.08.7-A4.1: bounded triangle-pair contact audit in native RAS.
   Positive findings are candidate geometry review, not clinical collisions.
   No continuous collision detection or solid-volume containment inference. */
(function(root){
'use strict';
const {sha,jsonHash,isHash}=root.PulmoSegGraph.lattice,need=(x,m)=>{if(!x)throw Error(m)};
const EPS=1e-4,PARALLEL=1e-8,MAX_TRI=40000,MAX_NARROW=1200000,MAX_NODES=2000000,MAX_WITNESSES=240;
const sub=(a,b)=>a.map((v,i)=>v-b[i]),add=(a,b)=>a.map((v,i)=>v+b[i]),mul=(a,s)=>a.map(v=>v*s),dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0),cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]],norm=a=>Math.hypot(...a),lerp=(a,b,t)=>a.map((v,i)=>v+(b[i]-v)*t),mean=a=>a[0].map((_,k)=>a.reduce((s,p)=>s+p[k],0)/a.length),xyz=(a,i)=>[a[3*i],a[3*i+1],a[3*i+2]],bytes=a=>new Uint8Array(a.buffer,a.byteOffset,a.byteLength);
const normal=t=>{const n=cross(sub(t[1],t[0]),sub(t[2],t[0])),l=norm(n);return l>1e-12?mul(n,1/l):null;};
const separated=d=>d.every(x=>x>EPS)||d.every(x=>x< -EPS);
function unique(a){const out=[];for(const p of a)if(!out.some(q=>norm(sub(p,q))<=EPS*.25))out.push(p);return out;}
function section(t,d){const out=[];for(let i=0;i<3;i++){const j=(i+1)%3;if(Math.abs(d[i])<=EPS)out.push(t[i]);if(d[i]>EPS&&d[j]<-EPS||d[i]<-EPS&&d[j]>EPS)out.push(lerp(t[i],t[j],d[i]/(d[i]-d[j])));}return unique(out);}
function coplanar(a,b,n){
 const drop=n.map(Math.abs).indexOf(Math.max(...n.map(Math.abs))),ax=[0,1,2].filter(i=>i!==drop),area=(p,q,r)=>(q[ax[0]]-p[ax[0]])*(r[ax[1]]-p[ax[1]])-(q[ax[1]]-p[ax[1]])*(r[ax[0]]-p[ax[0]]),orient=Math.sign(area(...b));if(!orient)return {kind:'AMBIGUOUS_NUMERICAL',points:[mean(a)]};
 let poly=a.slice();for(let j=0;j<3;j++){const p=b[j],q=b[(j+1)%3],edge=Math.hypot(q[ax[0]]-p[ax[0]],q[ax[1]]-p[ax[1]]);if(edge<1e-12)return {kind:'AMBIGUOUS_NUMERICAL',points:[mean(a)]};const dist=v=>orient*area(p,q,v)/edge;const next=[];for(let i=0;i<poly.length;i++){const v=poly[i],w=poly[(i+1)%poly.length],dv=dist(v),dw=dist(w),iv=dv>=-EPS,iw=dw>=-EPS;if(iv)next.push(v);if(iv!==iw){const f=Math.max(0,Math.min(1,dv/(dv-dw)));next.push(lerp(v,w,f));}}poly=unique(next);if(!poly.length)return null;}
 let sum=0;for(let i=1;i+1<poly.length;i++)sum+=area(poly[0],poly[i],poly[i+1])/2;
 const projected=Math.abs(sum),extent=Math.max(...a.map((p,i)=>norm(sub(p,a[(i+1)%3]))),...b.map((p,i)=>norm(sub(p,b[(i+1)%3]))));
 // Ignore only tolerance-scale polygon area as boundary contact, never a clear overlap.
 return {kind:projected>EPS*Math.max(extent,EPS)*2?'COPLANAR_AREA_OVERLAP':'POINT_OR_EDGE_CONTACT',points:poly};
}
function triangleContact(a,b){
 const na=normal(a),nb=normal(b);if(!na||!nb)return {kind:'AMBIGUOUS_NUMERICAL',points:[mean(a)]};
 const da=a.map(p=>dot(sub(p,b[0]),nb)),db=b.map(p=>dot(sub(p,a[0]),na));if(separated(da)||separated(db))return null;
 const direction=cross(na,nb),len=norm(direction);
 // Float32 displacement interpolation can perturb nominally coplanar face normals.
 // If both triangles are within the physical plane tolerance and near parallel,
 // use the projected polygon instead of an ill-conditioned 1D line interval.
 if(len<=1e-4&&da.every(x=>Math.abs(x)<=EPS)&&db.every(x=>Math.abs(x)<=EPS))return coplanar(a,b,na);
 if(len<PARALLEL)return {kind:'AMBIGUOUS_NUMERICAL',points:[mean(a)]};
 const pa=section(a,da),pb=section(b,db);if(!pa.length||!pb.length)return {kind:'AMBIGUOUS_NUMERICAL',points:[mean(a)]};
 const axis=mul(direction,1/len),origin=a[0],proj=p=>dot(sub(p,origin),axis),sa=pa.map(proj),sb=pb.map(proj),amin=Math.min(...sa),amax=Math.max(...sa),bmin=Math.min(...sb),bmax=Math.max(...sb),lo=Math.max(amin,bmin),hi=Math.min(amax,bmax);
 if(lo>hi+EPS)return null;
 const point=t=>{const i=sa.indexOf(amin),j=sa.indexOf(amax);return amax-amin>1e-12?lerp(pa[i],pa[j],Math.max(0,Math.min(1,(t-amin)/(amax-amin)))):pa[i];};
 const proper=d=>d.some(x=>x>EPS)&&d.some(x=>x< -EPS);
 return {kind:hi-lo>EPS&&proper(da)&&proper(db)?'TRANSVERSE_INTERSECTION':'POINT_OR_EDGE_CONTACT',points:unique([point(lo),point(hi)])};
}
function expectedAdjacency(hit,ai,bi,positions){
 if(hit.kind!=='POINT_OR_EDGE_CONTACT')return false;
 const shared=ai.filter(v=>bi.includes(v));if(!shared.length||shared.length>2)return false;const p=xyz(positions,shared[0]),q=shared.length===2?xyz(positions,shared[1]):p,edge=sub(q,p),l2=dot(edge,edge);
 return hit.points.every(x=>{const t=l2?Math.max(0,Math.min(1,dot(sub(x,p),edge)/l2)):0;return norm(sub(x,add(p,mul(edge,t))))<=EPS*4;});
}
function bbox(points){const out=[Infinity,Infinity,Infinity,-Infinity,-Infinity,-Infinity];for(const p of points)for(let k=0;k<3;k++){out[k]=Math.min(out[k],p[k]);out[k+3]=Math.max(out[k+3],p[k]);}return out;}
const overlap=(a,b)=>a[0]<=b[3]+EPS&&b[0]<=a[3]+EPS&&a[1]<=b[4]+EPS&&b[1]<=a[4]+EPS&&a[2]<=b[5]+EPS&&b[2]<=a[5]+EPS;
function prepare(o,phase){
 const p=Float64Array.from(o.vertices,(v,i)=>v+phase*(o.delta?.[i]||0)),t=o.triangles,n=t.length/3,boxes=new Array(n),centers=new Array(n);
 need(p.every(Number.isFinite),'Nonfinite mapped vertex');for(let i=0;i<n;i++){const a=[xyz(p,t[3*i]),xyz(p,t[3*i+1]),xyz(p,t[3*i+2])];boxes[i]=bbox(a);centers[i]=mean(a);}
 function tree(ids){const bb=[Infinity,Infinity,Infinity,-Infinity,-Infinity,-Infinity];for(const i of ids){const b=boxes[i];for(let k=0;k<3;k++){bb[k]=Math.min(bb[k],b[k]);bb[k+3]=Math.max(bb[k+3],b[k+3]);}}if(ids.length<=8)return {bb,ids};const ext=bb.slice(3).map((v,k)=>v-bb[k]),axis=ext.indexOf(Math.max(...ext));ids.sort((a,b)=>centers[a][axis]-centers[b][axis]||a-b);const m=ids.length>>1;return {bb,left:tree(ids.slice(0,m)),right:tree(ids.slice(m)),size:ids.length};}
 return {structure:o.structure,p,t,boxes,tree:tree(Array.from({length:n},(_,i)=>i))};
}
function auditGeometry(objects,phases,{maxNarrow=MAX_NARROW,maxNodes=MAX_NODES,maxWitnesses=MAX_WITNESSES,maxTriangles=MAX_TRI,trianglePairFilter=null,comparisonFilter=null}={}){
 need(Array.isArray(objects)&&objects.length&&objects.length<=9&&Array.isArray(phases)&&phases.length&&phases.every(v=>Number.isFinite(v)&&v>=0&&v<=1),'Invalid phase or geometry inputs');
 const sorted=objects.slice().sort((a,b)=>a.structure.localeCompare(b.structure)),triangleCount=sorted.reduce((s,o)=>s+o.triangles.length/3,0);
 const report={status:'PENDING',algorithm:'BVH_TRIANGLE_CONTACT_TOLERANT_V2',triangle_count:triangleCount,requested_phases:phases.slice(),completed_phases:[],comparisons:[],witnesses:[],narrow_tests:0,node_pair_tests:0,expected_topological_contacts:0,findings:0,budget:{maximum_triangles_per_phase:maxTriangles,maximum_narrow_tests:maxNarrow,maximum_node_pair_tests:maxNodes,maximum_witnesses:maxWitnesses},tolerance_mm:EPS};
 if(triangleCount>maxTriangles){report.status='NOT_TESTED_TRIANGLE_BUDGET';return report;}
 let stopped=false;function charge(type,max){if(report[type]>=max){stopped=true;return false;}report[type]++;return true;}
 for(const phase of phases){
  const prepared=sorted.map(o=>prepare(o,phase));
  for(let i=0;i<prepared.length&&!stopped;i++)for(let j=i;j<prepared.length&&!stopped;j++){
   const a=prepared[i],b=prepared[j],self=i===j;if(comparisonFilter&&!comparisonFilter(a.structure,b.structure,self))continue;const row={phase,a:a.structure,b:b.structure,kind:self?'SELF':'CROSS_LABEL',status:'PENDING',narrow_tests:0,expected_topological_contacts:0,transverse_intersections:0,coplanar_area_overlaps:0,point_or_edge_contacts:0,ambiguous_numerical:0};report.comparisons.push(row);const witnessKinds=new Set();
   function pair(x,y){if(stopped||(trianglePairFilter&&!trianglePairFilter(x,y))||!overlap(a.boxes[x],b.boxes[y]))return;if(!charge('narrow_tests',maxNarrow))return;row.narrow_tests++;const ai=Array.from(a.t.subarray(x*3,x*3+3)),bi=Array.from(b.t.subarray(y*3,y*3+3)),hit=triangleContact(ai.map(k=>xyz(a.p,k)),bi.map(k=>xyz(b.p,k)));if(!hit)return;
    if(self&&expectedAdjacency(hit,ai,bi,a.p)){row.expected_topological_contacts++;report.expected_topological_contacts++;return;}
    const field={TRANSVERSE_INTERSECTION:'transverse_intersections',COPLANAR_AREA_OVERLAP:'coplanar_area_overlaps',POINT_OR_EDGE_CONTACT:'point_or_edge_contacts',AMBIGUOUS_NUMERICAL:'ambiguous_numerical'}[hit.kind];row[field]++;report.findings++;
    if(report.witnesses.length<maxWitnesses&&!witnessKinds.has(hit.kind)){witnessKinds.add(hit.kind);report.witnesses.push({phase,a:a.structure,b:b.structure,kind:hit.kind,triangle_a:x,triangle_b:y,ras_mm:mean(hit.points),point_is_candidate_contact:hit.kind!=='AMBIGUOUS_NUMERICAL'});}
   }
   function walk(x,y,sameNode){if(stopped||!charge('node_pair_tests',maxNodes)||!overlap(x.bb,y.bb))return;if(sameNode){if(x.ids){for(let u=0;u<x.ids.length&&!stopped;u++)for(let v=u+1;v<x.ids.length&&!stopped;v++)pair(x.ids[u],x.ids[v]);}else{walk(x.left,x.left,true);walk(x.left,x.right,false);walk(x.right,x.right,true);}return;}
    if(x.ids&&y.ids){for(const p of x.ids)for(const q of y.ids){if(stopped)return;pair(p,q);}return;}
    if(y.ids||!x.ids&&x.size>=y.size){walk(x.left,y,false);walk(x.right,y,false);}else{walk(x,y.left,false);walk(x,y.right,false);}
   }
   walk(a.tree,b.tree,self);row.status=stopped?'INCOMPLETE_BUDGET':row.transverse_intersections||row.coplanar_area_overlaps||row.point_or_edge_contacts||row.ambiguous_numerical?'REVIEW_FINDINGS':'NO_NONTOPOLOGICAL_CONTACTS_DETECTED';
  }
  if(stopped)break;report.completed_phases.push(phase);
 }
 report.status=stopped?'INCOMPLETE_PAIR_BUDGET':report.findings?'REVIEW_FINDINGS':'NO_NONTOPOLOGICAL_CONTACTS_DETECTED_AT_TESTED_PHASES';return report;
}
async function audit({preview,objects,mode='sampled'}){
 await root.PulmoNativeVerification.verifyReport(preview);need(['fixed','sampled'].includes(mode),'Unsupported contact audit mode');
 const eligible=preview.entries.filter(e=>e.mesh_candidate_pass).sort((a,b)=>a.structure.localeCompare(b.structure)),sorted=objects.slice().sort((a,b)=>a.structure.localeCompare(b.structure));
 need(eligible.length&&eligible.length===sorted.length&&new Set(sorted.map(o=>o.structure)).size===sorted.length,'Mesh set does not match preview');
 const moving=preview.motion.status==='SAMPLED_PREVIEW_ACCEPTED',phases=mode==='sampled'&&moving?preview.motion.phase_rows.map(r=>r.phase):[0];
 need(phases.length<=5&&phases[0]===0&&phases.every((v,i)=>[0,.25,.5,.75,1].includes(v)&&(!i||v>phases[i-1])),'Invalid audited phase list');
 const identity=[];for(let i=0;i<sorted.length;i++){const o=sorted[i],e=eligible[i];need(o.structure===e.structure&&o.vertices instanceof Float32Array&&o.triangles instanceof Uint32Array&&o.vertices.length===3*e.vertices&&o.triangles.length===3*e.triangles&&o.vertices.every(Number.isFinite)&&o.triangles.every(v=>v<e.vertices),'Invalid mesh data');const hash=await jsonHash({vertices_sha256:await sha(bytes(o.vertices)),triangles_sha256:await sha(bytes(o.triangles))});need(hash===e.mesh_sha256,'Mesh checksum mismatch');let displacement=null;if(moving){need(o.delta instanceof Float32Array&&o.delta.length===o.vertices.length&&o.delta.every(Number.isFinite)&&isHash(e.displacement_sha256),'Missing bound displacement');displacement=await sha(bytes(o.delta));need(displacement===e.displacement_sha256,'Displacement checksum mismatch');}else need(!o.delta,'Unexpected displacement for static geometry');identity.push({structure:o.structure,mesh_sha256:hash,displacement_sha256:displacement});}
 const result=auditGeometry(sorted,phases);if(!preview.geometry_complete_for_loaded_labels&&result.status==='NO_NONTOPOLOGICAL_CONTACTS_DETECTED_AT_TESTED_PHASES')result.status='PARTIAL_GEOMETRY_NO_NONTOPOLOGICAL_CONTACTS_DETECTED';const report={schema:'pulmosimu.mesh-contact-audit/1',source_ct_sha256:preview.source_ct_sha256,case_revision_sha256:preview.case_revision_sha256,native_preview_sha256:preview.preview_sha256,geometry_kind:preview.geometry_kind,geometry_complete_for_loaded_labels:preview.geometry_complete_for_loaded_labels,mode,mesh_identities:identity,...result,clinical_validation:false,physiology_admission:'WITHHELD',limitations:['Finite-precision triangle surface pairs, with tolerance; near-parallel faces within plane tolerance use projected polygon contact. Expected shared-index edge/vertex contacts are excluded only when intersection witnesses remain on that simplex. Numerical ambiguities and other contacts are review findings.','Only the listed completed phase configurations were tested. No continuous collision, solid containment or tissue mechanics inference. Coincident or touching boundaries between different anatomical labels can be intentional.','A partial, budget-limited or approximate mesh audit cannot establish absence of intersections in the native anatomical case. Witnesses are a capped subset, not one per contact; ambiguous witness is a candidate location.']};
 report.audit_sha256=await jsonHash(report);return report;
}
async function verifyReport(report,current=null){need(report?.schema==='pulmosimu.mesh-contact-audit/1'&&isHash(report.audit_sha256)&&report.physiology_admission==='WITHHELD','Unsupported contact receipt');const {audit_sha256,...payload}=report;need(await jsonHash(payload)===audit_sha256,'Audit content checksum mismatch');return {integrity:'VERIFIED',matches_current:current?current.audit_sha256===audit_sha256:null,sha256:audit_sha256};}
async function evidence(preview,contact=null,hydraulic=null){
 await root.PulmoNativeVerification.verifyReport(preview);
 if(contact){await verifyReport(contact);need(contact.native_preview_sha256===preview.preview_sha256&&contact.case_revision_sha256===preview.case_revision_sha256&&contact.source_ct_sha256===preview.source_ct_sha256,'Contact receipt belongs to a different preview');}
 if(hydraulic){await root.PulmoHydraulicGeometry.verifyReport(hydraulic);need(hydraulic.native_preview_sha256===preview.preview_sha256&&hydraulic.case_revision_sha256===preview.case_revision_sha256&&hydraulic.source_ct_sha256===preview.source_ct_sha256,'Hydraulic receipt belongs to a different preview');}
 const a=preview.verification.anatomy,v=preview.verification,m=v.moving_mask_agreement,l=v.registration_landmarks??{status:'NOT_PROVIDED'};
 const readiness={native_geometry:preview.geometry_kind,all_nine_labels_loaded:a.missing.length===0,missing_labels:a.missing,anatomical_conflict_rules:a.conflict_rules,all_three_graphs_displayed:['airway_lumen','pulmonary_artery','pulmonary_vein'].every(s=>preview.entries.some(e=>e.structure===s&&e.graph_displayed)),paired_motion:preview.motion.status,field_certificate:v.global_field.status,continuous_triangle_orientation:v.continuous_triangles.status,mesh_contacts:contact?.status??'NOT_TESTED',completed_contact_phases:contact?.completed_phases??[],moving_mask_agreement:m.status,missing_moving_labels:m.missing??preview.entries.map(e=>e.structure),moving_reference_classifications:(m.entries??[]).map(e=>({structure:e.structure,classification:e.classification})),landmark_comparison:l.status,landmark_classification:l.classification??null,clinical_validation:'NOT_ESTABLISHED',physiology_admission:'WITHHELD'};
 const report={schema:'pulmosimu.integrated-verification-evidence/1',source_ct_sha256:preview.source_ct_sha256,case_revision_sha256:preview.case_revision_sha256,native_preview:preview,mesh_contacts:contact,...(hydraulic?{hydraulic_geometry:hydraulic}:{}),readiness:hydraulic?{...readiness,hydraulic_geometry:hydraulic.status}:readiness,physiology_admission:'WITHHELD',limitations:['Hash integrity is not a digital signature, independent ground truth or clinical authorization. Exact source data stay local and are not included.']};report.evidence_sha256=await jsonHash(report);return report;
}
async function verifyEvidence(report,currentPreview=null,currentContact=null,currentHydraulic=null){
 need(report?.schema==='pulmosimu.integrated-verification-evidence/1'&&isHash(report.evidence_sha256)&&report.physiology_admission==='WITHHELD','Unsupported integrated receipt');const {evidence_sha256,...body}=report;need(await jsonHash(body)===evidence_sha256,'Integrated evidence checksum mismatch');const canonical=await evidence(report.native_preview,report.mesh_contacts,report.hydraulic_geometry??null);need(canonical.evidence_sha256===evidence_sha256,'Integrated evidence contents do not match bound inputs');
 let matches=null;if(currentPreview){matches=report.native_preview.preview_sha256===currentPreview.preview_sha256&&(report.mesh_contacts?.audit_sha256??null)===(currentContact?.audit_sha256??null)&&(report.hydraulic_geometry?.audit_sha256??null)===(currentHydraulic?.audit_sha256??null);}
 return {integrity:'VERIFIED',matches_current:matches,sha256:evidence_sha256};
}
root.PulmoMeshContact=Object.freeze({audit,auditGeometry,triangleContact,verifyReport,evidence,verifyEvidence});
})(typeof window!=='undefined'?window:globalThis);
