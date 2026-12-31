/* DT.08.7-A — bounded verification, not clinical acceptance. */
(function(root){
'use strict';
const G=root.PulmoSegGraph,{geometry,sha,jsonHash,isHash}=G.lattice,need=(x,m)=>{if(!x)throw Error(m)},prod=d=>d.reduce((a,b)=>a*b,1),same=(a,b)=>JSON.stringify(a)===JSON.stringify(b),bit=(m,i)=>(m[i>>3]>>(i&7))&1,idx=(x,y,z,d)=>x+d[0]*(y+d[1]*z),apply=(m,p)=>m.slice(0,3).map(r=>r[0]*p[0]+r[1]*p[1]+r[2]*p[2]+r[3]),names=['lung','RUL','RML','RLL','LUL','LLL',...G.kinds],lobes=names.slice(1,6),pop=new Uint8Array(256);
for(let i=1;i<256;i++)pop[i]=pop[i>>1]+(i&1);
const count=m=>m.reduce((n,b)=>n+pop[b],0);
function validMask(m,d){need(m instanceof Uint8Array&&m.length===Math.ceil(prod(d)/8),'Packed mask size mismatch');need(prod(d)%8===0||!(m.at(-1)>>(prod(d)%8)),'Nonzero mask padding');}
function anatomy(d,labels){
 const n=prod(d),rows=[],sorted=labels.slice().sort((a,b)=>a.structure.localeCompare(b.structure));sorted.forEach(l=>validMask(l.mask,d));
 for(let i=0;i<sorted.length;i++)for(let j=i+1;j<sorted.length;j++){const a=sorted[i],b=sorted[j],exclusive=(lobes.includes(a.structure)&&lobes.includes(b.structure))||(G.kinds.includes(a.structure)&&G.kinds.includes(b.structure)),contained=(a.structure==='lung'&&lobes.includes(b.structure))||(b.structure==='lung'&&lobes.includes(a.structure));if(!exclusive&&!contained)continue;
 const [child,parent]=contained&&a.structure==='lung'?[b,a]:[a,b];let conflicts=0;
 for(let k=0;k<a.mask.length;k++)conflicts+=pop[exclusive?(a.mask[k]&b.mask[k]):(child.mask[k]&~parent.mask[k])&255];
 let faceContacts=null;if(exclusive&&n<=2000000){faceContacts=0;const [w,h,z]=d,plane=w*h;for(let k=0;k<n;k++){const a0=bit(a.mask,k),b0=bit(b.mask,k);if(a0===b0)continue;for(const m of [k%w<w-1?k+1:-1,Math.floor(k/w)%h<h-1?k+w:-1,k+plane<n?k+plane:-1])if(m>=0){const a1=bit(a.mask,m),b1=bit(b.mask,m);if(a0&&!b0&&b1&&!a1||b0&&!a0&&a1&&!b1)faceContacts++;}}}
 rows.push({a:child.structure,b:parent.structure,rule:exclusive?'exclusive_mask_overlap':'lobe_outside_lung',conflict_voxels:conflicts,exclusive_face_contacts:faceContacts,contact_status:exclusive?(faceContacts===null?'NOT_TESTED_VOLUME_BUDGET':'EXACT_NATIVE_FACE_COUNT'):'NOT_APPLICABLE'});
 }
 const whole=sorted.find(l=>l.structure==='lung'),ls=sorted.filter(l=>lobes.includes(l.structure));let uncovered=null,lungCount=null;
 if(whole){lungCount=count(whole.mask);uncovered=0;for(let i=0;i<whole.mask.length;i++){let union=0;for(const l of ls)union|=l.mask[i];uncovered+=pop[whole.mask[i]&~union&255];}}
 return {loaded:sorted.map(l=>l.structure),missing:names.filter(s=>!sorted.some(l=>l.structure===s)),label_counts:sorted.map(l=>({structure:l.structure,voxels:count(l.mask)})),rules:rows,conflict_rules:rows.filter(r=>r.conflict_voxels).length,lung_voxels:lungCount,uncovered_lung_voxels:uncovered,all_five_lobes_present:ls.length===5,all_three_networks_present:G.kinds.every(s=>sorted.some(l=>l.structure===s)),interpretation:'Exclusive overlap and six-neighbor face contact are voxel relations, not mesh collision, vessel communications or clinical classification; unloaded labels remain unknown.'};
}
/* A sufficient global certificate: each column of the trilinear displacement derivative,
 in the orthonormal voxel basis, is a convex combination of parallel edge derivatives.
 Bound each column by its largest edge norm, then use the Frobenius bound. For L < 1,
 x+t*u(x) is bi-Lipschitz/injective on the convex sampled support for all t in [0,1].
 This does not certify the interpolated triangle mesh or tissue mechanics. */
function fieldCertificate(paired){
 const {fixed,manifest,bytes}=paired,d=manifest.dimensions,s=manifest.stride,sp=geometry(fixed.source.dimensions,fixed.spatial.voxel_to_ras_mm).map(v=>v*s),n=prod(d);
 if(n>2000000)return {status:'NOT_TESTED_GRID_BUDGET',grid_nodes:n,maximum_grid_nodes:2000000};
 const data=new DataView(bytes),w=d[0],h=d[1],plane=w*h,steps=[1,w,plane],max=[0,0,0];let edges=0;
 for(let i=0;i<n;i++){const c=[i%w,Math.floor(i/w)%h,Math.floor(i/plane)];for(let a=0;a<3;a++)if(c[a]+1<d[a]){let sq=0;for(let k=0;k<3;k++){const e=data.getFloat32(12*(i+steps[a])+4*k,true)-data.getFloat32(12*i+4*k,true);sq+=e*e;}max[a]=Math.max(max[a],sq/(sp[a]*sp[a]));edges++;}}
 const a=fixed.spatial.voxel_to_ras_mm,inv=fixed.spatial.ras_mm_to_voxel,cols=[0,1,2].map(j=>a.slice(0,3).map(r=>r[j])),unit=cols.map(v=>v.map(x=>x/Math.hypot(...v)));need(inv?.length===4&&inv.every(r=>r.length===4&&r.every(Number.isFinite)),'Invalid fixed frame inverse');for(let i=0;i<4;i++)for(let j=0;j<4;j++)need(Math.abs(a[i].reduce((sum,x,k)=>sum+x*inv[k][j],0)-(i===j?1:0))<1e-7,'Fixed frame inverse mismatch');const corr=Math.max(...[[0,1],[0,2],[1,2]].map(([i,j])=>Math.abs(unit[i].reduce((s,x,k)=>s+x*unit[j][k],0)))),basisFactor=1/Math.sqrt(1-2*corr);const bound=Math.sqrt(max.reduce((a,b)=>a+b,0))*basisFactor*(1+1e-10)+1e-10;
 return {status:bound<1?'SUFFICIENT_INJECTIVITY_CERTIFICATE':'NOT_CERTIFIED_BOUND_GE_ONE',grid_nodes:n,edge_derivatives:edges,column_norm_upper_bounds:max.map(Math.sqrt),voxel_basis_inverse_norm_upper_bound:basisFactor,displacement_lipschitz_upper_bound:bound,lower_distance_factor:bound<1?1-bound:null,support:'Rectangular sampled fixed-field support only',all_interpolation_phases:bound<1,clinical_registration_validated:false};
}
function continuousTriangles(objects){
 let minimum=Infinity,triangles=0,failed=0;const get=(a,i)=>[a[3*i],a[3*i+1],a[3*i+2]],sub=(a,b)=>a.map((x,k)=>x-b[k]),cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]],dot=(a,b)=>a.reduce((s,x,k)=>s+x*b[k],0);
 for(const o of objects){need(o.delta?.length===o.vertices.length,'Motion delta missing');for(let j=0;j<o.triangles.length;j+=3){const [a,b,c]=o.triangles.subarray(j,j+3),u=sub(get(o.vertices,b),get(o.vertices,a)),v=sub(get(o.vertices,c),get(o.vertices,a)),du=sub(get(o.delta,b),get(o.delta,a)),dv=sub(get(o.delta,c),get(o.delta,a)),n=cross(u,v),n2=dot(n,n),linear=(dot(cross(du,v),n)+dot(cross(u,dv),n))/n2,quad=dot(cross(du,dv),n)/n2;let m=Math.min(1,1+linear+quad);if(quad>0){const t=-linear/(2*quad);if(t>0&&t<1)m=Math.min(m,1+linear*t+quad*t*t);}minimum=Math.min(minimum,m);triangles++;if(!(m>=.01))failed++;}}
 return {status:triangles&&!failed?'CONTINUOUS_PROJECTED_AREA_PASS':'WITHHELD',triangles,failed_triangles:failed,minimum_reference_normal_projected_area_ratio:Number.isFinite(minimum)?minimum:null,threshold:.01,scope:'All linearly interpolated triangle phases; excludes nonlocal self-intersection and contact.'};
}
async function targetMask(study,manifest,raw,classification='user_supplied'){
 need(raw instanceof Uint8Array&&raw.length<=250000000,'Raw expiration mask exceeds limit');const digest=await sha(raw),s=root.PulmoSegmentation.bind(study,manifest,raw,digest),mask=s.packedMask();return {structure:s.structure,ct_sha256:study.source.sha256,dimensions:study.source.dimensions,voxel_to_ras_mm:study.spatial.voxel_to_ras_mm,source_mask_sha256:digest,packed_mask_sha256:await sha(mask),classification,mask};
}
/* Inverse pullback at moving voxel centers; projection to rectangular support keeps
 iteration inside grid, while residual rejects impossible inverses. Nearest-neighbor
 samples, with unknown support excluded and reported, not an exact resampled-volume Dice. */
async function movingAgreement(paired,field,certificate,labels,targets){
 if(!targets?.length)return {status:'NOT_PROVIDED',entries:[],missing:labels.map(x=>x.structure)};
 const moving=paired.moving,d=moving.source.dimensions,sp=moving.spatial,fd=paired.fixed.spatial,grid=paired.manifest.dimensions,step=paired.manifest.stride,bound=certificate.displacement_lipschitz_upper_bound;
 geometry(d,sp.voxel_to_ras_mm);need(targets.length<=9&&new Set(targets.map(t=>t.structure)).size===targets.length,'Duplicate expiration masks');
 const sorted=targets.slice().sort((a,b)=>a.structure.localeCompare(b.structure)),rows=[];for(const t of sorted){validMask(t.mask,d);need(names.includes(t.structure)&&t.ct_sha256===moving.source.sha256&&same(t.dimensions,d)&&same(t.voxel_to_ras_mm,sp.voxel_to_ras_mm)&&isHash(t.source_mask_sha256)&&await sha(t.mask)===t.packed_mask_sha256,'Expiration mask identity/hash mismatch');const fixed=labels.find(x=>x.structure===t.structure);if(fixed)rows.push({t,fixed,stats:{structure:t.structure,source_mask_sha256:t.source_mask_sha256,packed_mask_sha256:t.packed_mask_sha256,classification:t.classification,fixed_mask_voxels:count(fixed.mask),moving_mask_voxels:count(t.mask),moving_positive_samples:0,moving_positive_unknown:0,mapped_fixed_positive_samples:0,moving_positive_evaluable:0,intersection_samples:0,false_positive_samples:0,false_negative_samples:0}});}
 const missing=labels.filter(l=>!rows.some(r=>r.t.structure===l.structure)).map(l=>l.structure),extra=sorted.filter(t=>!labels.some(l=>l.structure===t.structure)).map(t=>t.structure);
 if(!rows.length||certificate.status!=='SUFFICIENT_INJECTIVITY_CERTIFICATE'||bound>=.95)return {status:'WITHHELD_INVERSE_NOT_CERTIFIED',entries:rows.map(r=>r.stats),missing,extra};
 let stride=1;while(prod(d.map(v=>Math.ceil(v/stride)))>60000)stride*=2;
 let total=0,evaluable=0,unknown=0,maxResidual=0,maxIterations=0;const max=grid.map(x=>(x-1)*step),clamp=p=>apply(fd.voxel_to_ras_mm,apply(fd.ras_mm_to_voxel,p).map((x,i)=>Math.min(max[i],Math.max(0,x))));
 function inverse(p){let q=clamp(p),res=Infinity;for(let k=0;k<40;k++){const u=field.displacement(q);res=Math.hypot(...q.map((v,i)=>v+u[i]-p[i]));if(res<=.01){maxResidual=Math.max(maxResidual,res);maxIterations=Math.max(maxIterations,k+1);return apply(fd.ras_mm_to_voxel,q).map(Math.round);}const next=clamp(p.map((v,i)=>v-u[i]));if(Math.hypot(...next.map((v,i)=>v-q[i]))<1e-9)return null;q=next;}return null;}
 for(let z=0;z<d[2];z+=stride)for(let y=0;y<d[1];y+=stride)for(let x=0;x<d[0];x+=stride){total++;const j=idx(x,y,z,d),p=apply(sp.voxel_to_ras_mm,[x,y,z]);let q=null;try{q=inverse(p);}catch{}const ok=q&&q.every((v,k)=>v>=0&&v<paired.fixed.source.dimensions[k]);if(ok)evaluable++;else unknown++;const f=ok?idx(...q,paired.fixed.source.dimensions):0;
 for(const {t,fixed,stats:r} of rows){const a=bit(t.mask,j);r.moving_positive_samples+=a;if(!ok){r.moving_positive_unknown+=a;continue;}const b=bit(fixed.mask,f);r.mapped_fixed_positive_samples+=b;r.moving_positive_evaluable+=a;r.intersection_samples+=a&b;r.false_positive_samples+=b&!a;r.false_negative_samples+=a&!b;}}
 return {status:'SAMPLED_COMPARISON_REVIEW_REQUIRED',sampling_stride_moving_voxels:stride,total_moving_grid_samples:total,evaluable_samples:evaluable,unknown_support_samples:unknown,maximum_accepted_inverse_residual_mm:evaluable?maxResidual:null,maximum_inverse_iterations:maxIterations,missing,extra,entries:rows.map(({stats:r})=>({...r,sampled_dice:r.mapped_fixed_positive_samples+r.moving_positive_evaluable?2*r.intersection_samples/(r.mapped_fixed_positive_samples+r.moving_positive_evaluable):null,sampled_moving_positive_coverage:r.moving_positive_samples?(r.moving_positive_samples-r.moving_positive_unknown)/r.moving_positive_samples:null})),limitations:['Nearest-neighbor pullback on deterministic moving-grid samples; background outside certified overlap is unknown. A sampled Dice is not ground truth or clinical accuracy.','Thin labels can be missed at coarse sampling; empty denominator is null. Moving masks are supplied independently and not silently edited.']};
}
async function verifyReport(report,current=null){need(report?.schema==='pulmosimu.native-living-twin-preview/1'&&isHash(report.preview_sha256)&&report.physiology_admission==='WITHHELD','Unsupported audit receipt');const {preview_sha256,...payload}=report;need(await jsonHash(payload)===preview_sha256,'Audit content checksum mismatch');return {integrity:'VERIFIED',matches_current:current?current.preview_sha256===preview_sha256:null,sha256:preview_sha256};}
root.PulmoNativeVerification=Object.freeze({anatomy,fieldCertificate,continuousTriangles,targetMask,movingAgreement,verifyReport});
})(typeof window!=='undefined'?window:globalThis);
