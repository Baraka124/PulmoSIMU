(function(root){
'use strict';
const R=root.PulmoSegRevisions,G=root.PulmoSegGraph,{jsonHash,isHash}=G.lattice,need=(x,m)=>{if(!x)throw Error(m)},MAX_BUNDLE=96*1024*1024;
const schema='pulmosimu.case-patch-bundle/1',sort=labels=>labels.slice().sort((a,b)=>a.structure.localeCompare(b.structure)),same=(a,b)=>JSON.stringify(a)===JSON.stringify(b),size=x=>new TextEncoder().encode(JSON.stringify(x)).byteLength;
function context(labels,affine){need(Array.isArray(labels)&&labels.length>=1&&labels.length<=9&&new Set(labels.map(x=>x.structure)).size===labels.length,'Load the exact case label set');const ordered=sort(labels),first=R.identity(ordered[0],affine);for(const l of ordered){const x=R.identity(l,affine);need(x.ct_sha256===first.ct_sha256&&same(x.dimensions,first.dimensions),'All labels must belong to one exact CT frame');}return {ordered,ct_sha256:first.ct_sha256,dimensions:first.dimensions,voxel_to_ras_mm:first.voxel_to_ras_mm};}
function snapshot(labels){return labels.map(l=>[l,l.version(),l.isLocked()]);}
function guard(s,labels){need(s.length===labels.length&&s.every(([l,v,locked],i)=>l===labels[i]&&l.version()===v&&l.isLocked()===locked),'Case labels, revisions or locks changed; preview again');}
function payload(b){return {schema:b.schema,ct_sha256:b.ct_sha256,dimensions:b.dimensions,voxel_to_ras_mm:b.voxel_to_ras_mm,name:b.name,created_at:b.created_at,review:b.review,simulation_admission:b.simulation_admission,labels:b.labels};}
async function capture(labels,affine,name){const c=context(labels,affine),s=snapshot(c.ordered);name=String(name).trim();need(name.length>=1&&name.length<=80,'Case revision name must contain 1–80 characters');const b={schema,ct_sha256:c.ct_sha256,dimensions:c.dimensions,voxel_to_ras_mm:c.voxel_to_ras_mm,name,created_at:new Date().toISOString(),review:'PENDING',simulation_admission:'WITHHELD',labels:[]};
 for(const l of c.ordered){b.labels.push(await R.capture(l,affine,name));guard(s,c.ordered);need(size(b)<=MAX_BUNDLE,'Case bundle exceeds 96 MiB');}
 b.bundle_sha256=await jsonHash(payload(b));guard(s,c.ordered);need(size(b)<=MAX_BUNDLE,'Case bundle exceeds 96 MiB');return b;
}
async function preview(bundle,labels,affine){const c=context(labels,affine),s=snapshot(c.ordered);need(bundle?.schema===schema&&isHash(bundle.bundle_sha256)&&bundle.review==='PENDING'&&bundle.simulation_admission==='WITHHELD'&&typeof bundle.name==='string'&&bundle.name.trim()===bundle.name&&bundle.name.length>=1&&bundle.name.length<=80&&typeof bundle.created_at==='string'&&bundle.created_at.length<=32&&Number.isFinite(Date.parse(bundle.created_at))&&Object.keys(bundle).length===10&&Object.keys(payload(bundle)).every(k=>Object.hasOwn(bundle,k))&&Array.isArray(bundle.labels),'Invalid case bundle envelope');
 need(size(bundle)<=MAX_BUNDLE,'Case bundle exceeds 96 MiB');need(await jsonHash(payload(bundle))===bundle.bundle_sha256,'Case bundle integrity hash mismatch');need(bundle.ct_sha256===c.ct_sha256&&same(bundle.dimensions,c.dimensions)&&same(bundle.voxel_to_ras_mm,c.voxel_to_ras_mm),'Case bundle does not match exact CT frame');need(bundle.labels.length===c.ordered.length&&bundle.labels.every((r,i)=>r.identity?.structure===c.ordered[i].structure),'Load exactly the saved label set (no omitted or extra labels)');
 const rows=[];for(let i=0;i<c.ordered.length;i++){const l=c.ordered[i],r=bundle.labels[i],v=await R.verify(r,l,affine);guard(s,c.ordered);need(!v.plan.size||!l.isLocked(),'Unlock changed label '+l.structure+' before restoration');rows.push({label:l,revisionId:r.id,...v});}
 return {bundle_sha256:bundle.bundle_sha256,name:bundle.name,rows,snapshot:s,total_changed:rows.reduce((n,r)=>n+r.plan.size,0)};
}
function apply(plan,labels,affine){const c=context(labels,affine);guard(plan.snapshot,c.ordered);need(plan.rows.length===c.ordered.length&&plan.rows.every((r,i)=>r.label===c.ordered[i]&&r.plan.version===r.label.version()&&(!r.plan.size||!r.label.isLocked())),'Case restore preflight failed');const done=[];
 try{for(const r of plan.rows)if(r.plan.size){r.label.applyDelta(r.plan.delta,r.plan.version);done.push(r);}}catch(e){try{for(const r of done.reverse())r.label.applyDelta(r.plan.delta,r.label.version());}catch(rollback){throw Error('Restoration interrupted and rollback failed; reload exact source and verified bundle: '+rollback.message);}throw Error('Restoration stopped; completed changes rolled back: '+e.message);}
 return done;
}
root.PulmoSegCase=Object.freeze({capture,preview,apply,MAX_BUNDLE});
})(typeof window!=='undefined'?window:globalThis);
