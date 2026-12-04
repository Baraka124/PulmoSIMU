/* R3-03A — deterministic lobar-domain constrained branching prototype.
 * Inspired by volume-filling methods, not a reproduction of a validated airway model. */
(function(root){"use strict";
const version="R3-03A.0",finite=Number.isFinite,sub=(a,b)=>a.map((v,i)=>v-b[i]),norm=a=>Math.hypot(...a),dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0),dist=(a,b)=>norm(sub(a,b)),lerp=(a,b,t)=>a.map((v,i)=>v+(b[i]-v)*t),clamp=(v,l,h)=>Math.max(l,Math.min(h,v));
const evidence=[{url:"https://pubmed.ncbi.nlm.nih.gov/11016416/",note:"Tawhai et al. 2000: host-shape-dependent volume-filling branching."},{url:"https://doi.org/10.1152/japplphysiol.00520.2004",note:"Tawhai et al. 2004: CT-based initial branches and lobar volume constraints."},{url:"https://pmc.ncbi.nlm.nih.gov/articles/PMC4684353/",note:"Multiple starting branches within lobar volumes; morphometric validation required."}];
const settings=Object.freeze({spacingMm:10,maxDepth:8,minRadiusMm:.25,minLengthMm:2.0,sampleStepMm:1,branchFraction:.55,maxAngleDeg:105,branchBudget:3000});
function generate(m,opts={}){
 const geo=root.PulmoR3Geometry,lobes=root.PulmoR3Lobes;if(!geo||!lobes||m.version!=="R3-02C.0"||!geo.validate(m).ok)throw Error("INVALID_PARENT_GEOMETRY");
 const p={...settings,...opts};if(!finite(p.spacingMm)||p.spacingMm<8||p.spacingMm>20||!Number.isInteger(p.maxDepth)||p.maxDepth<1||p.maxDepth>9||!Number.isInteger(p.branchBudget)||p.branchBudget<18||p.branchBudget>5000||Object.keys(opts).some(k=>!["spacingMm","maxDepth","branchBudget"].includes(k)))throw Error("INVALID_GENERATOR_SETTINGS");
 const roots=m.branches.filter(b=>b.kind==="segmental"),groups=new Map(roots.map(b=>[b.id,[]])),seedCounts=Object.fromEntries(lobes.ids.map(id=>[id,0]));let seedCount=0;
 // One deterministic sample per regular voxel cell, assigned to nearest
 // segmental seed within its own lobe. These are supply-site proxies, not acini.
 for(let z=-220+p.spacingMm/2;z<110;z+=p.spacingMm)for(let y=-130+p.spacingMm/2;y<125;y+=p.spacingMm)for(let x=-180+p.spacingMm/2;x<180;x+=p.spacingMm){const point=[x,y,z],id=lobes.classify(point);if(!id)continue;let winner=null,best=Infinity;for(const b of roots){if(b.lobe!==id)continue;const d=dist(point,b.end);if(d<best){best=d;winner=b.id;}}if(!winner)throw Error("NO_LOBAR_SEED");groups.get(winner).push(point);seedCount++;seedCounts[id]++;}
 const branches=[],terminals=[],unresolved=[],rejections={DOMAIN:0,ANGLE:0,CONTACT:0,LENGTH:0,BUDGET:0};const cells=new Map(),cellSize=8,cell=v=>Math.floor(v/cellSize),key=(a,b,c)=>a+":"+b+":"+c;
 function addSample(id,parent,origin,point,r,kind){const k=key(...point.map(cell));if(!cells.has(k))cells.set(k,[]);cells.get(k).push({id,parent,origin,point,r,kind});}
 function eachSample(a,b,r0,r1,fn){const len=dist(a,b),n=Math.max(1,Math.ceil(len/p.sampleStepMm));for(let i=0;i<=n;i++){const t=i/n;if(fn(lerp(a,b,t),r0+(r1-r0)*t)===false)return false;}return true;}
 for(const b of m.branches)for(let i=1;i<b.points.length;i++)eachSample(b.points[i-1],b.points[i],b.radii[i-1],b.radii[i],(q,r)=>addSample(b.id,b.parent,b.start,q,r,"central"));
 const unitProbes=[];for(let x=-1;x<=1;x++)for(let y=-1;y<=1;y++)for(let z=-1;z<=1;z++){const n=Math.hypot(x,y,z);if(n)unitProbes.push([x/n,y/n,z/n]);}
 function domainOK(lobe,q,r){if(lobes.classify(q)!==lobe)return false;for(const v of unitProbes)if(lobes.field(lobe,q.map((x,i)=>x+v[i]*r))>0)return false;return true;}
 function contactOK(parent,q,r,anchor){const xyz=q.map(cell);for(let z=xyz[2]-2;z<=xyz[2]+2;z++)for(let y=xyz[1]-2;y<=xyz[1]+2;y++)for(let x=xyz[0]-2;x<=xyz[0]+2;x++)for(const other of cells.get(key(x,y,z))||[]){const d=dist(q,other.point);if(d>=r+other.r)continue;const direct=other.id===parent.id||other.parent===parent.id;const local=2.5*Math.max(parent.radius,r,other.r);if(direct&&Math.max(dist(q,anchor),dist(other.point,anchor))<=local)continue;return false;}return true;}
 function center(s){const c=[0,0,0];for(const q of s)for(let i=0;i<3;i++)c[i]+=q[i];return c.map(x=>x/s.length);}
 function partition(s){if(s.length<2)return [s];const c=center(s),variance=[0,0,0];for(const q of s)for(let i=0;i<3;i++)variance[i]+=(q[i]-c[i])**2;const axis=variance.indexOf(Math.max(...variance));const sorted=s.slice().sort((a,b)=>a[axis]-b[axis]||a[(axis+1)%3]-b[(axis+1)%3]||a[(axis+2)%3]-b[(axis+2)%3]);const half=Math.floor(sorted.length/2);return [sorted.slice(0,half),sorted.slice(half)];}
 function stop(parent,sites,reason){
 const near=[],far=[];for(const q of sites)(parent.depth>0&&dist(parent.end,q)<=p.spacingMm*1.5?near:far).push(q);
 if(near.length)terminals.push({id:parent.id,root:parent.root,lobe:parent.lobe,siteCount:near.length,distanceMm:Math.max(...near.map(q=>dist(parent.end,q))),status:"NEAR_ENDPOINT_PROXY",reason});
 if(far.length)unresolved.push({parent:parent.id,root:parent.root,lobe:parent.lobe,depth:parent.depth,siteCount:far.length,reason,minDistanceMm:Math.min(...far.map(q=>dist(parent.end,q)))});
}
 function grow(parent,sites,part,total){
  if(!sites.length)return;if(branches.length>=p.branchBudget){rejections.BUDGET++;stop(parent,sites,"BUDGET");return;}
  const c=center(sites),v=sub(c,parent.end),n=norm(v);if(n<p.minLengthMm){rejections.LENGTH++;stop(parent,sites,"LENGTH");return;}
  const cos=clamp(dot(v,parent.direction)/(n*norm(parent.direction)),-1,1);if(Math.acos(cos)*180/Math.PI>p.maxAngleDeg){rejections.ANGLE++;stop(parent,sites,"ANGLE");return;}
  // Relative taper is a bounded engineering parameter, not fitted morphometry.
  const r0=parent.radius*clamp((sites.length/total)**(1/3),.65,.91),r1=Math.max(p.minRadiusMm,r0*.94);
  if(r0<p.minRadiusMm){stop(parent,sites,"RADIUS_FLOOR");return;}
  let end=null,reason="DOMAIN";for(const fraction of [p.branchFraction,.75,.4,.28,1]){const e=lerp(parent.end,c,fraction);if(dist(e,parent.end)<p.minLengthMm){reason="LENGTH";continue;}let why="";const good=eachSample(parent.end,e,r0,r1,(q,r)=>{if(!domainOK(parent.lobe,q,r)){why="DOMAIN";return false;}if(!contactOK(parent,q,r,parent.end)){why="CONTACT";return false;}return true;});if(good){end=e;break;}reason=why;}
  if(!end){rejections[reason]++;stop(parent,sites,reason);return;}
  const id=parent.id+"."+part,depth=parent.depth+1,b={id,parent:parent.id,root:parent.root,lobe:parent.lobe,depth,start:parent.end.slice(),end,radiusStartMm:r0,radiusEndMm:r1,lengthMm:dist(parent.end,end),siteCount:sites.length,direction:sub(end,parent.end),radius:r1,provenance:"GENERATED_ENGINEERING_SEED"};branches.push(b);eachSample(b.start,b.end,r0,r1,(q,r)=>addSample(b.id,b.parent,b.start,q,r,"generated"));
  if(sites.length===1){stop(b,sites,"SINGLE_SITE");return;}
  if(depth>=p.maxDepth){stop(b,sites,"DEPTH_LIMIT");return;}
  const chunks=partition(sites);chunks.forEach((s,i)=>grow(b,s,i+1,sites.length));
 }
 for(const b of roots){const sites=groups.get(b.id),parent={id:b.id,root:b.id,lobe:b.lobe,depth:0,end:b.end,radius:b.radii.at(-1),direction:sub(b.end,b.points.at(-2))};if(!sites.length)continue;partition(sites).forEach((s,i)=>grow(parent,s,i+1,sites.length));}
 const served=terminals.reduce((a,t)=>a+t.siteCount,0),pending=unresolved.reduce((a,t)=>a+t.siteCount,0);
 return {version,frame:m.frame,parentVersion:m.version,settings:p,branches,terminals,unresolved,rejections,seedCount,seedCounts,servedSites:served,unresolvedSites:pending,accountedSites:served+pending,classification:"SYNTHETIC_GENERATED_CENTERLINE_NETWORK",coverageDefinition:"Stopped cluster sites within 1.5 grid spacings of a reached generated endpoint; not actual physiological supply",sampledDomainChecks:true,continuousContainmentCertified:false,continuousClearanceCertified:false,acinarValidated:false,procedureReady:false,clinicalValidated:false};
}
function verify(q,m){const errors=[],map=new Map(m.branches.map(b=>[b.id,{...b,depth:0,radiusEndMm:b.radii.at(-1),root:b.id}]));let maxDepth=0;const k=root.PulmoR3Lobes;for(const b of q.branches){const p=map.get(b.parent);if(!p||map.has(b.id)||dist(p.end,b.start)>1e-8||p.lobe!==b.lobe||p.root!==b.root||b.depth!==p.depth+1||b.radiusStartMm>p.radiusEndMm||b.radiusEndMm>b.radiusStartMm||b.radiusEndMm<=0||b.lengthMm<=0)errors.push("BRANCH:"+b.id);if(k.classify(b.end)!==b.lobe)errors.push("ENDPOINT:"+b.id);map.set(b.id,b);maxDepth=Math.max(maxDepth,b.depth);}
 const nearTotal=q.terminals.reduce((n,t)=>n+t.siteCount,0),farTotal=q.unresolved.reduce((n,t)=>n+t.siteCount,0);
 for(const t of q.terminals){const b=map.get(t.id);if(!b||b.depth<1||b.root!==t.root||b.lobe!==t.lobe||!Number.isInteger(t.siteCount)||t.siteCount<1||!finite(t.distanceMm)||t.distanceMm<0||t.distanceMm>q.settings.spacingMm*1.5+1e-8)errors.push("COVERAGE_RECORD:"+t.id);}
 for(const t of q.unresolved){const b=map.get(t.parent);if(!b||b.root!==t.root||b.lobe!==t.lobe||!Number.isInteger(t.siteCount)||t.siteCount<1||!finite(t.minDistanceMm)||t.minDistanceMm<0)errors.push("UNRESOLVED_RECORD:"+t.parent);}
 if(q.accountedSites!==q.seedCount||q.servedSites+q.unresolvedSites!==q.seedCount||nearTotal!==q.servedSites||farTotal!==q.unresolvedSites)errors.push("SITE_ACCOUNTING");if(q.procedureReady!==false||q.clinicalValidated!==false||q.continuousContainmentCertified!==false||q.continuousClearanceCertified!==false)errors.push("READINESS");
 const byLobe=Object.fromEntries(k.ids.map(id=>[id,{branches:q.branches.filter(b=>b.lobe===id).length,sites:q.seedCounts[id],served:q.terminals.filter(b=>b.lobe===id).reduce((a,b)=>a+b.siteCount,0),unresolved:q.unresolved.filter(b=>b.lobe===id).reduce((a,b)=>a+b.siteCount,0)}]));for(const [id,b] of Object.entries(byLobe))if(b.served+b.unresolved!==b.sites)errors.push("LOBE_ACCOUNTING:"+id);
 return {ok:errors.length===0,errors,branches:q.branches.length,maxDepth,byLobe,seedCount:q.seedCount,servedSites:q.servedSites,unresolvedSites:q.unresolvedSites,procedureReady:false,clinicalValidated:false};}
root.PulmoR3Peripheral=Object.freeze({version,settings,evidence,generate,verify});if(typeof module!=="undefined")module.exports=root.PulmoR3Peripheral;
})(typeof window!=="undefined"?window:globalThis);
