/* R2-M02. One spatial contract for architecture and virtual navigation. */
(function(root){
"use strict";
function make(L){
 if(L.schema!=="pulmo.xr-laboratory-framework/1")throw Error("Unsupported laboratory registry");
 const walls=[],furniture=[],zones=L.spaces,half=L.portalWidthM/2,m=L.clearanceM;
 const add=(x,z,w,d,h= L.ceilingM,y=h/2,kind="wall")=>walls.push({x,z,w,d,h,y,kind});
 const horizontal=(z,a,b)=>{if(b>a)add((a+b)/2,z,b-a,.12);};
 const vertical=(x,a,b)=>{if(b>a)add(x,(a+b)/2,.12,b-a);};
 // Shared wall geometry, not overlapping duplicate corridor partitions.
 for(const x of L.bounds.x)vertical(x,...L.bounds.z);
 for(const z of L.bounds.z)horizontal(z,...L.bounds.x);
 for(const s of zones.filter(s=>s.portal)){
  const {x,z}=s.bounds,p=s.portal.center;
  horizontal(p[2],x[0],p[0]-half);horizontal(p[2],p[0]+half,x[1]);
  add(p[0],p[2],2*half,.12,L.ceilingM-2.2,2.2+(L.ceilingM-2.2)/2,"lintel");
  const far=z.find(v=>v!==p[2]);
  const inner=x.find(v=>Math.abs(v)<1);
  vertical(inner,Math.min(p[2],far),Math.max(p[2],far));
  // Functional perimeter bench, away from registered route and station center.
  const north=p[2]<0,station=s.station.position;
  furniture.push({x:station[0],z:north?-6.8:6.8,w:3.3,d:.8,h:.86,zone:s.id});
 }
 // Seal the unused central service strip at the corridor edges.
 horizontal(-1.5,-.5,.5);horizontal(1.5,-.5,.5);
 const boxes=[...walls.filter(w=>w.kind!=="lintel"),...furniture];
 function circleHits(x,z,b){const dx=x-Math.max(b.x-b.w/2,Math.min(x,b.x+b.w/2)),dz=z-Math.max(b.z-b.d/2,Math.min(z,b.z+b.d/2));return dx*dx+dz*dz<m*m;}
 function zone(p){return zones.find(s=>p[0]>=s.bounds.x[0]&&p[0]<=s.bounds.x[1]&&p[2]>=s.bounds.z[0]&&p[2]<=s.bounds.z[1])?.id||null;}
 function valid(p){return Array.isArray(p)&&p.length===3&&p.every(Number.isFinite)&&!!zone(p)&&p[0]>=L.bounds.x[0]+m&&p[0]<=L.bounds.x[1]-m&&p[2]>=L.bounds.z[0]+m&&p[2]<=L.bounds.z[1]-m&&!boxes.some(b=>circleHits(p[0],p[2],b));}
 function path(a,b){if(!valid(a)||!valid(b))return false;const n=Math.max(1,Math.ceil(Math.hypot(a[0]-b[0],a[2]-b[2])/.08));if(n>1000)return false;for(let i=1;i<n;i++){const p=a.map((v,k)=>v+(b[k]-v)*i/n);if(!valid(p))return false;}return true;}
 function step(a,dx,dz){const target=[a[0]+dx,a[1],a[2]+dz];if(path(a,target))return target;const x=[target[0],a[1],a[2]],z=[a[0],a[1],target[2]];if(path(a,x))return x;if(path(a,z))return z;return a.slice();}
 // XRRigidTransform origin offset is expressed in the current reference frame.
 // A positive destination translation requires the inverse offset.
 function offset(head,target,yaw=0){const c=Math.cos(yaw),s=Math.sin(yaw);return {x:head[0]-(c*target[0]+s*target[2]),y:head[1]-target[1],z:head[2]-(-s*target[0]+c*target[2]),yaw};}
 return {walls,furniture,valid,path,step,zone,offset};
}
root.PulmoLaboratoryLayout={make};
if(typeof module!=="undefined")module.exports={make};
})(globalThis);
