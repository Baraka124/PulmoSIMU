/* R3-02B: authored synthetic lobar domains, carina-origin RAS mm. Not CT segmentation. */
(function(root){"use strict";
const version="R3-02B.0",ids=Object.freeze(["RUL","RML","RLL","LUL","LLL"]),finite=Number.isFinite;
const evidence=Object.freeze([{url:"https://pmc.ncbi.nlm.nih.gov/articles/PMC10902601/",note:"Fleischner glossary (2024): major and minor fissure relationships."},{url:"https://pubmed.ncbi.nlm.nih.gov/22933393/",note:"HRCT surface anatomy: variable fissure orientation."},{url:"https://pmc.ncbi.nlm.nih.gov/articles/PMC12021944/",note:"CT-derived lobar reference volumes depend on sex, height and age; no individual prediction is asserted here."}]);
const bounds={lo:[-180.37,-130.37,-230.37],hi:[180,125,110]};
const clamp=(x,a,b)=>Math.max(a,Math.min(b,x));
function envelope(side,p){
 const [x,y,z]=p,u=side==="R"?x:-x,cy=side==="R"?-8:-10,cz=side==="R"?-63:-68,rz=side==="R"?137:143;
 const h=(z-cz)/rz,taper=1-.23*clamp(h,-1,1);
 const cx=side==="R"?79:82,rx=(side==="R"?70:68)*taper,ry=(side==="R"?91:87)*taper;
 const ell=(Math.hypot((u-cx)/rx,(y-cy)/ry,h)-1)*Math.min(rx,ry,rz);
 const sq=x=>x*x;
 const cardiac=side==="L"?25*Math.exp(-sq((y-28)/48)-sq((z+72)/63)):9*Math.exp(-sq((y-30)/55)-sq((z+75)/70));
 const medial=12+cardiac-u;
 const base=(side==="R"?-184:-192)+24*Math.exp(-sq((u-74)/45)-sq((y+5)/65));
 return Math.max(ell,medial,base-z);
}
function fissures(side,p){const [x,y,z]=p,u=Math.abs(x);
 const major=z-((side==="R"?-64:-66)-.91*y+.0009*(u-65)**2);
 const minor=z-(-34-.06*y+.0006*(u-65)**2);
 return {major,minor};
}
function field(id,p){if(!ids.includes(id)||!Array.isArray(p)||p.length!==3||!p.every(finite))throw Error("INVALID_LOBAR_QUERY");const e=envelope(id[0],p),{major,minor}=fissures(id[0],p);
 if(id==="RLL"||id==="LLL")return Math.max(e,major);
 if(id==="LUL")return Math.max(e,-major);
 if(id==="RUL")return Math.max(e,-major,-minor);
 return Math.max(e,-major,minor);
}
function classify(p){if(!Array.isArray(p)||p.length!==3||!p.every(finite))throw Error("INVALID_POINT");const side=p[0]>=0?"R":"L";if(envelope(side,p)>0)return null;const f=fissures(side,p);if(f.major<0)return side+"LL";return side==="L"?"LUL":f.minor>=0?"RUL":"RML";}
function volume(step=4){if(!finite(step)||step<2||step>8)throw Error("VOLUME_STEP_RANGE");const counts=Object.fromEntries(ids.map(k=>[k,0]));for(let z=bounds.lo[2]+step/2;z<bounds.hi[2];z+=step)for(let y=bounds.lo[1]+step/2;y<bounds.hi[1];y+=step)for(let x=bounds.lo[0]+step/2;x<bounds.hi[0];x+=step){const k=classify([x,y,z]);if(k)counts[k]++;}const ml=Object.fromEntries(ids.map(k=>[k,counts[k]*step**3/1000]));return {stepMm:step,counts,ml,totalMl:Object.values(ml).reduce((a,b)=>a+b,0),method:"voxel-center occupancy; approximate geometric volume, not physiological lung capacity"};}
function containment(m){if(m.frame!=="SYNTHETIC_RAS_MM"||m.units!=="mm")throw Error("FRAME_MISMATCH");const records=m.branches.filter(b=>b.lobe).map(b=>{const samples=b.points.map((p,i)=>({index:i,assigned:b.lobe,observed:classify(p),envelopeValue:envelope(b.lobe[0],p),lobeField:field(b.lobe,p)}));const endpoint=samples.at(-1),centerlineInside=samples.filter(p=>p.observed===b.lobe).length;return {id:b.id,lobe:b.lobe,kind:b.kind,endpointInside:endpoint.observed===b.lobe,endpointObserved:endpoint.observed,centerlineInside,totalSamples:samples.length,exceptions:samples.filter(p=>p.observed!==b.lobe)};});const terminals=records.filter(r=>r.kind==="segmental");return {records,terminalCount:terminals.length,terminalEndpointsInside:terminals.filter(r=>r.endpointInside).length,centerlineSamples:records.reduce((a,r)=>a+r.totalSamples,0),centerlineSamplesInside:records.reduce((a,r)=>a+r.centerlineInside,0),fullContainment:records.every(r=>r.centerlineInside===r.totalSamples),wallContainmentVerified:false,procedureReady:false,clinicalValidated:false};}
function mesh(id,step=3.5,offset=.173){if(!ids.includes(id)||!finite(step)||step<2||step>5||!finite(offset)||Math.abs(offset)>step)throw Error("MESH_ARGUMENT");const side=id[0],lo=[side==="R"?0.37:bounds.lo[0],bounds.lo[1],bounds.lo[2]].map((v,i)=>v+offset*(i+1)),hi=[side==="R"?bounds.hi[0]:-.37,bounds.hi[1],bounds.hi[2]],dims=lo.map((x,j)=>Math.ceil((hi[j]-x)/step)+1),[nx,ny,nz]=dims,N=nx*ny*nz;const grid=new Float32Array(N);const index=(x,y,z)=>x+nx*(y+ny*z);
for(let z=0;z<nz;z++)for(let y=0;y<ny;y++)for(let x=0;x<nx;x++)grid[index(x,y,z)]=field(id,[lo[0]+x*step,lo[1]+y*step,lo[2]+z*step]);
const lerp=(a,b,t)=>a.map((v,i)=>v+(b[i]-v)*t);
 const off=[[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,1],[1,0,1],[1,1,1],[0,1,1]],tet=[[0,5,1,6],[0,1,2,6],[0,2,3,6],[0,3,7,6],[0,7,4,6],[0,4,5,6]];
 const pos=[],tri=[],edges=new Map();const point=(i)=>{const x=i%nx,y=Math.floor(i/nx)%ny,z=Math.floor(i/(nx*ny));return [lo[0]+x*step,lo[1]+y*step,lo[2]+z*step];};
 function vertex(a,b){const key=a<b?a+":"+b:b+":"+a;if(edges.has(key))return edges.get(key);const t=grid[a]/(grid[a]-grid[b]),p=lerp(point(a),point(b),t),id=pos.length/3;pos.push(...p);edges.set(key,id);return id;}
 function face(a,b,c,inside){const A=pos.slice(a*3,a*3+3),B=pos.slice(b*3,b*3+3),C=pos.slice(c*3,c*3+3),u=B.map((v,i)=>v-A[i]),v=C.map((v,i)=>v-A[i]),n=[u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0]];const q=inside.map((v,i)=>v-A[i]);if(n.reduce((a,x,i)=>a+x*q[i],0)>0)tri.push(a,c,b);else tri.push(a,b,c);}
 for(let z=0;z<nz-1;z++)for(let y=0;y<ny-1;y++)for(let x=0;x<nx-1;x++){const i=index(x,y,z),ids=[i,i+1,i+1+nx,i+nx,i+nx*ny,i+nx*ny+1,i+nx*ny+nx+1,i+nx*ny+nx];let k=0;for(const id of ids)if(grid[id]<0)k++;if(k===0||k===8)continue;
 for(const t of tet){const inside=[],outside=[];for(const j of t)(grid[ids[j]]<0?inside:outside).push(ids[j]);if(!inside.length||!outside.length)continue;
 if(inside.length===1){const a=inside[0];face(...outside.map(b=>vertex(a,b)),point(a));}else if(inside.length===3){const a=outside[0];face(...inside.map(b=>vertex(a,b)),point(inside[0]));}else{const [a,b]=inside,[c,d]=outside,v0=vertex(a,c),v1=vertex(a,d),v2=vertex(b,d),v3=vertex(b,c);face(v0,v1,v2,point(a));face(v0,v2,v3,point(b));}}}

return {id,positions:new Float32Array(pos),indices:new Uint32Array(tri),stepMm:step,grid:dims,clinicalValidated:false,procedureReady:false};}
function inspect(m,step=3.5){const g=root.PulmoR3Geometry;if(!g)throw Error("GEOMETRY_ENGINE_REQUIRED");const surfaces=ids.map(id=>mesh(id,step)),audits=surfaces.map(s=>({id:s.id,...g.auditSurface(s)}));return {version,surfaces,audits,volume:volume(4),containment:containment(m),allSurfaceAuditsPass:audits.every(a=>a.closedConnected),clinicalValidated:false,procedureReady:false};}
root.PulmoR3Lobes=Object.freeze({version,ids,evidence,envelope,fissures,field,classify,volume,containment,mesh,inspect});if(typeof module!=="undefined")module.exports=root.PulmoR3Lobes;
})(typeof window!=="undefined"?window:globalThis);
