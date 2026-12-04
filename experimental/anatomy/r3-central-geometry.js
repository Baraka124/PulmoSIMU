/* R3-02A synthetic geometry. Millimetres, RAS, carina origin. Engineering prototype, not a CT reconstruction. */
(function(root){"use strict";
const version="R3-02A.0",frame="SYNTHETIC_RAS_MM",finite=Number.isFinite;
const freeze=x=>{if(x&&typeof x==="object"&&!Object.isFrozen(x)){Object.values(x).forEach(freeze);Object.freeze(x);}return x;};
const dist=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1],a[2]-b[2]),lerp=(a,b,t)=>a.map((v,i)=>v+(b[i]-v)*t);
// Endpoint and proximal/distal lumen diameters, authored synthetic candidate.
// Tracheal and mainstem dimensional targets are checked against cited adult CT literature;
// all other values are engineering seeds, not measured population estimates.
const seeds=freeze({
TR:[[0,0,0],19,17],RMB:[[7,-1,-12],14,12.5],LMB:[[-31,-5,-34],12.5,10.5],
RUL:[[25,-3,-5],9,7],BI:[[23,-5,-37],11,9],RML:[[39,16,-53],7,5.5],RLL:[[34,-10,-61],9,7.5],RBASE:[[41,-9,-81],7,5.5],
LUL:[[-43,7,-24],8.5,7.5],LUD:[[-55,3,-7],7,5.5],LING:[[-57,22,-42],6,5],LLL:[[-40,-17,-57],9,7.5],LBASE:[[-49,-17,-79],7,5.5],
RB1:[[35,-2,22],5,3.8],RB2:[[42,-27,-6],5,3.8],RB3:[[47,22,-7],5,3.8],RB4:[[65,28,-62],4.3,3.2],RB5:[[22,32,-66],4.2,3.1],RB6:[[44,-37,-43],5.4,4],RB7:[[24,-6,-104],4.2,3.1],RB8:[[45,24,-108],4.8,3.5],RB9:[[76,-12,-108],5,3.7],RB10:[[49,-42,-113],5,3.7],
"LB1+2":[[-67,-18,21],5.8,4.2],LB3:[[-72,27,-10],5,3.8],LB4:[[-79,34,-47],4.5,3.3],LB5:[[-57,43,-67],4.2,3.1],LB6:[[-50,-42,-39],5.3,3.9],"LB7+8":[[-42,17,-112],5.5,4],LB9:[[-83,-22,-111],5,3.7],LB10:[[-55,-49,-115],5,3.7]});
const evidence=freeze([{id:"TR-CT",url:"https://pmc.ncbi.nlm.nih.gov/articles/PMC2998855/",note:"Inspiratory adult CT review: tracheal length approximately 110–130 mm; reported adult coronal diameter ranges 10–25 mm across sexes. Candidate 116 mm, 17–19 mm. Not a normative individual."},{id:"MAIN-CT",url:"https://pubmed.ncbi.nlm.nih.gov/33032277/",note:"MDCT study reports right main mean approximately 13 mm and left main approximately 44 mm at deep inspiration/expiration. Candidate endpoint lengths approximately 14 and 46 mm."},{id:"VARIATION",url:"https://pubmed.ncbi.nlm.nih.gov/36000591/",note:"Systematic review of airway morphology; dimensions vary by population and measurement definition."}]);
function create(ref=root.PulmoR3Reference,variant="R3-02A"){
 if(!["R3-02A","R3-02C"].includes(variant))throw Error("INVALID_VARIANT");
 if(!ref?.validate().ok)throw Error("INVALID_REFERENCE");const map=new Map(),segments=[];
 for(const b of ref.spec.branches){const p=variant==="R3-02C"&&b.id==="RMB"?[[8,-1,-13],14,12.5]:seeds[b.id];if(!p)throw Error("MISSING_SEED:"+b.id);const start=b.parent?map.get(b.parent).end:[0,0,116],end=p[0],r0=p[1]/2,r1=p[2]/2;
 const mid=lerp(start,end,.5);if(b.id==="TR")mid[1]=-2;else mid[1]+=(b.kind==="segmental"?.5:1.2);
 const points=Array.from({length:9},(_,i)=>{const t=i/8;return start.map((v,j)=>(1-t)**2*v+2*t*(1-t)*mid[j]+t*t*end[j]);});
 const radii=points.map((_,i)=>r0+(r1-r0)*i/8);let lengthMm=0;
 for(let i=1;i<points.length;i++){lengthMm+=dist(points[i-1],points[i]);segments.push({id:b.id,a:points[i-1],b:points[i],ra:radii[i-1],rb:radii[i]});}
 map.set(b.id,{id:b.id,parent:b.parent,name:b.name,lobe:b.lobe,kind:b.kind,start:[...start],end:[...end],points,radii,lengthMm,diameterStartMm:r0*2,diameterEndMm:r1*2,provenance:["TR","RMB","LMB"].includes(b.id)?"LITERATURE_CONTEXT_ENGINEERING_SEED":"ENGINEERING_SEED_UNVALIDATED"});
 }
 return freeze({version:variant==="R3-02C"?"R3-02C.0":version,frame,referenceVersion:ref.spec.version,branches:[...map.values()],segments,evidence,patientSpecific:false,clinicalValidated:false,procedureReady:false,wallModel:"NONE",terminalBoundary:"CLOSED_PREVIEW_CAPS",surfaceMethod:"tapered capsule field sampled on a regular grid",units:"mm"});
}
function validate(m,ref=root.PulmoR3Reference){
 const errors=[],map=new Map(m.branches.map(b=>[b.id,b]));const fail=(s)=>errors.push(s);
 if(m.frame!==frame||m.units!=="mm"||m.patientSpecific!==false||m.clinicalValidated!==false||m.procedureReady!==false)fail("FRAME_OR_READINESS");
 if(map.size!==ref.spec.branches.length||m.branches.length!==map.size)fail("BRANCH_COUNT");
 for(const b of ref.spec.branches){const g=map.get(b.id);if(!g){fail("MISSING:"+b.id);continue;}if(g.parent!==b.parent||g.lobe!==b.lobe)fail("SEMANTICS:"+b.id);
 if(!g.points.every(p=>p.length===3&&p.every(finite))||!g.radii.every(r=>finite(r)&&r>0)||g.radii.length!==g.points.length||g.lengthMm<=0)fail("GEOMETRY:"+b.id);
 if(b.parent&&dist(g.start,map.get(b.parent).end)>1e-8)fail("JUNCTION:"+b.id);
 if(g.diameterStartMm<g.diameterEndMm)fail("REVERSE_TAPER:"+b.id);
 if(g.lobe&&((g.lobe[0]==="R"&&g.end[0]<=0)||(g.lobe[0]==="L"&&g.end[0]>=0)))fail("LATERALITY:"+b.id);
 }
 const tr=map.get("TR"),rb=map.get("RMB"),lb=map.get("LMB");if(!tr||tr.lengthMm<110||tr.lengthMm>130||tr.diameterStartMm<10||tr.diameterStartMm>25)fail("TR_CONTEXT");if(!rb||!lb||rb.lengthMm>=lb.lengthMm||rb.diameterStartMm<=lb.diameterStartMm)fail("MAIN_ASYMMETRY");
 return {ok:!errors.length,errors,branches:map.size,terminalCount:m.branches.filter(b=>b.kind==="segmental").length,centralDimensions:{tracheaMm:tr?.lengthMm,rightMainMm:rb?.lengthMm,leftMainMm:lb?.lengthMm},geometryPrototype:true,clinicalValidated:false,procedureReady:false};
}
function fieldPrimitive(s,x,y,z){const [ax,ay,az]=s.a,[bx,by,bz]=s.b,dx=bx-ax,dy=by-ay,dz=bz-az;const t=Math.max(0,Math.min(1,((x-ax)*dx+(y-ay)*dy+(z-az)*dz)/(dx*dx+dy*dy+dz*dz)));return Math.hypot(x-ax-dx*t,y-ay-dy*t,z-az-dz*t)-(s.ra+(s.rb-s.ra)*t);}
function field(m,p){if(!Array.isArray(p)||p.length!==3||!p.every(finite))throw Error("INVALID_POINT");let f=Infinity;for(const s of m.segments)f=Math.min(f,fieldPrimitive(s,...p));return f;}
function mesh(m,step=1.5){
 if(!finite(step)||step<1||step>3)throw Error("GRID_STEP_RANGE");if(!validate(m).ok)throw Error("INVALID_MODEL");
 const lo=[Infinity,Infinity,Infinity],hi=[-Infinity,-Infinity,-Infinity];for(const s of m.segments){const r=Math.max(s.ra,s.rb)+step*3;for(let j=0;j<3;j++){lo[j]=Math.min(lo[j],s.a[j]-r,s.b[j]-r);hi[j]=Math.max(hi[j],s.a[j]+r,s.b[j]+r);}}
 const dims=lo.map((x,j)=>Math.ceil((hi[j]-x)/step)+1),[nx,ny,nz]=dims,N=nx*ny*nz;if(N>8000000)throw Error("GRID_BUDGET");const grid=new Float32Array(N);grid.fill(step*3);const index=(x,y,z)=>x+nx*(y+ny*z);
 for(const s of m.segments){const r=Math.max(s.ra,s.rb)+step*3;const L=s.a.map((v,j)=>Math.max(0,Math.floor((Math.min(v,s.b[j])-r-lo[j])/step))),H=s.a.map((v,j)=>Math.min(dims[j]-1,Math.ceil((Math.max(v,s.b[j])+r-lo[j])/step)));
 for(let z=L[2];z<=H[2];z++)for(let y=L[1];y<=H[1];y++)for(let x=L[0];x<=H[0];x++){const i=index(x,y,z),f=fieldPrimitive(s,lo[0]+x*step,lo[1]+y*step,lo[2]+z*step);if(f<grid[i])grid[i]=f;}}
 // Consistent six tetrahedra around the 0–6 body diagonal. Cache intersections
 // by grid vertex pair to produce an indexed surface, including junction unions.
 const off=[[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,1],[1,0,1],[1,1,1],[0,1,1]],tet=[[0,5,1,6],[0,1,2,6],[0,2,3,6],[0,3,7,6],[0,7,4,6],[0,4,5,6]];
 const pos=[],tri=[],edges=new Map();const point=(i)=>{const x=i%nx,y=Math.floor(i/nx)%ny,z=Math.floor(i/(nx*ny));return [lo[0]+x*step,lo[1]+y*step,lo[2]+z*step];};
 function vertex(a,b){const key=a<b?a+":"+b:b+":"+a;if(edges.has(key))return edges.get(key);const t=grid[a]/(grid[a]-grid[b]),p=lerp(point(a),point(b),t),id=pos.length/3;pos.push(...p);edges.set(key,id);return id;}
 function face(a,b,c,inside){const A=pos.slice(a*3,a*3+3),B=pos.slice(b*3,b*3+3),C=pos.slice(c*3,c*3+3),u=B.map((v,i)=>v-A[i]),v=C.map((v,i)=>v-A[i]),n=[u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0]];const q=inside.map((v,i)=>v-A[i]);if(n.reduce((a,x,i)=>a+x*q[i],0)>0)tri.push(a,c,b);else tri.push(a,b,c);}
 for(let z=0;z<nz-1;z++)for(let y=0;y<ny-1;y++)for(let x=0;x<nx-1;x++){const i=index(x,y,z),ids=[i,i+1,i+1+nx,i+nx,i+nx*ny,i+nx*ny+1,i+nx*ny+nx+1,i+nx*ny+nx];let k=0;for(const id of ids)if(grid[id]<0)k++;if(k===0||k===8)continue;
 for(const t of tet){const inside=[],outside=[];for(const j of t)(grid[ids[j]]<0?inside:outside).push(ids[j]);if(!inside.length||!outside.length)continue;
 if(inside.length===1){const a=inside[0];face(...outside.map(b=>vertex(a,b)),point(a));}else if(inside.length===3){const a=outside[0];face(...inside.map(b=>vertex(a,b)),point(inside[0]));}else{const [a,b]=inside,[c,d]=outside,v0=vertex(a,c),v1=vertex(a,d),v2=vertex(b,d),v3=vertex(b,c);face(v0,v1,v2,point(a));face(v0,v2,v3,point(b));}}}
 return {positions:new Float32Array(pos),indices:new Uint32Array(tri),stepMm:step,grid:dims,terminalBoundary:m.terminalBoundary,procedureReady:false};
}
function auditSurface(s){const edges=new Map(),parent=new Int32Array(s.positions.length/3);for(let i=0;i<parent.length;i++)parent[i]=i;function find(x){while(parent[x]!==x){parent[x]=parent[parent[x]];x=parent[x];}return x;}function union(a,b){parent[find(a)]=find(b);}
 let degenerate=0;for(let i=0;i<s.indices.length;i+=3){const [a,b,c]=s.indices.subarray(i,i+3);const A=s.positions.subarray(a*3,a*3+3),B=s.positions.subarray(b*3,b*3+3),C=s.positions.subarray(c*3,c*3+3),u=B.map((v,j)=>v-A[j]),v=C.map((v,j)=>v-A[j]);if(a===b||b===c||a===c||Math.hypot(u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0])<1e-9)degenerate++;union(a,b);union(a,c);for(const [x,y] of [[a,b],[b,c],[c,a]]){const key=x<y?x+":"+y:y+":"+x;edges.set(key,(edges.get(key)||0)+1);}}
 const components=new Set(Array.from(parent,(_,i)=>find(i))).size,boundaryEdges=[...edges.values()].filter(n=>n===1).length,nonManifoldEdges=[...edges.values()].filter(n=>n>2).length;
 return {vertices:parent.length,triangles:s.indices.length/3,components,boundaryEdges,nonManifoldEdges,degenerate,closedConnected:parent.length>0&&components===1&&boundaryEdges===0&&nonManifoldEdges===0&&degenerate===0,clinicalValidated:false,procedureReady:false};
}
root.PulmoR3Geometry=Object.freeze({version,create,validate,field,mesh,auditSurface});if(typeof module!=="undefined")module.exports=root.PulmoR3Geometry;
})(typeof window!=="undefined"?window:globalThis);
