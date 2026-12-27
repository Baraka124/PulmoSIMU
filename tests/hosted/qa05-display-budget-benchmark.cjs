/* Engineering parser/scheduler workload, not CT anatomy, WebGL FPS or GPU test. */
const assert=require('node:assert/strict'),os=require('node:os'),{performance}=require('node:perf_hooks');
const L=['LUL','LLL','RUL','RML','RLL','airway','artery','vein'];
function fixture(){
 const m={asset:{version:"2.0"},scene:0,scenes:[{nodes:L.map((_,i)=>i)}],nodes:[],meshes:[],materials:[],buffers:[{byteLength:0}],bufferViews:[],accessors:[]},chunks=[];let offset=0;
 function add(buf,ct,k){const v=m.bufferViews.length,i=m.accessors.length;m.bufferViews.push({buffer:0,byteOffset:offset,byteLength:buf.byteLength});m.accessors.push({bufferView:v,componentType:ct,count:buf.length/k,type:k===3?'VEC3':'SCALAR'});chunks.push(new Uint8Array(buf.buffer));offset+=buf.byteLength;return i;}
 let tris=0;
 for(const [i,name] of L.entries()){
   const rings=i<5?126:64,segments=i<5?256:144,n=(rings+1)*(segments+1),p=new Float32Array(3*n),nor=new Float32Array(3*n),idx=new Uint32Array(6*rings*segments);let j=0;
   for(let r=0;r<=rings;r++)for(let s=0;s<=segments;s++){
    const th=Math.PI*r/rings,ph=2*Math.PI*s/segments,x=Math.sin(th)*Math.cos(ph),y=Math.sin(th)*Math.sin(ph),z=Math.cos(th);p.set([.03*x + .07*(i%3),.04*y + .11*Math.floor(i/3),.05*z],j);nor.set([x,y,z],j);j+=3;
   }
   j=0;for(let r=0;r<rings;r++)for(let s=0;s<segments;s++){const a=r*(segments+1)+s,b=a+segments+1;idx.set([a,b,a+1,b,b+1,a+1],j);j+=6;}
   m.nodes.push({mesh:i,name});m.meshes.push({name,primitives:[{attributes:{POSITION:add(p,5126,3),NORMAL:add(nor,5126,3)},indices:add(idx,5125,1),material:i}]});m.materials.push({pbrMetallicRoughness:{baseColorFactor:[.6,.5,.5,1]}});tris+=idx.length/3;
 }
 m.buffers[0].byteLength=offset;let s=JSON.stringify(m);s+=' '.repeat((4-s.length%4)%4);const b=new ArrayBuffer(28+s.length+offset),d=new DataView(b);for(const [i,v] of [[0,0x46546c67],[4,2],[8,b.byteLength],[12,s.length],[16,0x4e4f534a],[20+s.length,offset],[24+s.length,0x004e4942]])d.setUint32(i,v,true);new Uint8Array(b,20,s.length).set(new TextEncoder().encode(s));let q=28+s.length;for(const c of chunks){new Uint8Array(b,q,c.length).set(c);q+=c.length;}
 return {b,tris};
}
(async()=>{for(const x of ['atlas-view','render-budget'])await import('../../experimental/anatomy/hosted-'+x+'.js');const A=globalThis.PulmoHostedAtlas,B=globalThis.PulmoRenderBudget;const {b,tris}=fixture(),times=[];let parsed;
 for(let i=0;i<7;i++){const t=performance.now();parsed=A.parse(b);times.push(performance.now()-t);assert.equal(parsed.triangles,tris);assert.deepEqual(parsed.layers.map(l=>l.name),L);}
 assert.throws(()=>A.parse(b.slice(0,-1)),/Invalid/);
 const profiles={};for(const p of ['economy','balanced','high']){const c=B.create(p);for(let i=0;i<601;i++)c.due(i*1000/60);const s=c.snapshot();assert.ok(s.rendered_ticks<=s.target_fps*10+2);assert.ok(s.rendered_ticks>=s.target_fps*10-2);const dims=B.dimensions(1920,1080,2,s.max_dimension_px);assert.ok(Math.max(dims.width,dims.height)<=s.max_dimension_px);profiles[p]={...s,dimensions:dims};}
 console.log(JSON.stringify({schema:'pulmo.qa05.display-budget/1',scope:'MANUFACTURED_PARSER_AND_VIRTUAL_CLOCK_NOT_GPU_FPS',baseline:'3a956bcebe44386b1a85625b96a817d12c802772',runtime:{node:process.version,platform:process.platform,architecture:process.arch,cpu:os.cpus()[0]?.model},glb_bytes:b.byteLength,triangles:tris,layers:L,parse_ms:times,median_parse_ms:times.slice().sort((a,b)=>a-b)[3],profiles,status:'PASS_ENGINEERING'},null,2));
})().catch(e=>{console.error(e);process.exitCode=1;});
