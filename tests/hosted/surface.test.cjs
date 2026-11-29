const test=require("node:test"),assert=require("node:assert/strict");require("../../experimental/anatomy/hosted-surface.js");
function fixture(bad=false){
 const m={asset:{version:"2.0"},scene:0,scenes:[{nodes:[0]}],nodes:[{mesh:0}],meshes:[{primitives:[{attributes:{POSITION:0,NORMAL:1},indices:2}]}],buffers:[{byteLength:84}],bufferViews:[{buffer:0,byteOffset:0,byteLength:36},{buffer:0,byteOffset:36,byteLength:36},{buffer:0,byteOffset:72,byteLength:12}],accessors:[{bufferView:0,componentType:5126,count:3,type:"VEC3"},{bufferView:1,componentType:5126,count:3,type:"VEC3"},{bufferView:2,componentType:5125,count:3,type:"SCALAR"}]};
 let s=JSON.stringify(m);s+=" ".repeat((4-s.length%4)%4);const b=new ArrayBuffer(28+s.length+84),d=new DataView(b);
 for(const [o,v] of [[0,0x46546c67],[4,2],[8,b.byteLength],[12,s.length],[16,0x4e4f534a],[20+s.length,84],[24+s.length,0x004e4942]])d.setUint32(o,v,true);
 new Uint8Array(b,20,s.length).set(Array.from(s,x=>x.charCodeAt(0)));
 const p=28+s.length;new Float32Array(b,p,9).set([0,0,0,.02,0,0,0,.03,0]);new Float32Array(b,p+36,9).set([0,0,1,0,0,1,0,0,1]);new Uint32Array(b,p+72,3).set([0,1,bad?3:2]);return b;
}
test("surface physical bounds",()=>{const m=globalThis.PulmoHostedSurface.parse(fixture());assert.equal(m.idx.length,3);assert.ok(Math.abs(m.extentMM[0]-20)<.001);assert.ok(Math.abs(m.extentMM[1]-30)<.001);});
test("invalid triangle and truncated binary rejected",()=>{assert.throws(()=>globalThis.PulmoHostedSurface.parse(fixture(true)),/index/);assert.throws(()=>globalThis.PulmoHostedSurface.parse(fixture().slice(0,-1)),/Invalid/);});
