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

require("../../experimental/anatomy/hosted-atlas-view.js");const atlas=globalThis.PulmoHostedAtlas;
function atlasFixture(bad=false){
 const names=["airway","artery"],m={asset:{version:"2.0"},scene:0,scenes:[{nodes:[0,1]}],nodes:[],meshes:[],materials:[],buffers:[{byteLength:168}],bufferViews:[],accessors:[]};
 for(let i=0;i<2;i++){
  const n=names[i],o=i*84,j=i*3;
  m.nodes.push({mesh:i,name:bad&&i===1?"airway":n});m.meshes.push({name:n,primitives:[{attributes:{POSITION:j,NORMAL:j+1},indices:j+2,material:i}]});
  m.materials.push({pbrMetallicRoughness:{baseColorFactor:[.5,.5,.5,1]}});
  m.bufferViews.push({buffer:0,byteOffset:o,byteLength:36},{buffer:0,byteOffset:o+36,byteLength:36},{buffer:0,byteOffset:o+72,byteLength:12});
  m.accessors.push({bufferView:j,componentType:5126,count:3,type:"VEC3"},{bufferView:j+1,componentType:5126,count:3,type:"VEC3"},{bufferView:j+2,componentType:5125,count:3,type:"SCALAR"});
 }
 let s=JSON.stringify(m);s+=" ".repeat((4-s.length%4)%4);const b=new ArrayBuffer(28+s.length+168),d=new DataView(b);
 for(const [o,v] of [[0,0x46546c67],[4,2],[8,b.byteLength],[12,s.length],[16,0x4e4f534a],[20+s.length,168],[24+s.length,0x004e4942]])d.setUint32(o,v,true);
 new Uint8Array(b,20,s.length).set(Array.from(s,x=>x.charCodeAt(0)));
 for(let i=0;i<2;i++){const p=28+s.length+i*84;new Float32Array(b,p,9).set([i*.02,0,0,i*.02+.01,0,0,i*.02,.02,0]);new Float32Array(b,p+36,9).set([0,0,1,0,0,1,0,0,1]);new Uint32Array(b,p+72,3).set([0,1,2]);}
 return b;
}
test("atlas named layers in shared metric scene",()=>{const m=atlas.parse(atlasFixture());assert.deepEqual(m.layers.map(l=>l.name),["airway","artery"]);assert.equal(m.triangles,2);assert.ok(Math.abs(m.extent-.03)<1e-6);});
test("atlas rejects duplicate or mismatched layers and truncated buffers",()=>{assert.throws(()=>atlas.parse(atlasFixture(true)),/Invalid/);assert.throws(()=>atlas.parse(atlasFixture().slice(0,-1)),/Invalid/);});
test("WebXR matrix multiplication preserves identity and translations",()=>{const i=new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);const t=i.slice();t[12]=.3;t[14]=-.8;assert.deepEqual(atlas.mul(i,t),t);assert.deepEqual(atlas.mul(t,i),t);});

