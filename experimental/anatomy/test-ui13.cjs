/* UI13 deterministic geometry acceptance; run: node --test experimental/anatomy/test-ui13.cjs */
const {test}=require('node:test'),assert=require('node:assert/strict'),A=require('./hosted-atlas-view.js');
const affine=[[.5,0,0,10],[0,.6,0,20],[0,0,2,30],[0,0,0,1]],model=[[.001,0,0,0],[0,0,.001,0],[0,-.001,0,0],[0,0,0,1]],ras=[[1000,0,0,0],[0,0,-1000,0],[0,1000,0,0],[0,0,0,1]];
test('metric frame maps physical source coordinates to native IJK',()=>{const f=A.frameContract([512,512,150],affine,model,ras),p=[.015,.034,-.026,1];assert.deepEqual(f.modelToIJK.slice(0,3).map(row=>Math.round(row.reduce((t,v,i)=>t+v*p[i],0))),[10,10,2]);});
test('reject mismatched model transforms and singular affine',()=>{assert.throws(()=>A.frameContract([512,512,150],affine,model,model));assert.throws(()=>A.frameContract([512,512,150],[[0,0,0,0],...affine.slice(1)],model,ras));});
const layer={visible:true,name:'airway',pos:[0,0,0,1,0,0,0,1,0],idx:[0,1,2]};
test('pick visible triangle, reject misses, hidden and clipped layers',()=>{assert.deepEqual(A.rayHit([layer],[.2,.3,-1],[0,0,1]).point,[.2,.3,0]);assert.equal(A.rayHit([layer],[2,2,-1],[0,0,1]),null);assert.equal(A.rayHit([{...layer,visible:false}],[.2,.3,-1],[0,0,1]),null);assert.equal(A.rayHit([layer],[.2,.3,-1],[0,0,1],()=>false),null);});
test('nearest geometric surface wins',()=>{const far={...layer,name:'vein',pos:[0,0,1,1,0,1,0,1,1]};assert.equal(A.rayHit([far,layer],[.2,.3,-1],[0,0,1]).layer,'airway');});
test('malformed binary atlas rejected',()=>assert.throws(()=>A.parse(new ArrayBuffer(32))));
