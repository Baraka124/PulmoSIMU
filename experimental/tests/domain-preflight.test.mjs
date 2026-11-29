import test from 'node:test';
import assert from 'node:assert/strict';
import '../anatomy/domain-preflight.js';
const P=globalThis.PulmoDomainPreflight;
test('native object counts and crop bounds are preserved with a reflected physical frame',()=>{
 const dims=[20,16,12],affine=[[-.6,0,0,10],[0,.6,0,0],[0,0,2,0],[0,0,0,1]],n=dims.reduce((a,b)=>a*b,1),labels=new Uint8Array(n),airway=new Uint8Array(n);
 const at=(x,y,z)=>x+20*(y+16*z);
 for(let z=2;z<10;z++)for(let y=3;y<13;y++)for(let x=2;x<8;x++)labels[at(x,y,z)]=1;
 for(let z=2;z<10;z++)for(let y=3;y<13;y++)for(let x=12;x<18;x++)labels[at(x,y,z)]=2;
 for(let z=0;z<8;z++)for(let y=7;y<9;y++)for(let x=9;x<11;x++)airway[at(x,y,z)]=1;
 const q=P.run({dims,affine},labels,airway);
 assert.equal(q.orthogonal_grid,true);assert.equal(q.objects.length,4);
 assert.equal(q.objects[0].foreground_voxels,960);assert.equal(q.objects[1].foreground_voxels,480);
 assert.deepEqual(q.objects[1].native_crop.bounds,[[1,9],[2,14],[1,11]]);
 assert.equal(q.objects[3].foreground_voxels,32);assert.equal(q.objects[3].touches_source_boundary,true);
 assert.equal(q.objects[3].branch,'WITHIN_BUDGET');
 assert.ok(q.objects.every(x=>x.solver_ready===false));
 affine[0][1]=.2;
 assert.equal(P.run({dims,affine},labels,airway).objects[0].surface,'PREPARATION_REQUIRED');
});
test('native grid and foreground budgets are distinct',()=>{
 const dims=[40,40,40],affine=[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]],labels=new Uint8Array(64000).fill(1),airway=new Uint8Array(64000);
 const q=P.run({dims,affine},labels,airway);
 assert.equal(q.objects[0].surface,'WITHIN_BUDGET');assert.equal(q.objects[0].volume,'PREPARATION_REQUIRED');
});
